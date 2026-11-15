from datetime import date, timedelta
from typing import Literal, Optional

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import json
from google import genai
from google.genai import types
load_dotenv()

app = FastAPI(title="NASA Space Mission Health Software")

#initalize the llm
client = genai.Client()


# ---------------------------------------------------------------------------
# MEASUREMENT SCHEDULE: which metrics are daily vs. on an interval
# ---------------------------------------------------------------------------
# Daily core: quick (~3-4 min total), expected every day.
DAILY_METRICS = [
    "heart_rate", "systolic_bp", "diastolic_bp", "spo2", "resp_rate",
    "temp", "sleep", "mentalhealthormood", "hydration", "radiation", "exercise",
]

# Interval metrics: measured every N days, or more often after a gravity change.
#   every_days        -> normal interval (None = only when symptoms appear)
#   gravity_only      -> meaningless in microgravity (skip on ISS / Mars transit)
#   daily_after_gravity_change -> measure daily for this many days after launch/landing
INTERVAL_METRICS = {
    "motionsickness": {"every_days": None, "gravity_only": False, "daily_after_gravity_change": 4},
    "reactiontime":   {"every_days": 3,    "gravity_only": False, "daily_after_gravity_change": 0},
    "cognitivescore": {"every_days": 7,    "gravity_only": False, "daily_after_gravity_change": 0},
    "gripstrength":   {"every_days": 7,    "gravity_only": False, "daily_after_gravity_change": 0},
    "vision":         {"every_days": 7,    "gravity_only": False, "daily_after_gravity_change": 0},
    "blood_sugar":    {"every_days": 7,    "gravity_only": False, "daily_after_gravity_change": 0},
    "balance":        {"every_days": 7,    "gravity_only": True,  "daily_after_gravity_change": 7},
}

# Environments: does it have gravity, and the typical daily radiation dose (mSv/day)
ENVIRONMENTS = {
    "iss":          {"gravity": False, "typical_rad": 0.8},   # ~300 mSv/yr in LEO
    "moon":         {"gravity": True,  "typical_rad": 1.4},   # lunar surface (Chang'e-4)
    "mars_transit": {"gravity": False, "typical_rad": 1.8},   # deep space (MSL RAD cruise)
    "mars_surface": {"gravity": True,  "typical_rad": 0.64},  # Mars surface (MSL RAD)
}


#class struct for data from frontend
# Every metric is Optional: None means "not measured" and is NEVER treated as normal.
class healthmetrics(BaseModel):
    # --- daily ---
    heart_rate: Optional[int] = None
    systolic_bp: Optional[int] = None
    diastolic_bp: Optional[int] = None
    spo2: Optional[float] = None
    resp_rate: Optional[int] = None           # breaths per minute
    temp: Optional[float] = None              # celsius
    sleep: Optional[float] = None             # hours
    mentalhealthormood: Optional[int] = None  # 1 (very low) to 5 (great)
    hydration: Optional[float] = None         # liters today
    radiation: Optional[float] = None         # daily dose (mSv/day)
    exercise: Optional[int] = None            # min today (renamed from "excercise")
    # --- interval ---
    motionsickness: Optional[int] = None      # 0 (none) to 10 (vomiting)
    reactiontime: Optional[float] = None      # seconds (average)
    cognitivescore: Optional[int] = None      # 0-100
    gripstrength: Optional[float] = None      # kg
    vision: Optional[int] = None              # 0 no change, 1 mild change, 2 clear change, 3 sudden loss
    blood_sugar: Optional[int] = None         # mg/dL
    balance: Optional[float] = None           # stability index (only in gravity)
    # --- context ---
    environment: Literal["iss", "moon", "mars_transit", "mars_surface"] = "iss"
    days_since_gravity_change: Optional[int] = None  # days since launch/landing, if recent
    last_measured: dict[str, date] = {}       # interval metric -> date it was last measured
    symptoms: list[str] = []                  # e.g. ["chest_pain", "headache"]


# ---------------------------------------------------------------------------
# What should be measured today?
# ---------------------------------------------------------------------------
def measurementPlan(metrics: dict, today: Optional[date] = None):
    today = today or date.today()
    env = ENVIRONMENTS[metrics["environment"]]
    since_change = metrics.get("days_since_gravity_change")
    last = metrics.get("last_measured") or {}

    plan = {"daily_missing": [], "due_today": [], "not_applicable": [], "next_due": {}}

    # daily: anything not sent today is missing
    plan["daily_missing"] = [m for m in DAILY_METRICS if metrics.get(m) is None]

    for name, rule in INTERVAL_METRICS.items():
        if rule["gravity_only"] and not env["gravity"]:
            plan["not_applicable"].append(name)       # e.g. balance on the ISS
            continue

        measured_today = metrics.get(name) is not None
        recent_change = since_change is not None and since_change < rule["daily_after_gravity_change"]

        if recent_change:
            due = today                                # daily right after launch/landing
        elif rule["every_days"] is None:
            due = None                                 # symptom-driven only
        elif name in last:
            due = last[name] + timedelta(days=rule["every_days"])
        else:
            due = today                                # never measured -> due now

        if measured_today:
            # next due date counts from today
            if recent_change:
                plan["next_due"][name] = str(today + timedelta(days=1))
            elif rule["every_days"]:
                plan["next_due"][name] = str(today + timedelta(days=rule["every_days"]))
        elif due is not None and due <= today:
            plan["due_today"].append(name)
        elif due is not None:
            plan["next_due"][name] = str(due)

    # symptom-triggered extra checks
    s = set(metrics.get("symptoms") or [])
    triggers = {
        "headache": ["vision"], "blurred_vision": ["vision"],
        "dizziness": ["balance", "motionsickness"], "nausea": ["motionsickness"],
        "fatigue": ["reactiontime"], "confusion": ["reactiontime", "cognitivescore"],
        "pain": ["gripstrength"],
    }
    for sym, checks in triggers.items():
        if sym in s:
            for c in checks:
                if c not in plan["due_today"] and c not in plan["not_applicable"] and metrics.get(c) is None:
                    plan["due_today"].append(c)
    return plan


#rule based ("hardcoded") part (is each crucial metric within healthy thresholds?)
#returns a list of dicts, each dict is an individual violation/alert
#NOTE: only checks metrics that were actually measured (None = skipped, never assumed normal)
#Thresholds are general adult placeholder ranges; confirm with sources before the pitch.
def checkHealthStats(metrics: dict):
    alerts = []
    env = ENVIRONMENTS[metrics["environment"]]
    get = metrics.get

    # ---- red-flag symptoms (critical even if all numbers look fine) ----
    red_flags = {"chest_pain", "trouble_breathing", "fainting", "confusion", "stroke_signs", "seizure", "severe_headache", "sudden_vision_loss"}
    found = red_flags & set(get("symptoms") or [])
    if found:
        alerts.append({"level": "CRITICAL", "metric": "symptoms", "msg": f"Red-flag symptom(s) reported: {', '.join(sorted(found))}."})

    # ================= DAILY =================
    #spo2
    if get("spo2") is not None:
        if get("spo2") < 92:
            alerts.append({"level": "CRITICAL", "metric": "spo2", "msg": "Hypoxia risk (SpO2 below 92%)."})
        elif get("spo2") < 95:
            alerts.append({"level": "MODERATE", "metric": "spo2", "msg": "SpO2 slightly below optimal range"})

    # bp
    sys, dia = get("systolic_bp"), get("diastolic_bp")
    if sys is not None and dia is not None:
        if sys > 160 or sys < 90 or dia > 100 or dia < 60:
            alerts.append({"level": "CRITICAL", "metric": "blood_pressure", "msg": "Abnormal Blood Pressure range"})
        elif sys > 140 or dia > 90:
            alerts.append({"level": "MODERATE", "metric": "blood_pressure", "msg": "Elevated blood pressure detected"})

    # heart rate
    hr = get("heart_rate")
    if hr is not None:
        if hr > 130 or hr < 45:
            alerts.append({"level": "CRITICAL", "metric": "heart_rate", "msg": "Very abnormal heart rate, cardiac rhythm anomaly detected."})
        elif hr > 100 or hr < 55:
            alerts.append({"level": "MODERATE", "metric": "heart_rate", "msg": "Heart rate outside normal resting thresholds."})

    # respiratory rate
    rr = get("resp_rate")
    if rr is not None:
        if rr < 8 or rr > 30:
            alerts.append({"level": "CRITICAL", "metric": "resp_rate", "msg": "Breathing rate dangerously abnormal."})
        elif rr < 12 or rr > 20:
            alerts.append({"level": "MODERATE", "metric": "resp_rate", "msg": "Breathing rate outside normal resting range (12-20)."})

    #temp
    temp = get("temp")
    if temp is not None:
        if temp > 38.5 or temp < 35.0:
            alerts.append({"level": "CRITICAL", "metric": "temp", "msg": "Abnormal body temperature detected."})
        elif temp > 37.5 or temp < 36.0:
            alerts.append({"level": "MODERATE", "metric": "temp", "msg": "Body temperature slightly outside normal range."})

    # sleep
    if get("sleep") is not None:
        if get("sleep") < 5:
            alerts.append({"level": "MODERATE", "metric": "sleep", "msg": "Severe sleep shortage (under 5 h)."})
        elif get("sleep") < 6.5:
            alerts.append({"level": "MODERATE", "metric": "sleep", "msg": "Short sleep (under 6.5 h)."})

    # mood (one rating is never a diagnosis; trends matter)
    if get("mentalhealthormood") is not None and get("mentalhealthormood") <= 2:
        alerts.append({"level": "MODERATE", "metric": "mentalhealthormood", "msg": "Low mood reported; check in with crew / flight surgeon if it continues."})

    # hydration (placeholder: real target is the individual fluid plan)
    if get("hydration") is not None and get("hydration") < 1.5:
        alerts.append({"level": "MODERATE", "metric": "hydration", "msg": "Low fluid intake today."})

    # radiation: compare with what's normal for THIS environment.
    # (The old 0.05 mSv/day limit is NASA's cap on EXTRA dose from onboard nuclear
    #  technology, not total daily dose; ISS crews get ~0.8 mSv/day naturally, so it
    #  flagged every single day as CRITICAL.)
    rad = get("radiation")
    if rad is not None:
        typical = env["typical_rad"]
        if rad > typical * 5:
            alerts.append({"level": "CRITICAL", "metric": "radiation", "msg": "Radiation spike: possible solar particle event. Go to the shielded area."})
        elif rad > typical * 1.5:
            alerts.append({"level": "MODERATE", "metric": "radiation", "msg": "Radiation dose higher than usual for this environment."})

    # exercise (placeholder: real target is the crew member's prescription)
    if get("exercise") is not None and get("exercise") < 60 and "pain" not in (get("symptoms") or []):
        alerts.append({"level": "MODERATE", "metric": "exercise", "msg": "Below daily exercise target (bone/muscle loss countermeasure)."})

    # ================= INTERVAL (only checked when measured) =================
    # blood sugar
    bs = get("blood_sugar")
    if bs is not None:
        if bs < 54 or bs > 300:
            alerts.append({"level": "CRITICAL", "metric": "blood_sugar", "msg": "Dangerous blood sugar level."})
        elif bs < 70 or bs > 180:
            alerts.append({"level": "MODERATE", "metric": "blood_sugar", "msg": "Blood sugar outside normal range."})

    # motion sickness (0-10)
    ms = get("motionsickness")
    if ms is not None:
        if ms >= 8:
            alerts.append({"level": "MODERATE", "metric": "motionsickness", "msg": "Severe motion sickness: risk of dehydration; avoid vehicle operation."})
        elif ms >= 4:
            alerts.append({"level": "MODERATE", "metric": "motionsickness", "msg": "Moderate motion sickness."})

    # reaction time / cognition (placeholders until the in-app test is defined)
    if get("reactiontime") is not None and get("reactiontime") > 0.5:
        alerts.append({"level": "MODERATE", "metric": "reactiontime", "msg": "Slower reaction time: avoid critical tasks until rested."})
    if get("cognitivescore") is not None and get("cognitivescore") < 60:
        alerts.append({"level": "MODERATE", "metric": "cognitivescore", "msg": "Lower cognitive test score."})

    # grip strength: really needs a personal baseline; absolute check is a placeholder
    if get("gripstrength") is not None and get("gripstrength") < 20:
        alerts.append({"level": "MODERATE", "metric": "gripstrength", "msg": "Low grip strength: possible muscle loss or injury."})

    # balance: only meaningful in gravity
    if get("balance") is not None and env["gravity"] and get("balance") < 0.5:
        alerts.append({"level": "MODERATE", "metric": "balance", "msg": "Reduced balance: avoid driving/EVA until reassessed."})

    # vision (SANS): 0 none, 1 mild, 2 clear change, 3 sudden loss
    v = get("vision")
    if v is not None:
        if v >= 3:
            alerts.append({"level": "CRITICAL", "metric": "vision", "msg": "Sudden vision loss reported."})
        elif v >= 1:
            alerts.append({"level": "MODERATE", "metric": "vision", "msg": "Vision changes and or SANS indicators reported; schedule eye imaging (OCT/ultrasound)."})

    return alerts


#ai overview
@app.post("/eval-health")
def evalHealth(metrics: healthmetrics):
    #model to dict for checker
    metricsdict = metrics.model_dump()

    #what's measured, missing, or due (daily vs interval)
    plan = measurementPlan(metricsdict)

    #run rule based basic checks first
    critalerts = checkHealthStats(metricsdict)

    critstate = [a for a in critalerts if a["level"] == "CRITICAL"]
    if critstate: #critical situation
        return{"status": "CRITICAL", "summary": "One or more critical health thresholds have been breached, medical attention needed as soon as possible.",
               "recommendations" : ["[FILL THIS IN LATER WHEN WE FINISH RESEARCHING WHAT TO DO]"], "alerts": critalerts,
               "measurement_plan": plan}

    #none of the critical metrics are exceeding or under the threshold, then we're somewhat safe (no immediate danger)
    #utilize ai and prompt it to give an overview by combining params and overall trend analysis
    #only send what was actually measured, and say what wasn't
    context_keys = {"environment", "days_since_gravity_change", "last_measured", "symptoms"}
    measured = {k: v for k, v in metricsdict.items() if v is not None and k not in context_keys}
    context = {"environment": metricsdict["environment"], "days_since_gravity_change": metricsdict["days_since_gravity_change"], "symptoms": metricsdict["symptoms"]}

    prompt = f"""You are a renowned professional AI flight surgeon and doctor for a space mission, with over 50 years of experience, and prioritize truthfulness. Analyze the following health metrics in the context of a spaceflight environment. Mission context: {json.dumps(context, default=str)}. Measured metrics: {json.dumps(measured, indent=2)}. Not measured today (do NOT assume these are normal; daily ones are missing, interval ones may simply not be due): daily missing = {plan["daily_missing"]}, interval not measured = {[m for m in INTERVAL_METRICS if m not in measured]}. Measurements due today: {plan["due_today"]}. Preliminary rule alerts (if any moderate flags exist): {json.dumps(critalerts, indent=2)} Provide a JSON response with exactly these keys: "status": Either "Healthy" (all metrics optimal) or "Moderate" (minor deviations, fatigue, or stress, but stable). "summary": Create a concise clinical overview of their overall physical and cognitive trends, a concise analysis of their metrics. "recommendations": A list of 3-5 practical selfcare or crewmate assistance steps (include reminding them of any measurements due today)"""

    #try and exception block (in case llm call fails)
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction = "You are a renowned, professional AI flight surgeon and doctor for a space mission, with over 50 years of experience. Prioritize truthfulness, make sure to double check and fact check all analysis and or conclusions. Respond only in valid JSON format", response_mime_type = 'application/json', ),
        )

        raw_text = response.text.strip()
        if raw_text.startswith("```json"):
            raw_text = raw_text[7:]
        if raw_text.endswith("```"):
            raw_text = raw_text[:-3]
        ai_result = json.loads(raw_text.strip())

        status = ai_result.get("status")
        #safety guard: the AI can't call it "Healthy" if the rules found moderate flags
        if critalerts and status == "Healthy":
            status = "Moderate"

        return {
            "status": status,
            "summary": ai_result.get("summary"),
            "recommendations": ai_result.get("recommendations", ["Maintain regular hydration, activity, and rest."]),
            "alerts": critalerts,
            "measurement_plan": plan
        }

    except Exception as e:
        #in case llm call fails
        print(f"llm error: {e}")
        return {
            "status": "MODERATE" if critalerts else "Healthy",
            "summary": "Thresholds (hardcoded) confirm that metrics are within safe boundaries. AI trend analysis and overview is temporarily unavailable.",
            "recommendations": ["Maintain regular hydration, activity, and rest."],
            "alerts": critalerts,
            "measurement_plan": plan
        }