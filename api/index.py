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
    remeasured: bool = False #true when remeasureed
#timer table (seconds the frontend should wait for a re-measure, 0 means go straight to emergency tab)
TIMER_SECONDS = {
    "heart_rate": 120,
    "bp_high": 300,
    "bp_low" :120, 
    "spo2": 120,
    "resp_rate": 120,
    "temp": 120,
    "blood_sugar_high": 120,
    "vision": 120,
    "blood_sugar_low":0, #treat now
    "radiation": 0,#treat now
    "symptoms": 0,#treat now

}
# typical daily radiation dose per environment (mSv/day)
TYPICAL_RAD = {"iss": 0.8, "moon": 1.4, "mars_transit": 1.8, "mars_surface": 0.64}

RED_FLAG_SYMPTOMS = {
    "chest_pain", "trouble_breathing", "fainting", "unresponsive", "stroke_signs",
    "seizure", "confusion", "severe_headache", "self_harm_thoughts",
}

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
    get = metrics.get

    def crit(metric, timer_key, msg):
        alerts.append({"level": "CRITICAL", "metric": metric, "timer_key": timer_key, "msg": msg})

    def mod(metric, msg):
        alerts.append({"level": "MODERATE", "metric": metric, "msg": msg})

    # ---------- red-flag symptoms (no timer) ----------
    for s in sorted(RED_FLAG_SYMPTOMS & set(get("symptoms") or [])):
        crit("symptoms", "symptoms", f"Red-flag symptom reported: {s.replace('_', ' ')}.")

    # ---------- heart rate (bpm) ----------
    hr = get("heart_rate")
    if hr is not None:
        if hr < 40 or hr > 130:
            crit("heart_rate", "heart_rate", "Very abnormal resting heart rate.")
        elif hr < 50 or hr > 100:
            mod("heart_rate", "Resting heart rate outside the normal range.")

    # ---------- blood pressure (mmHg) ----------
    sys, dia = get("systolic_bp"), get("diastolic_bp")
    if (sys is not None and sys > 180) or (dia is not None and dia > 120):
        crit("blood_pressure", "bp_high", "Blood pressure above the 180/120 crisis level.")
    elif sys is not None and sys < 80:
        crit("blood_pressure", "bp_low", "Very low blood pressure.")
    elif (sys is not None and sys >= 130) or (dia is not None and dia >= 80):
        mod("blood_pressure", "Blood pressure above the normal range.")
    elif (sys is not None and sys < 90) or (dia is not None and dia < 60):
        mod("blood_pressure", "Blood pressure on the low side.")

    # ---------- SpO2 (%) ----------
    spo2 = get("spo2")
    if spo2 is not None:
        if spo2 < 92:
            crit("spo2", "spo2", "Blood oxygen below 92%.")
        elif spo2 < 95:
            mod("spo2", "Blood oxygen slightly below the normal 95-100% range.")

    # ---------- respiratory rate (breaths/min) ----------
    rr = get("resp_rate")
    if rr is not None:
        if rr < 8 or rr > 25:
            crit("resp_rate", "resp_rate", "Breathing rate dangerously abnormal.")
        elif rr < 12 or rr > 20:
            mod("resp_rate", "Breathing rate outside the normal 12-20 range.")

    # ---------- body temperature (C) ----------
    temp = get("temp")
    if temp is not None:
        if temp > 39.4 or temp < 35.0:
            crit("temp", "temp", "Dangerous body temperature.")
        elif temp > 37.5 or temp < 36.0:
            mod("temp", "Body temperature outside the normal range.")

    # ---------- blood glucose (mg/dL) ----------
    bs = get("blood_sugar")
    if bs is not None:
        if bs < 54:
            crit("blood_sugar", "blood_sugar_low", "Blood sugar below 54 mg/dL.")
        elif bs > 300:
            crit("blood_sugar", "blood_sugar_high", "Blood sugar above 300 mg/dL.")
        elif bs < 70 or bs > 180:
            mod("blood_sugar", "Blood sugar outside the normal range.")

    # ---------- radiation (mSv/day, vs. this environment) ----------
    rad = get("radiation")
    if rad is not None:
        typical = TYPICAL_RAD.get(get("environment", "iss"), 0.8)
        if rad > typical * 5:
            crit("radiation", "radiation", "Radiation spike: possible solar particle event.")
        elif rad > typical * 1.5:
            mod("radiation", "Radiation dose higher than usual for this environment.")

    # ---------- vision (0 none, 1 mild, 2 clear change, 3 sudden loss) ----------
    v = get("vision")
    if v is not None:
        if v >= 3:
            crit("vision", "vision", "Sudden vision loss reported.")
        elif v >= 1:
            mod("vision", "Vision change reported: possible SANS, schedule eye imaging.")

    # ---------- never critical: moderate only ----------
    if get("sleep") is not None and get("sleep") < 7:
        mod("sleep", "Less than the recommended 7 hours of sleep.")
    if get("mentalhealthormood") is not None and get("mentalhealthormood") <= 3:
        mod("mentalhealthormood", "Mood lower than usual.")
    if get("hydration") is not None and get("hydration") < 1.5:
        mod("hydration", "Low fluid intake today.")
    if get("exercise") is not None and get("exercise") < 80:
        mod("exercise", "Below the daily exercise target (~90 min).")
    if get("motionsickness") is not None and get("motionsickness") >= 2:
        mod("motionsickness", "Motion sickness" + (" with nausea: no vehicle operation." if get("motionsickness") >= 6 else "."))
    if get("reactiontime") is not None and get("reactiontime") >= 0.30:
        mod("reactiontime", "Slower than rested reaction time: avoid critical tasks.")
    if get("cognitivescore") is not None and get("cognitivescore") < 60:
        mod("cognitivescore", "Lower cognitive test score.")
    if get("gripstrength") is not None and get("gripstrength") < 20:
        mod("gripstrength", "Low grip strength: possible muscle loss or injury.")
    if get("balance") is not None and get("environment") in ("moon", "mars_surface") and get("balance") < 0.9:
        mod("balance", "Reduced balance: avoid driving or spacewalks until re-checked.")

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
               "recommendations" : ["See emergency tab immediately."], "alerts": critalerts,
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
            "source": "ai",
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
