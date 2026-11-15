from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv
import json
from google import genai
from google.genai import types
load_dotenv()

app = FastAPI(title="NASA Space Mission Health Software")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])  # hackathon only

#initalize the llm
client = genai.Client()

#typical daily dose per environment (mSv/day), same numbers the frontend uses
TYPICAL_DOSE = {"iss": 0.8, "moon": 1.4, "transit": 1.8, "mars": 0.64}

#class struct for data from frontend. Every metric is optional: a missing value means "not measured", never "normal"
class healthmetrics(BaseModel):
    crew_name: Optional[str] = None
    env: str = "iss"                              # iss | moon | transit | mars
    heart_rate: Optional[float] = None            #daily
    systolic_bp: Optional[float] = None           #daily
    diastolic_bp: Optional[float] = None          #daily
    motionsickness: Optional[float] = None        #daily, 0-10
    spo2: Optional[float] = None                  #daily
    resp_rate: Optional[float] = None             #daily, breaths per min
    temp: Optional[float] = None                  #daily, celsius
    sleep: Optional[float] = None                 #daily, hours
    blood_sugar: Optional[float] = None           #every 3 days, mg/dL
    cognitivescore: Optional[float] = None        #weekly, 0-100
    reactiontime: Optional[float] = None          #weekly, seconds
    mentalhealthormood: Optional[float] = None    #daily, 1-5
    balance: Optional[float] = None               #weekly, Moon/Mars only, 0-100 stability index
    gripstrength: Optional[float] = None          #weekly, kg
    radiation: Optional[float] = None             #daily, mSv/day
    hydration: Optional[float] = None             #daily, liters
    vision: Optional[float] = None                #weekly, 0 normal / 1 blurred
    exercise: Optional[float] = None              #daily, minutes
    symptoms: list[str] = []                      #daily checklist, e.g. ["headache", "chest"]
    baseline: Optional[dict[str, float]] = None   #this person's own median per metric
    measured_days_ago: Optional[dict[str, int]] = None  #age of each reading (weekly ones can be days old)


#rule based ("hardcoded") part (is each crucial metric within healthy thresholds?)
#returns a list of dicts, each dict is an individual violation/alert
def checkHealthStats(metrics: dict):
    alerts = []
    #spo2
    if metrics.get('spo2', 100) < 92:
        alerts.append({"level": "CRITICAL", "msg": "Hypoxia risk (SpO2 below 92%)."})
    elif metrics.get('spo2', 100) < 95:
        alerts.append({"level": "MODERATE", "msg": "SpO2 slightly below optimal range"})

    # bp
    sys = metrics.get('systolic_bp', 120)
    dia = metrics.get('diastolic_bp', 80)
    if sys > 160 or sys < 90 or dia > 100 or dia < 60:
        alerts.append({"level": "CRITICAL", "msg": "Abnormal Blood Pressure range"})
    elif sys > 140 or dia > 90:
        alerts.append({"level": "MODERATE", "msg": "Elevated blood pressure detected"})

    # heart rate
    hr = metrics.get('heart_rate', 75)
    if hr > 130 or hr < 45:
        alerts.append({"level": "CRITICAL", "msg": "Very abnormal heart rate, cardiac rhythm anomaly detected."})
    elif hr > 100 or hr < 55:
        alerts.append({"level": "MODERATE", "msg": "Heart rate outside normal resting thresholds."})

    # breathing rate
    rr = metrics.get('resp_rate', 15)
    if rr < 8 or rr > 30:
        alerts.append({"level": "CRITICAL", "msg": "Very abnormal breathing rate."})
    elif rr < 10 or rr > 24:
        alerts.append({"level": "MODERATE", "msg": "Breathing rate outside normal resting range."})

    #temp
    temp = metrics.get('temp', 37.0)
    if temp > 38.5 or temp < 35.0:
        alerts.append({"level": "CRITICAL", "msg": "Abnormal body temperature detected."})

    # radiation: compare with the typical daily dose for this environment (ISS is ~0.8 mSv/day) has to be at most 10%
    typical = TYPICAL_DOSE.get(metrics.get('env', 'iss'), 0.8)
    dose = metrics.get('radiation')
    if dose is not None:
        if dose > typical * 10:
            alerts.append({"level": "CRITICAL", "msg": "Possible solar particle event: dose far above typical."})
        elif dose > typical * 3:
            alerts.append({"level": "MODERATE", "msg": "Radiation dose well above typical for this environment."})

    # symptoms
    syms = metrics.get('symptoms', [])
    if 'chest' in syms or 'breath' in syms:
        alerts.append({"level": "CRITICAL", "msg": "Red-flag symptom reported (chest discomfort or shortness of breath)."})

    # vision (SANS)
    if metrics.get('vision', 0) >= 1 or 'blurred' in syms:
        alerts.append({"level": "MODERATE", "msg": "Vision changes and or SANS indicators reported."})

    return alerts


#ai overview
@app.post("/eval-health")
def evalHealth(metrics: healthmetrics):
    #model to dict for checker; exclude_none so unmeasured metrics are absent instead of null
    metricsdict = metrics.model_dump(exclude_none=True)

    #run rule based basic checks first
    critalerts = checkHealthStats(metricsdict)

    critstate = [a for a in critalerts if a["level"] == "CRITICAL"]
    if critstate: #critical situation: no AI on this path
        return {"status": "CRITICAL",
                "summary": "One or more critical health thresholds have been breached, medical attention needed as soon as possible.",
                "recommendations": ["Stop strenuous activity and tell a crewmate now.",
                                    "Repeat the measurement once to rule out a sensor error.",
                                    "Follow your mission medical procedure and contact the flight surgeon."],
                "alerts": critalerts}

    prompt = f"""You are a renowned professional AI flight surgeon and doctor for a space mission, with over 50 years of experience, and prioritize truthfulness. Analyze the following health metrics in the context of a spaceflight environment. Metrics: {json.dumps(metricsdict, indent=2)}. Notes: metrics that are absent were NOT measured, so do not assume they are normal. "measured_days_ago" says how old each reading is (weekly checks can be several days old). "baseline" is this person's own median, so judge deviations from it as well as from general ranges. Preliminary rule alerts (if any moderate flags exist): {json.dumps(critalerts, indent=2)} Provide a JSON response with exactly these keys: "status": Either "Healthy" (all metrics optimal) or "Moderate" (minor deviations, fatigue, or stress, but stable). "summary": Create a concise clinical overview of their overall physical and cognitive trends, a concise analysis of their metrics. "recommendations": A list of 3-5 practical selfcare or crewmate assistance steps"""

    #try and exception block (in case llm call fails)
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction="You are a renowned, professional AI flight surgeon and doctor for a space mission, with over 50 years of experience. Prioritize truthfulness, make sure to double check and fact check all analysis and or conclusions. Respond only in valid JSON format", response_mime_type='application/json'),
        )
        raw_text = response.text.strip()
        if raw_text.startswith("```json"):
            raw_text = raw_text[7:]
        if raw_text.endswith("```"):
            raw_text = raw_text[:-3]
        ai_result = json.loads(raw_text.strip())

        return {
            "status": ai_result.get("status", "Moderate"),
            "summary": ai_result.get("summary"),
            "recommendations": ai_result.get("recommendations", ["Maintain regular hydration, activity, and rest."]),
            "alerts": critalerts
        }

    except Exception as e:
        #in case llm call fails
        print(f"llm error: {e}")
        return {
            "status": "MODERATE" if critalerts else "Healthy",
            "summary": "Thresholds (hardcoded) confirm that metrics are within safe boundaries. AI trend analysis and overview is temporarily unavailable.",
            "recommendations": ["Maintain regular hydration, activity, and rest."],
            "alerts": critalerts
        }

# serve the frontend from the same server (no CORS issues): keep this LAST, after all routes
app.mount("/", StaticFiles(directory="static", html=True), name="static")