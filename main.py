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
#class struct for data from frontend
class healthmetrics(BaseModel):
    heart_rate: int
    systolic_bp: int
    diastolic_bp: int
    motionsickness: int #most likely gonna be a scale? 0 to 10 maybe? tbd rn
    spo2: float
    resp_rate: int
    temp: float #celsius
    sleep: float #hours
    blood_sugar: int #mg/dL
    cognitivescore: int #eg like a score from 0-100? tbd rn
    reactiontime: float #seconds
    mentalhealthormood: int #tbd which scale
    balance: float #most likely stability index
    gripstrength: float #kg?
    radiation: float #daily dose rate (mSv/day)
    hydration: float #likely gonna be liters, idk tho
    vision: int #tbd scale, maybe 0 normal 1 blurred/symptoms for SANS?
    excercise: int #min today 


#rule based ("hardcoded") part (is each crucial metric within healthy thresholds?)
#returns a list of dicts, each dict is an individual violation/alert
def checkHealthStats(metrics: dict):
    alerts = []
    #spo2
    if metrics.get('spo2', 100) < 92:
        alerts.append({"level": "CRITICAL", "msg": "Hypoxia risk (SpO2 below 92%)."})
    elif metrics.get('spo2', 100) <95:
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

    #temp
    temp = metrics.get('temp', 37.0)
    if temp > 38.5 or temp < 35.0:
        alerts.append({"level": "CRITICAL", "msg": "Abnormal body temperature detected."})

    # radiation(if daily/acute limit exceeded)
    if metrics.get('radiation', 0.0) > 0.05: #nasa's technical requirement is no more than 10% extra radiation of natural env. for surface based missions, this is 0.05 mSv per day
        alerts.append({"level": "CRITICAL", "msg": "Above radiation exposure threshold"})

    # vision (SANS)
    if metrics.get('vision', 0) == 1:
        alerts.append({"level": "MODERATE", "msg": "Vision changes and or SANS indicators reported."})

    return alerts



#ai overview
@app.post("/eval-health")
def evalHealth(metrics: healthmetrics):
    #model to dict for checker
    metricsdict = metrics.model_dump()
    
    #run rule based basic checks first
    critalerts = checkHealthStats(metricsdict)

    critstate = [a for a in critalerts if a["level"] == "CRITICAL"]
    if critstate: #critical situation
        return{"status": "CRITICAL", "summary": "One or more critical health thresholds have been breached, medical attention needed as soon as possible.", 
               "recommendations" : ["[FILL THIS IN LATER WHEN WE FINISH RESEARCHING WHAT TO DO]"], "alerts": critalerts}

    #none of the critical metrics are exceeding or under the threshold, then we're somewhat safe (no immediate danger)
    #utilize ai and prompt it to give an overview by combining params and overall trend analysis
    prompt = f"""You are a renowned professional AI flight surgeon and doctor for a space mission, with over 50 years of experience, and prioritize truthfulness. Analyze the following health metrics in the context of a spaceflight environment. Metrics: {json.dumps(metricsdict, indent=2)}. Preliminary rule alerts (if any moderate flags exist): {json.dumps(critalerts, indent=2)} Provide a JSON response with exactly these keys: "status": Either "Healthy" (all metrics optimal) or "Moderate" (minor deviations, fatigue, or stress, but stable). "summary": Create a concise clinical overview of their overall physical and cognitive trends, a concise analysis of their metrics. "recommendations": A list of 3-5 practical selfcare or crewmate assistance steps"""
    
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
        
        return {
            "status": ai_result.get("status"),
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
