from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import json


app = FastAPI(title="NASA Space Mission Health Software")

#initalize the llm

#class struct for data from frontend
class metrics(BaseModel):
    heart_rate: int
    systolic_bp: int
    diastolic_bp: int
    motionsickness: int
    spo2: float
    resp_rate: int
    temp: float
    sleep: float
    blood_sugar: int
    cognitivescore: int
    reactiontime: float
    mentalhealthormood: int
    balance: float
    gripstrength: float
    radiation: float
    hydration: float
    vision: int
    excercise: int
    
    
    

    


#hardcoded part (is each individual metric within healthy thresholds?)
def checkHealthStats(metrics: dict):
    alerts = []
    if metrics.get('spo2', 100) < 92:
        alerts.append({"level": "CRITICAL", "msg": "Hypoxia risk (SpO2 below 92%)."})
    if metrics.get('systolic_bp', 120) > 160 or metrics.get('systolic_bp', 120) < 90:
        alerts.append({"level": "CRITICAL", "msg": "Abnormal Blood Pressure range."})
    if metrics.get('heart_rate', 75) > 130 or metrics.get('heart_rate', 75) < 45:
        alerts.append({"level": "CRITICAL", "msg": "Abnormal heart rate, cardiac rhythm anomaly detected."})
    if metrics.get('body_temp', 37.0) > 38.5 or metrics.get('body_temp', 37.0) < 35.0:
        alerts.append({"level": "CRITICAL", "msg": "Abnormal body temperature detected."})
    return alerts


#ai overview
def evalHealth(metrics:HealthMetrics):
    #model to dict for checker
    metricsdict = metrics.model_dump()
    #run hardcoded basic checks first
    critalerts = checkHealthStats(metricsdict)
    if critalerts: #urgent situation, one of the crit metrics bad 
        return{"status": "CRITICAL", "summary": "One or more critical health thresholds have been breached, medical attention needed as soon as possible.", "recommendations" : ["[FILL THIS IN LATER WHEN WE FINISH RESEARCHING WHAT TO DO]"], "alerts": critalerts}

    #if we get here, then we're somewhat same (no immediate danger)