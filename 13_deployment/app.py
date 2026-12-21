"""Minimal FastAPI inference endpoint for the customer-churn project."""
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH=Path("customer_churn_pipeline.joblib")
app=FastAPI(title="UIU Data Science - Churn Prediction API",version="1.0.0")
model=None

class CustomerFeatures(BaseModel):
    tenure: int = Field(ge=1,le=120)
    monthly_fee: float = Field(ge=0,le=1000)
    tickets: int = Field(ge=0,le=100)
    late_payments: int = Field(ge=0,le=100)
    contract: str
    payment: str
    internet: str

@app.on_event("startup")
def load_model():
    global model
    if MODEL_PATH.exists():
        model=joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status":"ok","model_loaded":model is not None}

@app.post("/predict")
def predict(features: CustomerFeatures):
    if model is None:
        raise HTTPException(status_code=503,detail="Model artifact not found. Train the churn project first.")
    row=pd.DataFrame([features.model_dump()])
    probability=float(model.predict_proba(row)[0,1])
    return {"churn_probability":probability,"predicted_class":int(probability>=0.5),
            "threshold":0.5,"note":"Educational model; not a production decision system."}
