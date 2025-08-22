from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import os

# Initialize FastAPI app
app = FastAPI(title="Credit Risk Prediction API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request/response models
class LoanApplication(BaseModel):
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int

class PredictionResult(BaseModel):
    loan_id: str
    probability_default: float
    risk_level: str
    interest_rate: float
    approved: bool
    decision_reason: str

# Load the model and preprocessor
MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_PATH = MODEL_DIR / "xgboost_model.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"

model = None
preprocessor = None

# Load model and preprocessor
@app.on_event("startup")
def load_model():
    global model, preprocessor
    try:
        # Create models directory if it doesn't exist
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        
        # Check if model files exist
        if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
            raise FileNotFoundError("Model files not found. Please train the model first.")
            
        model = joblib.load(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

# Health check endpoint
@app.get("/")
async def root():
    return {"message": "Credit Risk Prediction API is running!"}

# Prediction endpoint
@app.post("/predict", response_model=PredictionResult)
async def predict(application: LoanApplication):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert application to DataFrame
        app_dict = application.dict()
        
        # Create credit_length_years from cb_person_cred_hist_length (in months)
        app_dict['credit_length_years'] = app_dict['cb_person_cred_hist_length'] / 12.0
        
        # Create a single-row DataFrame
        app_df = pd.DataFrame([app_dict])
        
        # Make prediction
        proba = model.predict_proba(app_df)[0][1]
        
        # Calculate interest rate (7% to 18% based on risk)
        interest_rate = 7 + (proba * 11)  # Scale probability to 7-18%
        interest_rate = min(max(interest_rate, 7), 18)  # Ensure within bounds
        
        # Determine risk level
        if proba < 0.2:
            risk_level = "Low"
            decision_reason = "Low risk of default"
        elif proba < 0.5:
            risk_level = "Medium"
            decision_reason = "Moderate risk of default"
        else:
            risk_level = "High"
            decision_reason = "High risk of default"
        
        # Approve if probability of default is below 50%
        approved = proba < 0.5
        
        return {
            "loan_id": str(hash(str(application.dict())))[-8:],
            "probability_default": float(proba),
            "risk_level": risk_level,
            "interest_rate": round(interest_rate, 2),
            "approved": approved,
            "decision_reason": decision_reason
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
