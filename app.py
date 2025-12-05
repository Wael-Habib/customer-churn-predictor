from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
import pickle
import pandas as pd
import uvicorn

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

try:
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
except:
    model = None
    feature_names = None

class CustomerData(BaseModel):
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", 
            "Dependents": "No", "tenure": 12, "PhoneService": "Yes",
            "MultipleLines": "No", "InternetService": "Fiber optic",
            "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
            "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
            "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": 75.50, 
            "TotalCharges": 900.00
        }
    })
    
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: str
    risk_level: str

def preprocess_input(data: CustomerData):
    """Apply preprocessing to match training data."""
    df = pd.DataFrame([data.model_dump()])
    
    # Create engineered features
    df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72],
                                labels=['0-1yr', '1-2yr', '2-4yr', '4-6yr'])
    df['charge_ratio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1)
    df['avg_charges'] = df['TotalCharges'] / (df['tenure'] + 1)
    
    service_cols = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 
                    'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                    'StreamingTV', 'StreamingMovies']
    df['service_count'] = sum((df[col] == 'Yes').astype(int) for col in service_cols)
    
    has_fiber = (df['InternetService'] == 'Fiber optic').astype(int)
    has_streaming = ((df['StreamingTV'] == 'Yes') | (df['StreamingMovies'] == 'Yes')).astype(int)
    df['premium_service'] = has_fiber * has_streaming
    
    # Encode
    if 'tenure_group' in df.columns:
        df['tenure_group'] = df['tenure_group'].astype(str)
    
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Align with training features
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    
    return df[feature_names]

@app.get("/")
async def root():
    return {
        "message": "Customer Churn Prediction API",
        "status": "active",
        "version": "1.0.0"
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(customer: CustomerData):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        X = preprocess_input(customer)
        probability = float(model.predict_proba(X)[0][1])
        prediction = "Yes" if probability > 0.5 else "No"
        
        if probability < 0.3:
            risk = "Low"
        elif probability < 0.7:
            risk = "Medium"
        else:
            risk = "High"
        
        return PredictionResponse(
            churn_probability=round(probability, 4),
            churn_prediction=prediction,
            risk_level=risk
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
