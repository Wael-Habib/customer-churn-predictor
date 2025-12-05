# Customer Churn Prediction

Machine learning system for predicting customer churn in telecommunications.

## Overview

End-to-end pipeline including data preprocessing, feature engineering, model training, and REST API deployment.

## Features

### Data Processing
- Handles missing values in TotalCharges (spaces converted to 0)
- Converts TotalCharges from object to numeric type
- Encodes categorical variables using one-hot encoding

### Feature Engineering

Creates 5 new features:

1. **tenure_group** - Categorizes tenure into lifecycle stages (0-1yr, 1-2yr, 2-4yr, 4-6yr)
2. **charge_ratio** - MonthlyCharges / (TotalCharges + 1)
3. **avg_charges** - TotalCharges / (tenure + 1)
4. **service_count** - Total number of services (0-8)
5. **premium_service** - Binary indicator for fiber + streaming bundle

### Model Training

Trains and compares three models:
- Logistic Regression (baseline)
- Random Forest (ensemble)
- XGBoost (gradient boosting)

Selection based on AUC-ROC score with proper train/test split (80/20).

## Requirements

- Python 3.10+
- Docker (optional)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Explore Dataset (Optional)

```bash
# Analyze raw dataset only
python dataset_overview.py

# After running preprocessing.py, this will analyze both raw and processed datasets
python dataset_overview.py

# Analyze a specific CSV file
python dataset_overview.py data_to_be_processed.csv
```

### 2. Train Model

```bash
python train.py
```

Generates:
- `best_model.pkl` - Trained model
- `feature_names.pkl` - Feature list

Run preprocessing to generate visualization and processed data:
```bash
python preprocessing.py
```

Generates:
- `data_comparison.png` - Visualization comparing original and engineered features
- `processed_data.csv` - Fully processed dataset ready for analysis

### 3. Start API

```bash
python app.py
```

API runs at `http://localhost:8000`

### 4. Test API

```bash
python test_api.py
```

## Docker Deployment

```bash
# Train model first
python train.py

# Build and run
docker-compose up --build
```

## API Endpoints

### Health Check
```
GET /health
```

### Predict Churn
```
POST /predict
```

Request body:
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 75.50,
  "TotalCharges": 900.00
}
```

Response:
```json
{
  "churn_probability": 0.7234,
  "churn_prediction": "Yes",
  "risk_level": "High"
}
```

Risk levels: Low (<0.3), Medium (0.3-0.7), High (>0.7)

## Manual Testing

### PowerShell (Windows)
```powershell
$body = '{"gender":"Male","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":1,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":95.50,"TotalCharges":95.50}'

Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -Body $body -ContentType "application/json"
```

### Unix/Mac
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"gender":"Male","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":1,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":95.50,"TotalCharges":95.50}'
```

## Project Structure

```
├── dataset_overview.py    # Dataset exploration script
├── preprocessing.py       # Data processing & visualization
├── train.py              # Model training
├── app.py                # FastAPI server
├── test_api.py           # API tests
├── requirements.txt      # Dependencies
├── Dockerfile            # Docker config
├── docker-compose.yml    # Docker Compose
└── README.md             # This file
```

## Model Performance

Evaluated using:
- Accuracy - Overall correctness
- AUC-ROC - Primary metric (robust to imbalance)
- Precision - False positive rate
- Recall - False negative rate
- F1-Score - Harmonic mean

## Dataset

Expected format: Telco Customer Churn dataset with columns for customer demographics, services, billing, and churn status.

Sample: `WA_Fn-UseC_-Telco-Customer-Churn.csv`

## License

Technical Assessment Project