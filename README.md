# Customer Churn Prediction REST API

A machine learning pipeline and Flask REST microservice that predicts customer churn probability based on demographic, account, and service usage features.

## Project Overview

This repository contains an end-to-end Data Science and Machine Learning solution designed to forecast customer churn for telecommunication services.

- **Training & Pipeline Engineering**: A scikit-learn preprocessing and modeling pipeline ( + ) trained on customer data and serialized into .
- **API Deployment**: A lightweight Flask REST microservice that accepts customer JSON payloads, handles numeric data parsing, runs inference through the loaded pipeline, and returns predictions.

## Tech Stack

- **Language**: Python 3.10+
- **Machine Learning**: scikit-learn (Pipeline, ColumnTransformer, LogisticRegression, StandardScaler, OneHotEncoder, SimpleImputer)
- **Data Processing**: pandas, numpy
- **Serialization**: joblib
- **Web Server**: Flask, gunicorn

## Repository Structure



## Quick Start & Local Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the Flask Server:
   ```bash
   python app.py
   ```

## API Endpoint Specification

### 

Send a JSON payload containing customer attribute key-value pairs.

#### Sample Request:
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "Yes",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "Yes",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 55.85,
  "TotalCharges": 670.20
}
```

#### Sample Response:
```json
{
  "prediction": "No",
  "probabilities": {
    "No": "0.82",
    "Yes": "0.18"
  }
}
```

## Deployment Notes

- **Render**: Connect repository, set Environment to Python 3, Build Command to `pip install -r requirements.txt`, and Start Command to `gunicorn app:app`.
- **Hugging Face Spaces**: Deploy as a web server listening on port 7860.
