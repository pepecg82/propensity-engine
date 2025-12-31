from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Purchase Propensity Engine")

# 1. LOAD ARTIFACTS
# We load the dictionary we saved earlier
artifacts = joblib.load('propensity_model.pkl')
model = artifacts["model"]
model_features = artifacts["features"] # This is the list of columns the model EXPECTS

# 2. DEFINE INPUT
# These are the fields the website will send us
class SessionData(BaseModel):
    Administrative: int
    Administrative_Duration: float
    Informational: int
    Informational_Duration: float
    ProductRelated: int
    ProductRelated_Duration: float
    BounceRates: float
    ExitRates: float
    PageValues: float
    SpecialDay: float
    Month: str        # e.g. "May", "Nov"
    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int
    VisitorType: str  # e.g. "Returning_Visitor"
    Weekend: bool

@app.post("/predict")
def predict_propensity(item: SessionData):
    # A. Convert JSON to DataFrame
    input_data = pd.DataFrame([item.dict()])

    # B. ONE-HOT ENCODING
    # This turns "Month: Feb" into "Month_Feb: 1"
    input_data = pd.get_dummies(input_data)

    # C. ALIGNMENT (The Crucial Step)
    # The get_dummies above might produce DIFFERENT columns than training
    # (e.g., if we only send "Feb", we won't get a "Month_Dec" column).
    # We force the dataframe to have the exact same columns as the training set.
    # missing columns get filled with 0.
    input_data = input_data.reindex(columns=model_features, fill_value=0)

    # D. PREDICT
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    return {
        "is_buyer": bool(prediction),
        "buy_probability": float(probability),
        "segment": "High Value" if probability > 0.7 else "Low Value"
    }