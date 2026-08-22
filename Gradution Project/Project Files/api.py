from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("hr_model.joblib")
scaler = joblib.load("scaler.joblib")
feature_columns = joblib.load("feature_columns.joblib")
numerical_features = joblib.load("model_metadata.pkl")["numerical_features"]


class EmployeeInput(BaseModel):
    city_development_index: float
    training_hours: int
    experience: int
    company_size: int


@app.post("/predict")
def predict(data: EmployeeInput):
    df = pd.DataFrame([data.dict()])

    df = df.reindex(columns=numerical_features, fill_value=0)

    df[numerical_features] = scaler.transform(
        df[numerical_features]
    )

    df = df.reindex(columns=feature_columns, fill_value=0)

    prediction = int(model.predict(df)[0])

    return {"prediction": prediction}