
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Loan Approval Prediction API")

model = joblib.load("best_model.pkl")

class Applicant(BaseModel):
    applicant_income: float
    loan_amount: float
    credit_score: float
    employment_years: int
    education: str
    property_area: str

@app.get("/")
def home():
    return {"message": "Loan Approval Prediction API is running"}

@app.post("/predict")
def predict(data: Applicant):

    applicant_data = [[
        data.applicant_income,
        data.loan_amount,
        data.credit_score,
        data.employment_years,
        data.education,
        data.property_area
    ]]

    import pandas as pd

    columns = [
        "applicant_income",
        "loan_amount",
        "credit_score",
        "employment_years",
        "education",
        "property_area"
    ]

    input_df = pd.DataFrame(
        applicant_data, columns=columns
    )

    prediction = model.predict(input_df)[0]

    return {
        "loan_status_prediction": str(prediction)
    }
