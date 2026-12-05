
import pandas as pd
from train import preprocess_data, train_model

def test_preprocessing():
    df = pd.read_csv("set3_loan_approval.csv")
    X, y, preprocessor = preprocess_data(df)

    assert len(X) == len(y)
    assert "loan_status" not in X.columns
    assert "loan_status" in df.columns

def test_model_training():
    df = pd.read_csv("set3_loan_approval.csv")
    model, score, name = train_model(df)

    assert model is not None
    assert 0 <= score <= 1
    assert name in ["Logistic Regression", "Random Forest"]

def test_prediction():
    df = pd.read_csv("set3_loan_approval.csv")
    model, score, name = train_model(df)

    prediction = model.predict(df.drop("loan_status", axis=1).head(5))

    assert len(prediction) == 5
    assert set(prediction).issubset({"approved", "rejected"})
