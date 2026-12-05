
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

NUMERIC = [
    "applicant_income", "loan_amount",
    "credit_score", "employment_years"
]

CATEGORICAL = ["education", "property_area"]

def preprocess_data(df):
    df = df.drop_duplicates()
    X = df.drop("loan_status", axis=1)
    y = df["loan_status"]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), NUMERIC),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), CATEGORICAL)
    ])

    return X, y, preprocessor

def train_model(df):
    X, y, preprocessor = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2,
        random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42
        )
    }

    best_model = None
    best_score = -1
    best_name = ""

    for name, classifier in models.items():
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        score = f1_score(
            y_test, predictions,
            pos_label="approved", zero_division=0
        )

        print(name, "F1 Score:", score)

        if score > best_score:
            best_score = score
            best_model = model
            best_name = name

    return best_model, best_score, best_name

if __name__ == "__main__":
    df = pd.read_csv("set3_loan_approval.csv")
    model, score, name = train_model(df)

    joblib.dump(model, "best_model.pkl")

    print("Best model:", name)
    print("Best F1 score:", score)
    print("Model saved successfully")
