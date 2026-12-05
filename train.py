"""
Loan Approval Prediction
Beginner-friendly ML training script.
Run from this project folder: python src/train.py
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, classification_report)
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "sample_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
target = "loan_approved"
X = df.drop(columns=[target])
y = df[target]

# Small demo dataset: use a larger, representative dataset for meaningful evaluation.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
print(classification_report(y_test, predictions, zero_division=0))
joblib.dump(model, MODEL_DIR / "model.joblib")
print("Model saved to:", MODEL_DIR / "model.joblib")
