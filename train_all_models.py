import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib

# Paths
RAW_PATH = "data_raw"   # folder with raw CSVs
MODEL_PATH = "models"    # folder to save trained models
os.makedirs(MODEL_PATH, exist_ok=True)

def train_model(csv_file):
    df = pd.read_csv(csv_file)

    # Strip column name spaces
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        print(f"Skipping {csv_file} – no 'Label' column")
        return

    # Encode labels
    le = LabelEncoder()
    df["Label"] = le.fit_transform(df["Label"])

    X = df.drop(columns=["Label"])
    y = df["Label"]

    # Remove inf and clip extreme values
    X = X.replace([np.inf, -np.inf], 0)
    X = X.clip(-1e10, 1e10)

    # Skip files with only one class
    if len(np.unique(y)) < 2:
        print(f"Skipping {csv_file} – only one class present")
        return

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train baseline Random Forest
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\nFile: {os.path.basename(csv_file)}")
    print(f"Accuracy: {acc:.2f}, Precision: {prec:.2f}, Recall: {rec:.2f}, F1-score: {f1:.2f}")
    print(f"Confusion Matrix:\n{cm}")

    # Save model
    model_file = os.path.join(MODEL_PATH, f"{os.path.basename(csv_file).replace('.csv','')}_rf_model.joblib")
    joblib.dump(clf, model_file)
    print(f"✅ Model saved to {model_file}")

# Loop through all raw CSVs
for file in os.listdir(RAW_PATH):
    if file.endswith(".csv"):
        train_model(os.path.join(RAW_PATH, file))
