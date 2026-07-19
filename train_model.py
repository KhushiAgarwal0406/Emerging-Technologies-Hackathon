import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# Load synthetic crime dataset
data_path = "data/crime_data.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}. Please run generate_data.py first.")

df = pd.read_csv(data_path)

# Feature engineering: Extract hour from time
df["hour"] = df["time"].apply(lambda x: int(x.split(":")[0]))

# Target variable mapping
# Map Low -> 0, Medium -> 1, High -> 2 for ordered classes
risk_mapping = {"Low": 0, "Medium": 1, "High": 2}
inv_risk_mapping = {0: "Low", 1: "Medium", 2: "High"}
df["target"] = df["risk_level"].map(risk_mapping)

# Features and target
feature_cols = ["district", "crime_type", "severity", "previous_crime_count", "population_density", "hour"]
X = df[feature_cols]
y = df["target"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Preprocessing pipeline
categorical_cols = ["district", "crime_type", "severity"]
numerical_cols = ["previous_crime_count", "population_density", "hour"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numerical_cols)
    ]
)

# Model training pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, class_weight="balanced"))
    ]
)

print("Training Crime Risk Prediction Model (Random Forest)...")
pipeline.fit(X_train, y_train)

# Evaluation
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy on Test Set: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Low", "Medium", "High"]))

# Save model pickle
model_path = "models/risk_model.pkl"
with open(model_path, "wb") as f:
    pickle.dump(pipeline, f)

print(f"Model successfully trained and saved to {model_path}!")
