import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# Load synthetic incidents dataset
data_path = "data/incidents.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}. Please run generate_data.py first.")

df = pd.read_csv(data_path)

# Target variable mapping
# Map Low -> 0, Medium -> 1, High -> 2, Critical -> 3 for ordered classes
urgency_mapping = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
inv_urgency_mapping = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}
df["target"] = df["urgency_level"].map(urgency_mapping)

# Features and target
feature_cols = ["district", "incident_type", "reported_severity", "active_incidents_in_area", "population_density", "hour"]
X = df[feature_cols]
y = df["target"]

# Split data with stratification to maintain class balance in both subsets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Preprocessing pipeline
categorical_cols = ["district", "incident_type", "reported_severity"]
numerical_cols = ["active_incidents_in_area", "population_density", "hour"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numerical_cols)
    ]
)

# Model training pipeline (Random Forest Classifier with balanced class weights)
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, class_weight="balanced"))
    ]
)

print("Training Crisis Urgency Prediction Model (Random Forest)...")
pipeline.fit(X_train, y_train)

# Evaluation
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy on Test Set: {accuracy:.4f}")

# Confusion Matrix
print("\nConfusion Matrix:")
target_names = ["Low", "Medium", "High", "Critical"]
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, index=[f"Actual {n}" for n in target_names], columns=[f"Predicted {n}" for n in target_names])
print(cm_df)

# Classification Report (Precision, Recall, F1 per class)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

# Save model pickle
model_path = "models/urgency_model.pkl"
with open(model_path, "wb") as f:
    pickle.dump(pipeline, f)

print(f"Model successfully trained and saved to {model_path}!")
