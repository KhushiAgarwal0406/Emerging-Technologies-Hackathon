import pickle
import pandas as pd

# Load the trained model
with open("models/risk_model.pkl", "rb") as f:
    model = pickle.load(f)

# Test cases
test_cases = [
    {
        "name": "Low Risk Case",
        "district": "Tumakuru",
        "crime_type": "Theft",
        "severity": "Low",
        "previous_crime_count": 0,
        "population_density": 500,
        "hour": 11
    },
    {
        "name": "Medium Risk Case",
        "district": "Ballari",
        "crime_type": "Assault",
        "severity": "Medium",
        "previous_crime_count": 3,
        "population_density": 1800,
        "hour": 20
    },
    {
        "name": "High Risk Case",
        "district": "Bengaluru",
        "crime_type": "Homicide",
        "severity": "Critical",
        "previous_crime_count": 15,
        "population_density": 4500,
        "hour": 23
    }
]

df_test = pd.DataFrame(test_cases)
print("Evaluating test cases...")

# Predict
preds = model.predict(df_test[["district", "crime_type", "severity", "previous_crime_count", "population_density", "hour"]])
probs = model.predict_proba(df_test[["district", "crime_type", "severity", "previous_crime_count", "population_density", "hour"]])

risk_labels = {0: "Low", 1: "Medium", 2: "High"}

for idx, tc in enumerate(test_cases):
    pred_idx = preds[idx]
    pred_label = risk_labels[pred_idx]
    confidence = probs[idx][pred_idx] * 100
    print(f"\nTest Case: {tc['name']}")
    print(f"Inputs: District={tc['district']}, Crime={tc['crime_type']}, Severity={tc['severity']}, PrevCrimes={tc['previous_crime_count']}, Density={tc['population_density']}, Hour={tc['hour']}")
    print(f"Predicted Risk: {pred_label} (Confidence: {confidence:.2f}%)")
    print(f"Low prob: {probs[idx][0]*100:.1f}%, Medium prob: {probs[idx][1]*100:.1f}%, High prob: {probs[idx][2]*100:.1f}%")
