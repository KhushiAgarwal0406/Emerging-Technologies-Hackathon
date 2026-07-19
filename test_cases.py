import os
import pickle
import pandas as pd
from allocation_engine import allocate_resources

# Load the trained urgency model
model_path = "models/urgency_model.pkl"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Urgency model not found at {model_path}. Please run train_model.py first.")

with open(model_path, "rb") as f:
    model = pickle.load(f)

# Define test scenarios
test_incidents = [
    {
        "incident_id": "TEST-INC-001",
        "name": "Scenario 1: Minor Medical Call (Low Urgency)",
        "district": "Tumakuru",
        "incident_type": "Medical Emergency",
        "reported_severity": "Low",
        "active_incidents_in_area": 0,
        "population_density": 300,
        "hour": 11,
        "latitude": 13.3392,
        "longitude": 77.1140
    },
    {
        "incident_id": "TEST-INC-002",
        "name": "Scenario 2: Traffic Collision (Medium Urgency)",
        "district": "Mysuru",
        "incident_type": "Road Accident",
        "reported_severity": "Medium",
        "active_incidents_in_area": 2,
        "population_density": 1200,
        "hour": 18,
        "latitude": 12.2958,
        "longitude": 76.6394
    },
    {
        "incident_id": "TEST-INC-003",
        "name": "Scenario 3: Escalating Riot (High Urgency)",
        "district": "Bengaluru",
        "incident_type": "Civil Unrest",
        "reported_severity": "High",
        "active_incidents_in_area": 4,
        "population_density": 4380,
        "hour": 22,
        "latitude": 12.9716,
        "longitude": 77.5946
    },
    {
        "incident_id": "TEST-INC-004",
        "name": "Scenario 4: Industrial Gas Leak (Critical Urgency)",
        "district": "Mangaluru",
        "incident_type": "Hazmat Leak",
        "reported_severity": "Critical",
        "active_incidents_in_area": 6,
        "population_density": 950,
        "hour": 3,
        "latitude": 12.9141,
        "longitude": 74.8560
    }
]

df_test = pd.DataFrame(test_incidents)

print("=" * 80)
print("EVALUATING CRISISNEXUS AI BACKEND")
print("=" * 80)

# Evaluate ML Predictions
print("\n--- 1. Evaluating Machine Learning Predictions ---")
features = ["district", "incident_type", "reported_severity", "active_incidents_in_area", "population_density", "hour"]
preds = model.predict(df_test[features])
probs = model.predict_proba(df_test[features])

urgency_labels = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}

for idx, inc in enumerate(test_incidents):
    pred_idx = preds[idx]
    pred_label = urgency_labels[pred_idx]
    confidence = probs[idx][pred_idx] * 100
    print(f"\nIncident: {inc['name']}")
    print(f"Inputs  : Type={inc['incident_type']}, Severity={inc['reported_severity']}, NearActive={inc['active_incidents_in_area']}, Hour={inc['hour']}")
    print(f"Predicted Urgency: {pred_label} (Confidence: {confidence:.1f}%)")
    print(f"Probabilities    : Low: {probs[idx][0]*100:.1f}%, Med: {probs[idx][1]*100:.1f}%, High: {probs[idx][2]*100:.1f}%, Critical: {probs[idx][3]*100:.1f}%")

# Test Allocation Engine
print("\n--- 2. Evaluating Allocation Engine ---")
for idx, inc in enumerate(test_incidents):
    pred_urgency = urgency_labels[preds[idx]]
    print(f"\nDispatching for: {inc['name']}")
    
    # Run allocation
    res = allocate_resources(
        incident_id=inc["incident_id"],
        incident_type=inc["incident_type"],
        lat=inc["latitude"],
        lon=inc["longitude"],
        urgency_level=pred_urgency,
        reported_severity=inc["reported_severity"]
    )
    
    if res["allocated"]:
        print(f"  Status: SUCCESS")
        print(f"  Assigned Resource: {res['selected_resource_ids'][0]} ({res['resource_type']})")
        print(f"  Estimated Response Time: {res['estimated_response_time']} mins (Distance: {res['distance_km']} km)")
        print(f"  Allocation Score: {res['allocation_score']}")
        print(f"  Explanation: {res['explanation']}")
        if res.get("hospital_assigned"):
            print(f"  Hospital Destination: {res['hospital_assigned']} ({res['hospital_distance_km']} km)")
        if res.get("warning"):
            print(f"  Warning: {res['warning']}")
    else:
        print(f"  Status: FAILED")
        print(f"  Warning: {res.get('warning') or res.get('error')}")

# Test Resource Exclusivity (Double Booking Prevention)
print("\n--- 3. Verifying Double-Booking Prevention ---")
# Query resources status from data/resources.csv
df_resources = pd.read_csv("data/resources.csv")
assigned_res_id = test_incidents[0]["incident_id"] # The first test incident's resource ID is what we want to verify
# Let's read resources CSV again to show changes
dispatched_units = df_resources[df_resources["availability_status"] == "Dispatched"]
print(f"Active Dispatched Units in database: {len(dispatched_units)}")
for _, row in dispatched_units.head(3).iterrows():
    print(f"  Resource ID: {row['resource_id']}, Type: {row['resource_type']}, Status: {row['availability_status']}, Incident ID: {row['current_incident_id']}")

# Test Resource Depletion and Fallback Warning
print("\n--- 4. Testing Fleet Depletion & Fallback warnings ---")
# We will continuously allocate ambulances in Shivamogga to exhaust their availability and test warnings
print("Depleting Ambulance resources in Shivamogga...")
shivamogga_lat, shivamogga_lon = 13.9299, 75.5681

# Dispatch 10 ambulances sequentially to see if fallback or depletion triggers
for i in range(1, 15):
    res = allocate_resources(
        incident_id=f"DEPLETE-INC-{i}",
        incident_type="Medical Emergency",
        lat=shivamogga_lat,
        lon=shivamogga_lon,
        urgency_level="High",
        reported_severity="High"
    )
    if not res["allocated"]:
        print(f"  Dispatch {i} Failed: {res.get('warning')}")
        break
    else:
        log_str = f"  Dispatch {i} -> Assigned: {res['selected_resource_ids'][0]} ({res['resource_type']}) from {res['responding_agencies'][0]}"
        if res.get("warning"):
            log_str += f" [WARNING: {res['warning']}]"
        print(log_str)

print("\nCrisisNexus AI Backend Validation Complete.")
print("=" * 80)
