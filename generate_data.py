import os
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Create data directory if it doesn't exist
os.makedirs("data", exist_ok=True)

# Seed for reproducibility
np.random.seed(42)
random.seed(42)

# Districts and metadata (from Karnataka state geometry context)
districts_data = {
    "Bengaluru": {"lat": 12.9716, "lon": 77.5946, "density": 4380},
    "Mysuru": {"lat": 12.2958, "lon": 76.6394, "density": 1200},
    "Mangaluru": {"lat": 12.9141, "lon": 74.8560, "density": 950},
    "Belagavi": {"lat": 15.8497, "lon": 74.4977, "density": 350},
    "Hubballi": {"lat": 15.3647, "lon": 75.1240, "density": 450},
    "Shivamogga": {"lat": 13.9299, "lon": 75.5681, "density": 250},
    "Tumakuru": {"lat": 13.3392, "lon": 77.1140, "density": 300},
    "Ballari": {"lat": 15.1394, "lon": 76.9214, "density": 200},
    "Hassan": {"lat": 13.0072, "lon": 76.1026, "density": 280},
    "Kalaburagi": {"lat": 17.3297, "lon": 76.8343, "density": 180}
}

districts = list(districts_data.keys())

# Incident types and associated agencies
incident_types_info = {
    "Fire Outbreak": {"primary_agency": "Fire Brigade", "base_urgency": 3, "description": "Structure fire reported in local urban zone"},
    "Medical Emergency": {"primary_agency": "Ambulance", "base_urgency": 1, "description": "Cardiac arrest/respiratory distress caller"},
    "Road Accident": {"primary_agency": "Ambulance", "base_urgency": 2, "description": "Multi-vehicle collision on main highway"},
    "Natural Disaster": {"primary_agency": "Disaster-Response", "base_urgency": 4, "description": "Flash flooding and structural collapse danger"},
    "Civil Unrest": {"primary_agency": "Police", "base_urgency": 3, "description": "Public protest escalating to violent clashes"},
    "Hazmat Leak": {"primary_agency": "Fire Brigade", "base_urgency": 4, "description": "Industrial gas leak in manufacturing facility"},
    "Search & Rescue": {"primary_agency": "Disaster-Response", "base_urgency": 2, "description": "Lost hikers reported in forested terrain"}
}

incident_types = list(incident_types_info.keys())
reported_severities = ["Low", "Medium", "High", "Critical"]
agencies = ["Ambulance", "Police", "Fire Brigade", "Disaster-Response"]

# Resource details by agency
resource_templates = {
    "Ambulance": [
        {"type": "ALS Ambulance", "capabilities": "Advanced Life Support,Patient Transport", "capacity": 1},
        {"type": "BLS Ambulance", "capabilities": "Basic Life Support,Patient Transport", "capacity": 1}
    ],
    "Fire Brigade": [
        {"type": "Heavy Rescue Engine", "capabilities": "Fire Suppression,Extraction,Rescue", "capacity": 5},
        {"type": "Hazmat Tender", "capabilities": "Hazmat Containment,Gas Detection", "capacity": 3}
    ],
    "Police": [
        {"type": "Patrol Cruiser", "capabilities": "Crowd Control,Patrol,Security", "capacity": 2},
        {"type": "Riot Van", "capabilities": "Crowd Control,Tactical Response,Security", "capacity": 8}
    ],
    "Disaster-Response": [
        {"type": "Rescue Boat", "capabilities": "Water Rescue,Flood Response", "capacity": 6},
        {"type": "Drone Unit", "capabilities": "Aerial Reconnaissance,Search & Rescue", "capacity": 2}
    ]
}

# Resource status pool
resource_statuses = ["Available", "Reserved", "Dispatched", "Unavailable", "Maintenance"]
status_weights = [70, 5, 15, 5, 5]  # Keep most resources available

# Incident status pool
incident_statuses = ["Reported", "Assessed", "Dispatched", "En Route", "On Scene", "Resolved"]

# ----------------- GENERATE HOSPITALS -----------------
print("Generating hospitals dataset...")
hospitals = []
hosp_counter = 1
for district, info in districts_data.items():
    # 1 to 2 hospitals per district
    num_hosp = random.choice([1, 2])
    for i in range(num_hosp):
        hosp_id = f"HOSP-{hosp_counter:03d}"
        hosp_name = f"{district} General Hospital" if i == 0 else f"{district} Emergency Care Center"
        lat = info["lat"] + random.uniform(-0.03, 0.03)
        lon = info["lon"] + random.uniform(-0.03, 0.03)
        total_beds = random.randint(50, 300)
        available_beds = int(total_beds * random.uniform(0.1, 0.4))  # 10% to 40% beds available
        hospitals.append({
            "hospital_id": hosp_id,
            "hospital_name": hosp_name,
            "district": district,
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "total_beds": total_beds,
            "available_beds": available_beds
        })
        hosp_counter += 1

df_hospitals = pd.DataFrame(hospitals)
df_hospitals.to_csv("data/hospitals.csv", index=False)

# ----------------- GENERATE DEPOTS -----------------
print("Generating depots dataset...")
depots = []
depot_counter = 1
for district, info in districts_data.items():
    # 1 depot per agency in each district
    for agency in agencies:
        depot_id = f"DEP-{depot_counter:03d}"
        depot_name = f"{district} {agency} HQ Depot"
        lat = info["lat"] + random.uniform(-0.04, 0.04)
        lon = info["lon"] + random.uniform(-0.04, 0.04)
        depots.append({
            "depot_id": depot_id,
            "depot_name": depot_name,
            "district": district,
            "agency": agency,
            "latitude": round(lat, 5),
            "longitude": round(lon, 5)
        })
        depot_counter += 1

df_depots = pd.DataFrame(depots)
df_depots.to_csv("data/depots.csv", index=False)

# ----------------- GENERATE RESOURCES -----------------
print("Generating resources dataset...")
resources = []
res_counter = 1
for depot_row in depots:
    # 3 to 6 resources per depot
    num_res = random.randint(3, 6)
    agency = depot_row["agency"]
    for _ in range(num_res):
        res_id = f"RES-{res_counter:04d}"
        template = random.choice(resource_templates[agency])
        status = random.choices(resource_statuses, weights=status_weights)[0]
        # Add slight offset from depot location
        lat = depot_row["latitude"] + random.uniform(-0.005, 0.005)
        lon = depot_row["longitude"] + random.uniform(-0.005, 0.005)
        
        resources.append({
            "resource_id": res_id,
            "resource_type": template["type"],
            "agency": agency,
            "depot": depot_row["depot_name"],
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "availability_status": status,
            "capabilities": template["capabilities"],
            "current_incident_id": np.nan if status != "Dispatched" else f"INC-{random.randint(5000, 9999)}",
            "capacity": template["capacity"]
        })
        res_counter += 1

df_resources = pd.DataFrame(resources)
df_resources.to_csv("data/resources.csv", index=False)

# ----------------- GENERATE INCIDENTS (TRAINING DATA) -----------------
print("Generating incidents dataset...")
incidents = []
inc_counter = 1001

# Start dates (last 365 days)
start_date = datetime.now() - timedelta(days=365)

# Generate 1000 incidents
num_incidents = 1000

for i in range(num_incidents):
    # 1. Choose district & location
    district = random.choice(districts)
    dist_info = districts_data[district]
    lat = dist_info["lat"] + random.uniform(-0.06, 0.06)
    lon = dist_info["lon"] + random.uniform(-0.06, 0.06)
    
    # 2. Incident parameters
    incident_type = random.choice(incident_types)
    type_info = incident_types_info[incident_type]
    primary_agency = type_info["primary_agency"]
    base_urg = type_info["base_urgency"]
    
    reported_severity = random.choice(reported_severities)
    sev_val = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}[reported_severity]
    
    # 3. Active incidents load in vicinity (0 to 8)
    active_incidents = random.choices([0, 1, 2, 3, 4, 5, 8], weights=[50, 25, 12, 6, 4, 2, 1])[0]
    active_val = 3 if active_incidents >= 5 else (2 if active_incidents >= 3 else (1 if active_incidents >= 1 else 0))
    
    # 4. Population density
    pop_density = int(dist_info["density"] + random.uniform(-100, 100))
    density_val = 2 if pop_density >= 3000 else (1 if pop_density >= 1000 else 0)
    
    # 5. Temporal
    days_offset = random.randint(0, 364)
    incident_date = start_date + timedelta(days=days_offset)
    hour = random.randint(0, 23)
    minute = random.randint(0, 59)
    inc_datetime = incident_date.replace(hour=hour, minute=minute).strftime("%Y-%m-%d %H:%M:%S")
    
    # Hour weighting
    if hour >= 22 or hour <= 4:
        hour_val = 2  # late night escalation risk
    elif (8 <= hour <= 10) or (17 <= hour <= 21):
        hour_val = 1  # peak transit/activity times
    else:
        hour_val = 0
        
    # 6. Calculate total urgency score & map to 4-class urgency_level
    score = base_urg + sev_val + active_val + density_val + hour_val
    
    # Thresholds for four classes: Low (score <= 5), Medium (6-8), High (9-11), Critical (>= 12)
    if score >= 12:
        urgency_level = "Critical"
    elif score >= 9:
        urgency_level = "High"
    elif score >= 6:
        urgency_level = "Medium"
    else:
        urgency_level = "Low"
        
    status = random.choice(incident_statuses)
    
    incidents.append({
        "incident_id": f"INC-{inc_counter}",
        "datetime": inc_datetime,
        "district": district,
        "incident_type": incident_type,
        "latitude": round(lat, 5),
        "longitude": round(lon, 5),
        "reported_severity": reported_severity,
        "active_incidents_in_area": active_incidents,
        "population_density": pop_density,
        "hour": hour,
        "urgency_level": urgency_level,
        "status": status,
        "primary_agency": primary_agency,
        "description": f"{type_info['description']} in {district} sector."
    })
    inc_counter += 1

df_incidents = pd.DataFrame(incidents)
df_incidents.to_csv("data/incidents.csv", index=False)

print(f"Successfully generated datasets:")
print(f" - data/hospitals.csv: {len(df_hospitals)} records")
print(f" - data/depots.csv: {len(df_depots)} records")
print(f" - data/resources.csv: {len(df_resources)} records")
print(f" - data/incidents.csv: {len(df_incidents)} records")
print("\nIncident Urgency Distribution:")
print(df_incidents["urgency_level"].value_counts())
