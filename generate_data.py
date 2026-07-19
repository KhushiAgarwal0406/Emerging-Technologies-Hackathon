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

# Districts and metadata
districts_data = {
    "Bengaluru": {"lat": 12.9716, "lon": 77.5946, "density": 4380, "stations": ["Koramangala PS", "Indiranagar PS", "Majestic PS", "Whitefield PS", "Jayanagar PS"]},
    "Mysuru": {"lat": 12.2958, "lon": 76.6394, "density": 1200, "stations": ["Lashkar PS", "Devaraja PS", "Vidyaranyapuram PS", "Jayalakshmipuram PS"]},
    "Mangaluru": {"lat": 12.9141, "lon": 74.8560, "density": 950, "stations": ["Pandeshwar PS", "Kadri PS", "Urwa PS", "Kavoor PS"]},
    "Belagavi": {"lat": 15.8497, "lon": 74.4977, "density": 350, "stations": ["Khade Bazar PS", "Camp PS", "Shahapur PS", "Market PS"]},
    "Hubballi": {"lat": 15.3647, "lon": 75.1240, "density": 450, "stations": ["Suburban PS", "Gokul Road PS", "Town PS", "Keshwapur PS"]},
    "Shivamogga": {"lat": 13.9299, "lon": 75.5681, "density": 250, "stations": ["Doddapete PS", "Kote PS", "Tunga Nagar PS"]},
    "Tumakuru": {"lat": 13.3392, "lon": 77.1140, "density": 300, "stations": ["Town PS", "Kyathsandra PS", "New Extension PS"]},
    "Ballari": {"lat": 15.1394, "lon": 76.9214, "density": 200, "stations": ["Cowrabazaar PS", "Gandhinagar PS", "Brucepet PS"]},
    "Hassan": {"lat": 13.0072, "lon": 76.1026, "density": 280, "stations": ["Extension PS", "Pension Mohalla PS", "Gorur PS"]},
    "Kalaburagi": {"lat": 17.3297, "lon": 76.8343, "density": 180, "stations": ["Chowk PS", "Station Bazar PS", "Raghavendra Nagar PS"]}
}

districts = list(districts_data.keys())

crime_types = ["Theft", "Robbery", "Assault", "Burglary", "Cybercrime", "Drug Trafficking", "Homicide"]

crime_weights_map = {
    "Homicide": 3,
    "Drug Trafficking": 3,
    "Robbery": 2,
    "Burglary": 2,
    "Assault": 1,
    "Cybercrime": 1,
    "Theft": 0
}

modus_operandi_map = {
    "Theft": [
        "Forced entry into locked house", 
        "Pickpocketing in crowded bus", 
        "Shoplifting during business hours", 
        "Stealing parked two-wheeler using master key", 
        "Snatching mobile phone from pedestrian"
    ],
    "Robbery": [
        "Highway robbery at knife-point", 
        "Threatened shopkeeper with weapon", 
        "Mugged pedestrian in dark alley", 
        "ATM robbery by disabling CCTV"
    ],
    "Assault": [
        "Physical altercation in bar", 
        "Domestic violence incident", 
        "Street fight due to road rage", 
        "Neighbor dispute turning violent"
    ],
    "Burglary": [
        "Night-time break-in through window", 
        "Looted commercial warehouse", 
        "Safe-cracking at retail store", 
        "Residential break-in during holidays"
    ],
    "Cybercrime": [
        "Phishing email stealing bank credentials", 
        "Ransomware attack on local business", 
        "Online identity theft and financial fraud", 
        "SIM swapping and OTP interception"
    ],
    "Drug Trafficking": [
        "Possession of synthetic drugs for distribution", 
        "Interception of contraband in transport vehicle", 
        "Peddling narcotics near educational institution"
    ],
    "Homicide": [
        "Fatal stabbing during group clash", 
        "Premeditated murder over property dispute", 
        "Crime of passion following heated argument"
    ]
}

location_types = ["Residential", "Commercial", "Highway", "Public Park", "Bank/ATM", "Industrial", "Remote Area"]

# Generate suspect and victim pools
suspect_first_names = ["Ramesh", "Vikram", "Anand", "Karthik", "Suresh", "Vijay", "Satish", "Prakash", "Manjunath", "Srinivas", "Rahul", "Amit", "Rajesh", "Sunil", "Abhishek", "Deepak", "Sandesh", "Ganesh", "Raghav", "Nikhil"]
suspect_last_names = ["Kumar", "Singh", "Rao", "Gowda", "Patil", "Shetty", "Nayak", "Joshi", "Bhat", "Reddy", "Chavan", "Desai", "Mogaveera", "Hegde", "Acharya", "Prasad", "Naidu", "Siddaraju", "Kulkarni", "Kempanna"]

victim_first_names = ["Sunita", "Aarav", "Priya", "Siddharth", "Meera", "Aditya", "Rohan", "Ananya", "Divya", "Karan", "Sneha", "Varun", "Neha", "Preeti", "Sanjay", "Kavitha", "Shwetha", "Harish", "Gita", "Vinay"]
victim_last_names = ["Sharma", "Hegde", "Iyengar", "Memon", "Pai", "Naik", "D'Souza", "Kaur", "Das", "Menon", "Shenoy", "Babu", "Aradhya", "Venkatesh", "Kurian", "Gopinath", "Swamy", "Namboothiri", "Chawla", "Sen"]

suspect_pool = []
for i in range(1, 151):
    f = random.choice(suspect_first_names)
    l = random.choice(suspect_last_names)
    suspect_pool.append(f"S-{1000 + i:04d} ({f} {l})")

victim_pool = []
for i in range(1, 401):
    f = random.choice(victim_first_names)
    l = random.choice(victim_last_names)
    victim_pool.append(f"V-{2000 + i:04d} ({f} {l})")

# We want some suspects to be repeat offenders.
# Top 15 suspects are repeat offenders.
repeat_suspects = suspect_pool[:15]
other_suspects = suspect_pool[15:]

# Base date range (last 1 year)
start_date = datetime.now() - timedelta(days=365)

# Rejection Sampling loop to create balanced dataset (exactly 250 of each class)
target_per_class = 250
counts = {"Low": 0, "Medium": 0, "High": 0}
records = []
case_counter = 1001

print("Generating balanced dataset using rejection sampling...")

# Define explicit function to compute score
def calculate_score(crime_type, severity, prev_crimes, density, hour):
    # 1. Crime Type weight
    c_w = crime_weights_map[crime_type]
    # 2. Severity weight
    s_w = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}[severity]
    # 3. Previous crime count weight
    if prev_crimes >= 8:
        p_w = 4
    elif prev_crimes >= 3:
        p_w = 2
    elif prev_crimes >= 1:
        p_w = 1
    else:
        p_w = 0
    # 4. Population density weight
    if density >= 3000:
        d_w = 3
    elif density >= 1000:
        d_w = 2
    elif density >= 300:
        d_w = 1
    else:
        d_w = 0
    # 5. Hour weight
    if hour >= 22 or hour <= 4:
        h_w = 2
    elif hour >= 17 and hour < 22:
        h_w = 1
    else:
        h_w = 0
        
    return c_w + s_w + p_w + d_w + h_w

# Loop until all classes have enough records
while min(counts.values()) < target_per_class:
    # 1. Choose district
    district = random.choice(districts)
    dist_info = districts_data[district]
    police_station = random.choice(dist_info["stations"])
    
    # 2. Coordinates
    lat = dist_info["lat"] + random.uniform(-0.06, 0.06)
    lon = dist_info["lon"] + random.uniform(-0.06, 0.06)
    
    # 3. Choose crime type
    # For Homicide and Drug Trafficking, we want higher severity
    crime_type = random.choice(crime_types)
    location_type = random.choice(location_types)
    modus_operandi = random.choice(modus_operandi_map[crime_type])
    
    # 4. Choose severity
    if crime_type == "Homicide":
        severity = "Critical"
    elif crime_type == "Drug Trafficking":
        severity = random.choices(["High", "Critical"], weights=[60, 40])[0]
    elif crime_type == "Robbery":
        severity = random.choices(["Medium", "High", "Critical"], weights=[30, 50, 20])[0]
    elif crime_type == "Burglary":
        severity = random.choices(["Medium", "High", "Critical"], weights=[50, 40, 10])[0]
    elif crime_type == "Assault":
        severity = random.choices(["Low", "Medium", "High"], weights=[25, 55, 20])[0]
    elif crime_type == "Cybercrime":
        severity = random.choices(["Low", "Medium", "High"], weights=[30, 50, 20])[0]
    else: # Theft
        severity = random.choices(["Low", "Medium", "High"], weights=[65, 25, 10])[0]
        
    # 5. Choose suspect and previous crime count
    # 35% chance to assign a repeat suspect, 65% for a normal suspect
    if random.random() < 0.35:
        suspect = random.choice(repeat_suspects)
        previous_crime_count = random.randint(3, 18)
    else:
        suspect = random.choice(other_suspects)
        previous_crime_count = random.choices([0, 1, 2], weights=[75, 18, 7])[0]
        
    victim = random.choice(victim_pool)
    population_density = int(dist_info["density"] + random.uniform(-120, 120))
    
    # 6. Hour and date
    days_offset = random.randint(0, 364)
    crime_date = start_date + timedelta(days=days_offset)
    date_str = crime_date.strftime("%Y-%m-%d")
    
    hour = random.randint(0, 23)
    minute = random.randint(0, 59)
    time_str = f"{hour:02d}:{minute:02d}"
    
    # 7. Compute score and risk level
    score = calculate_score(crime_type, severity, previous_crime_count, population_density, hour)
    
    if score >= 10:
        risk_level = "High"
    elif score >= 5:
        risk_level = "Medium"
    else:
        risk_level = "Low"
        
    # Rejection sampling check
    if counts[risk_level] < target_per_class:
        case_id = f"CN-{datetime.now().year}-{case_counter}"
        case_counter += 1
        
        records.append({
            "case_id": case_id,
            "date": date_str,
            "time": time_str,
            "district": district,
            "police_station": police_station,
            "crime_type": crime_type,
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "suspect_id": suspect,
            "victim_id": victim,
            "location_type": location_type,
            "modus_operandi": modus_operandi,
            "severity": severity,
            "population_density": population_density,
            "previous_crime_count": previous_crime_count,
            "risk_level": risk_level
        })
        counts[risk_level] += 1

# Save to DataFrame and CSV
df = pd.DataFrame(records)
df.to_csv("data/crime_data.csv", index=False)
print(f"Successfully generated balanced dataset with {len(df)} records in data/crime_data.csv!")
print("Class counts:")
print(df["risk_level"].value_counts())
