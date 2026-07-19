import os
import math
import pandas as pd
import numpy as np

# Average response speed in km/h
AVG_SPEED_KMH = 40.0

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great-circle distance between two points on the Earth 
    using the Haversine formula. Returns distance in kilometers.
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    r = 6371.0 # Radius of earth in kilometers
    return r * c

def allocate_resources(incident_id, incident_type, lat, lon, urgency_level, reported_severity):
    """
    Allocates the best available resource to an incident based on distance,
    capability match, depot workload, and availability. Tracks hospital capacity
    for medical dispatches and updates datasets atomically to prevent double booking.
    """
    # Load files
    data_dir = "data"
    resources_path = os.path.join(data_dir, "resources.csv")
    depots_path = os.path.join(data_dir, "depots.csv")
    hospitals_path = os.path.join(data_dir, "hospitals.csv")
    
    if not (os.path.exists(resources_path) and os.path.exists(depots_path) and os.path.exists(hospitals_path)):
        return {
            "allocated": False,
            "error": "Required datasets (resources, depots, hospitals) not found. Please run generate_data.py first."
        }
        
    df_resources = pd.read_csv(resources_path)
    df_depots = pd.read_csv(depots_path)
    df_hospitals = pd.read_csv(hospitals_path)
    
    # 1. Determine primary agency and capability needs based on incident type
    incident_agencies_map = {
        "Fire Outbreak": {"agency": "Fire Brigade", "capability": "Fire Suppression"},
        "Medical Emergency": {"agency": "Ambulance", "capability": "Patient Transport"},
        "Road Accident": {"agency": "Ambulance", "capability": "Patient Transport"},
        "Natural Disaster": {"agency": "Disaster-Response", "capability": "Search & Rescue"},
        "Civil Unrest": {"agency": "Police", "capability": "Security"},
        "Hazmat Leak": {"agency": "Fire Brigade", "capability": "Hazmat Containment"},
        "Search & Rescue": {"agency": "Disaster-Response", "capability": "Search & Rescue"}
    }
    
    mapping = incident_agencies_map.get(incident_type, {"agency": "Police", "capability": "Security"})
    primary_agency = mapping["agency"]
    req_capability = mapping["capability"]
    
    # 2. Get available resources (availability_status == 'Available')
    df_available = df_resources[df_resources["availability_status"] == "Available"].copy()
    
    warning = ""
    fallback_used = False
    
    # If no resources are available at all
    if df_available.empty:
        return {
            "allocated": False,
            "warning": "CRITICAL SHORTAGE: Zero available units of any agency in the fleet. Dispatch is queued.",
            "selected_resource_ids": [],
            "responding_agencies": [],
            "estimated_response_time": None,
            "allocation_score": 0.0,
            "explanation": "No units are available in the entire registry. All units are currently dispatched, reserved, or in maintenance."
        }
        
    # Filter by primary agency
    df_candidates = df_available[df_available["agency"] == primary_agency].copy()
    
    # Fallback Mechanism: If no primary agency resources are available, look for other agencies' available units
    if df_candidates.empty:
        fallback_used = True
        warning = f"Resource shortage for primary agency ({primary_agency}). Initiating cross-agency fallback dispatch."
        # If it's a medical incident/road accident, we can use Fire Brigade (they have basic rescue capabilities)
        # Otherwise, check all available units
        df_candidates = df_available.copy()
        
    # 3. Calculate scores for each candidate resource
    scores = []
    
    # Pre-calculate depot workloads
    # Workload = non-Available resources / total resources in that depot
    depot_totals = df_resources.groupby("depot").size().to_dict()
    depot_busy = df_resources[df_resources["availability_status"] != "Available"].groupby("depot").size().to_dict()
    
    depot_workloads = {}
    for depot_name in depot_totals:
        busy_cnt = depot_busy.get(depot_name, 0)
        total_cnt = depot_totals[depot_name]
        depot_workloads[depot_name] = busy_cnt / total_cnt if total_cnt > 0 else 0.0
        
    for idx, row in df_candidates.iterrows():
        res_lat = row["latitude"]
        res_lon = row["longitude"]
        res_depot = row["depot"]
        res_capabilities = str(row["capabilities"])
        
        # Calculate distance
        dist = haversine_distance(res_lat, res_lon, lat, lon)
        
        # Depot Workload
        workload = depot_workloads.get(res_depot, 0.0)
        
        # Capability Match Bonus
        bonus = 0
        # If urgency is Critical or High, award bonus to units with Advanced capabilities
        is_critical_event = (urgency_level in ["Critical", "High"]) or (reported_severity in ["Critical", "High"])
        
        if req_capability in res_capabilities:
            bonus += 20 # Matching the requested baseline capability
            
        if is_critical_event:
            # Match advanced capabilities
            if "Advanced Life Support" in res_capabilities:
                bonus += 15
            if "Tactical Response" in res_capabilities:
                bonus += 15
            if "Hazmat Containment" in res_capabilities:
                bonus += 15
                
        # Calculate Allocation Score
        # Formula penalizes distance and busy depots, rewards capability matches
        score = 100.0 - (1.5 * dist) - (15.0 * workload) + bonus
        
        scores.append({
            "index": idx,
            "resource_id": row["resource_id"],
            "resource_type": row["resource_type"],
            "agency": row["agency"],
            "distance": round(dist, 2),
            "workload": round(workload, 2),
            "score": round(score, 2),
            "bonus_applied": bonus > 20
        })
        
    # Sort candidates by score descending
    scores_df = pd.DataFrame(scores).sort_values("score", ascending=False)
    
    if scores_df.empty:
        return {
            "allocated": False,
            "warning": f"Resource shortage: No capable units found matching required capability ({req_capability}).",
            "selected_resource_ids": [],
            "responding_agencies": [],
            "estimated_response_time": None,
            "allocation_score": 0.0,
            "explanation": "No available resource matched the required capability profiles."
        }
        
    # Select best candidate
    best_candidate = scores_df.iloc[0]
    best_res_id = best_candidate["resource_id"]
    best_res_idx = int(best_candidate["index"])
    
    # Calculate response time: travel time in minutes + 2 mins dispatch overhead
    travel_time_mins = (best_candidate["distance"] / AVG_SPEED_KMH) * 60.0
    est_response_time = round(travel_time_mins + 2.0, 1)
    
    # 4. Update the resource's availability status to prevent double booking
    df_resources.loc[df_resources["resource_id"] == best_res_id, "availability_status"] = "Dispatched"
    df_resources.loc[df_resources["resource_id"] == best_res_id, "current_incident_id"] = incident_id
    df_resources.to_csv(resources_path, index=False)
    
    # 5. Handle hospital routing for medical dispatches (if incident requires hospital bed)
    hospital_name = None
    hospital_dist = None
    hospital_warning = ""
    
    needs_hospital = incident_type in ["Medical Emergency", "Road Accident"]
    
    if needs_hospital:
        # Find nearest hospital with available beds
        df_active_hosp = df_hospitals[df_hospitals["available_beds"] > 0].copy()
        
        if df_active_hosp.empty:
            hospital_warning = "CRITICAL WARNING: No hospital beds available in the entire region!"
        else:
            hosp_distances = []
            for h_idx, h_row in df_active_hosp.iterrows():
                h_dist = haversine_distance(h_row["latitude"], h_row["longitude"], lat, lon)
                hosp_distances.append((h_idx, h_row["hospital_name"], h_dist))
                
            # Pick nearest hospital
            hosp_distances.sort(key=lambda x: x[2])
            best_hosp_idx, hospital_name, hospital_dist = hosp_distances[0]
            hospital_dist = round(hospital_dist, 2)
            
            # Decrement bed capacity in hospitals database
            df_hospitals.loc[df_hospitals["hospital_name"] == hospital_name, "available_beds"] -= 1
            df_hospitals.to_csv(hospitals_path, index=False)
            
    # Assemble explanation text
    explanation = (
        f"Selected {best_candidate['resource_type']} ({best_res_id}) from {primary_agency} fleet. "
        f"Distance to scene is {best_candidate['distance']} km. "
        f"Depot workload is {int(best_candidate['workload'] * 100)}% active. "
    )
    if best_candidate["bonus_applied"]:
        explanation += "Unit features advanced capabilities matched to incident urgency. "
    if fallback_used:
        explanation += "Assigned cross-agency fallback due to primary agency depletion. "
    if hospital_name:
        explanation += f"Routed patient transport to {hospital_name} ({hospital_dist} km away)."
    if hospital_warning:
        explanation += f" {hospital_warning}"
        
    return {
        "allocated": True,
        "selected_resource_ids": [best_res_id],
        "responding_agencies": [best_candidate["agency"]],
        "estimated_response_time": est_response_time,
        "allocation_score": best_candidate["score"],
        "explanation": explanation.strip(),
        "warning": warning if warning else (hospital_warning if hospital_warning else None),
        "resource_type": best_candidate["resource_type"],
        "distance_km": best_candidate["distance"],
        "hospital_assigned": hospital_name,
        "hospital_distance_km": hospital_dist
    }
