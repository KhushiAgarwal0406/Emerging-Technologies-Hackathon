<div align="center">

# 🕵️‍♂️ CrimeNexus AI

### AI-Powered Crime Intelligence & Analytical Platform

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

> **Built for Karnataka State Police Hackathon / Datathon**  
> Transforming fragmented Excel-based crime records into a centralized, AI-powered decision support system.

</div>

---

## 📌 Overview

**CrimeNexus AI** is a full-stack AI-powered Crime Intelligence & Analytical Platform built to modernize the Karnataka State Police's fragmented, manual record-keeping system. The platform consolidates scattered station-wise Excel sheets into a single centralized intelligence hub that enables:

- 📊 **Real-time crime analytics** across 10 Karnataka districts
- 📍 **Geospatial hotspot visualization** using interactive maps
- 🧠 **Machine learning risk prediction** with Explainable AI
- 🕸️ **Criminal network link analysis** to expose repeat offenders
- 🚨 **Automated anomaly detection** for crime spikes
- 📄 **AI-generated intelligence reports** with PDF export

---

## 🎯 Problem Statement

Karnataka State Police currently manages crime records through isolated, manual Excel sheets across police stations. This fragmented approach causes:

| Problem | Impact |
|---|---|
| Data Silos | No cross-district correlation possible |
| Reactive Policing | Intervention happens *after* crimes, not before |
| Hidden Networks | Repeat offenders go undetected across jurisdictions |
| Manual Reporting | Hours wasted compiling basic district briefings |
| No Risk Scoring | Officers have no tools to prioritize high-risk cases |

**CrimeNexus AI solves all of these with a single, open-source Python dashboard.**

---

## ✨ Features

### 1. 📌 Home / Overview
- Platform introduction with system capability cards
- Live system status: database connection, record count, model status, districts monitored

### 2. 📊 Crime Analytics Dashboard
- Dynamic metric cards: Total Crimes, High-Risk Cases, Active Districts, Crime Categories
- Interactive Plotly charts:
  - District-wise crime bar chart
  - Monthly crime trend (area chart)
  - Crime type distribution (donut chart)
  - Severity breakdown by crime type (stacked bar)
  - Time-of-day and hourly distribution
- Global filters: District, Crime Type, Date Range

### 3. 📍 Interactive Hotspot Map
- Pydeck-powered geospatial map with dark vector tile background (no API key needed)
- **Scatter Point Mode**: Color-coded by risk level (🔴 High / 🟡 Medium / 🟢 Low)
- **3D Hexagon Heatmap Mode**: Elevation-based crime density visualization
- Filters: District, Crime Type, Risk Level, Severity
- Hover tooltips with full case details

### 4. 🧠 Risk Prediction ML Engine
- Random Forest classifier with `class_weight="balanced"` trained on 750 balanced records
- **Test Accuracy: 84.67%** with stable F1-scores across all three classes
- Inputs: District, Crime Type, Severity, Previous Crime Count, Population Density, Hour
- Outputs: Risk Level (Low / Medium / High) + Confidence Score
- **Confidence Distribution Chart**: Probability breakdown across all three classes

#### 🔬 Explainable AI (XAI) Panel
After prediction, the platform explains *why* that risk level was predicted:
- Crime Type severity contribution
- Incident severity level
- Suspect's prior crime history
- Population density of location
- Time of day risk window
- District's historical crime activity

Each factor shows a **colour-coded impact pill** (High / Medium / Low Impact).

#### 🚔 Patrol Recommendation Panel
Dynamically generated based on predicted risk:
- 🟢 **Low Risk** → Standard Monitoring Protocol (routine patrols, community engagement)
- 🟡 **Medium Risk** → Heightened Vigilance Protocol (plainclothes surveillance, watch list checks)
- 🔴 **High Risk** → Critical Response Deployment (armed units, task force coordination, CCTV activation)

### 5. 🕸️ Criminal Network Analysis
- NetworkX + Plotly spring-layout graph engine
- Connects **Suspects (🔴)**, **Cases (🟡)**, **Victims (🟢)**, **Locations (🟣)**
- Suspect node sizes **dynamically scale** based on total registered offences
- Three focus modes:
  - **Repeat Suspect Focus**: Top 10 repeat offenders and their connections
  - **Single Suspect Search**: Full sphere of influence for one profile
  - **Case Connectivity View**: All entities linked to a specific case

### 6. 🚨 Anomaly & Spikes Alert System
- Compares last 60-day crime rates against 10-month historical averages per district/crime type
- Auto-classifies: **🚨 CRITICAL SPIKE** (ratio ≥ 2.2x) or **⚠️ WARNING** (ratio ≥ 1.5x)
- Visual grouped bar chart: Historical Average vs. Recent Average
- High-contrast, readable alert cards (light red / amber backgrounds with dark text)

### 7. 📄 Intelligence Report Generator
- Filter by territory, crime focus, and threat categorization
- Plain-text preview of full intelligence brief
- **Download as TXT** — raw text export
- **Download as PDF** — styled A4 document with:
  - Summary metrics table
  - Executive Summary
  - Trend Insight
  - Suspect & Link Intelligence
  - Recommended Actions
  - Karnataka State Police footer branding

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend | Streamlit | Reactive dashboard and multi-page UI |
| Visualizations | Plotly | Interactive charts and network graphs |
| Geospatial | Pydeck | Map scatter and hexagon heatmap layers |
| Machine Learning | Scikit-learn | Random Forest classifier pipeline |
| Graph Analysis | NetworkX | Criminal link-analysis and graph algorithms |
| Data Processing | Pandas, NumPy | Data wrangling and feature engineering |
| PDF Export | ReportLab | Styled A4 intelligence brief generation |
| Styling | Custom CSS | Dark theme, cards, metric components |

---

## 📂 Project Structure

```
crime-nexus-ai/
│
├── app.py                  # Main Streamlit dashboard (all 7 pages)
├── generate_data.py        # Synthetic balanced dataset generator
├── train_model.py          # ML pipeline trainer and serializer
├── generate_ppt.py         # PowerPoint pitch deck generator
├── test_cases.py           # ML model verification test script
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation (this file)
│
├── data/
│   └── crime_data.csv      # 750 balanced synthetic crime records
│
└── models/
    └── risk_model.pkl      # Serialized Random Forest pipeline
```

---

## 🚀 Getting Started

### Prerequisites
- Python **3.9 or higher**
- pip (Python package manager)
- A terminal (PowerShell on Windows, or Terminal on Mac/Linux)

---

### Step 1 — Clone or Navigate to the Project

```bash
cd "C:\Users\Khushi\.gemini\antigravity\scratch\crime-nexus-ai"
```

---

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages including Streamlit, Plotly, Pydeck, Scikit-learn, NetworkX, and ReportLab.

---

### Step 3 — Generate the Synthetic Dataset

```bash
python generate_data.py
```

**Expected output:**
```
Generating balanced dataset using rejection sampling...
Successfully generated balanced dataset with 750 records in data/crime_data.csv!
Class counts:
risk_level
Low       250
Medium    250
High      250
```

---

### Step 4 — Train the ML Model

```bash
python train_model.py
```

**Expected output:**
```
Training Crime Risk Prediction Model (Random Forest)...
Model Accuracy on Test Set: 0.8467

Classification Report:
              precision    recall  f1-score   support
         Low       0.87      0.92      0.89        50
      Medium       0.80      0.72      0.76        50
        High       0.87      0.90      0.88        50

accuracy                              0.85       150

Model successfully trained and saved to models/risk_model.pkl!
```

---

### Step 5 — Launch the Dashboard 🚀

```bash
streamlit run app.py
```

Open your browser and go to: **http://localhost:8501**

---

### ⚡ Quick Restart (After First Setup)

Once the dataset and model are generated, you only need:

```bash
streamlit run app.py
```

---

## 🤖 ML Model Details

| Property | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Training Records | 750 (250 per class) |
| Sampling Strategy | Rejection sampling for perfect class balance |
| Class Weight | `balanced` |
| Test Accuracy | **84.67%** |
| Features | district, crime_type, severity, previous_crime_count, population_density, hour |
| Target | risk_level (Low / Medium / High) |

### Verified Test Profiles

| Profile | Inputs | Predicted | Confidence |
|---|---|---|---|
| 🟢 Low Risk | Tumakuru, Theft, Low, 0 crimes, density 500, 11:00 | **LOW** | 92.0% |
| 🟡 Medium Risk | Ballari, Assault, Medium, 3 crimes, density 1800, 20:00 | **MEDIUM** | 67.6% |
| 🔴 High Risk | Bengaluru, Homicide, Critical, 15 crimes, density 4500, 23:00 | **HIGH** | 99.3% |

---

## 🗺️ Covered Districts

The platform covers **10 major Karnataka districts**:

| District | Approx. Population Density | Coordinates |
|---|---|---|
| Bengaluru | 4,380 / sq km | 12.97°N, 77.59°E |
| Mysuru | 1,200 / sq km | 12.30°N, 76.64°E |
| Mangaluru | 950 / sq km | 12.91°N, 74.86°E |
| Belagavi | 350 / sq km | 15.85°N, 74.50°E |
| Hubballi | 450 / sq km | 15.36°N, 75.12°E |
| Shivamogga | 250 / sq km | 13.93°N, 75.57°E |
| Tumakuru | 300 / sq km | 13.34°N, 77.11°E |
| Ballari | 200 / sq km | 15.14°N, 76.92°E |
| Hassan | 280 / sq km | 13.01°N, 76.10°E |
| Kalaburagi | 180 / sq km | 17.33°N, 76.83°E |

---

## 📊 Dataset Schema

The synthetic `crime_data.csv` contains **750 records** with the following columns:

| Column | Type | Description |
|---|---|---|
| case_id | string | Unique case identifier (e.g., CN-2026-1001) |
| date | date | Date of incident (YYYY-MM-DD) |
| time | string | Time of incident (HH:MM, 24-hour) |
| district | string | Karnataka district name |
| police_station | string | Responsible police station |
| crime_type | string | Type of crime (Theft, Robbery, Assault, etc.) |
| latitude | float | Geographic latitude coordinate |
| longitude | float | Geographic longitude coordinate |
| suspect_id | string | Suspect profile ID with name |
| victim_id | string | Victim profile ID with name |
| location_type | string | Location category (Residential, Commercial, etc.) |
| modus_operandi | string | Method of crime execution |
| severity | string | Severity level (Low / Medium / High / Critical) |
| population_density | int | Population density of the district (people/sq km) |
| previous_crime_count | int | Total prior offences for the suspect |
| risk_level | string | Ground-truth risk label (Low / Medium / High) |

---

## 🔮 Future Roadmap

- [ ] **CCTNS Integration** — Live connection to Crime and Criminal Tracking Network
- [ ] **Local LLM (NLP)** — Parse unstructured FIR documents to auto-extract MO and suspect data
- [ ] **GPS Patrol Routing** — Route field officers to hotspot coordinates in real-time
- [ ] **SHAP Integration** — True ML explainability using SHAP values instead of rule-based XAI
- [ ] **Mobile Dashboard** — Responsive mobile layout for field officers
- [ ] **Public Safety Portal** — Anonymized incident reporting for citizens

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<div align="center">

**Built with ❤️ for Karnataka State Police**  
*CrimeNexus AI v1.0 — Hackathon / Datathon Submission*

</div>
