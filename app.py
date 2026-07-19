import io
import os
import pickle
import random
import subprocess
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import networkx as nx
from allocation_engine import allocate_resources

# PDF helper: use reportlab if available
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors as rl_colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Table, TableStyle
    from reportlab.lib.units import cm
    REPORTLAB_OK = True
except ImportError:
    REPORTLAB_OK = False

# --- AUTOMATIC BOOTSTRAPPING FOR DATA & MODEL ---
if not os.path.exists("data/incidents.csv"):
    st.warning("Data files not found. Bootstrapping emergency datasets...")
    os.makedirs("data", exist_ok=True)
    subprocess.run(["python", "generate_data.py"])

if not os.path.exists("models/urgency_model.pkl"):
    st.warning("Prediction model not found. Training model in background...")
    os.makedirs("models", exist_ok=True)
    subprocess.run(["python", "train_model.py"])

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="CrisisNexus AI",
    page_icon="🚑",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- INJECT CUSTOM CSS ---
def inject_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');
        
        /* Global Font overrides */
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        
        h1, h2, h3, h4, h5, h6 {
            font-family: 'Outfit', sans-serif;
            font-weight: 600;
        }
        
        /* Metric cards */
        .metric-container {
            display: flex;
            justify-content: space-between;
            gap: 15px;
            margin-bottom: 25px;
        }
        .metric-card {
            background: #151a26;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 20px;
            flex: 1;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
            transition: all 0.3s ease;
        }
        .metric-card:hover {
            transform: translateY(-2px);
            border-color: rgba(249, 115, 22, 0.4);
            box-shadow: 0 6px 20px rgba(249, 115, 22, 0.15);
        }
        .metric-val {
            font-size: 2.2rem;
            font-weight: 700;
            color: #f97316;
            margin: 5px 0;
            font-family: 'Outfit', sans-serif;
        }
        .metric-title {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #9ca3af;
            font-weight: 500;
        }
        .metric-desc {
            font-size: 0.75rem;
            color: #6b7280;
        }
        
        /* Sidebar layout */
        .sidebar-header {
            padding: 10px 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 20px;
            text-align: center;
        }
        
        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, #0b0f19 0%, #1e1b4b 100%);
            border: 1px solid rgba(255, 255, 255, 0.05);
            padding: 35px;
            border-radius: 16px;
            margin-bottom: 30px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
            position: relative;
            overflow: hidden;
        }
        .hero-banner::after {
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(238, 77, 42, 0.06) 0%, transparent 60%);
            pointer-events: none;
        }
        .hero-title {
            font-size: 2.5rem;
            font-weight: 800;
            background: linear-gradient(90deg, #f97316, #fca5a5);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        .hero-subtitle {
            font-size: 1.1rem;
            color: #cbd5e1;
            margin-top: 5px;
            margin-bottom: 15px;
            font-weight: 400;
        }
        .hero-desc {
            font-size: 0.95rem;
            color: #94a3b8;
            max-width: 800px;
            line-height: 1.6;
        }
        
        /* Feature Cards */
        .feature-card {
            background: #111827;
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 22px;
            height: 100%;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            transition: border-color 0.3s;
        }
        .feature-card:hover {
            border-color: rgba(249, 115, 22, 0.3);
        }
        .feature-icon {
            font-size: 1.8rem;
            margin-bottom: 10px;
        }
        .feature-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: #f3f4f6;
            margin-bottom: 8px;
        }
        .feature-desc {
            font-size: 0.85rem;
            color: #9ca3af;
            line-height: 1.5;
        }
        
        /* Alert banners */
        .alert-card {
            background: #fee2e2;
            border: 1px solid rgba(220, 38, 38, 0.3);
            border-left: 5px solid #dc2626;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 15px;
        }
        .alert-card-warning {
            background: #fef3c7;
            border: 1px solid rgba(217, 119, 6, 0.3);
            border-left: 5px solid #d97706;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 15px;
        }
        .alert-title {
            font-weight: 600;
            font-size: 0.95rem;
        }
        .alert-desc {
            font-size: 0.85rem;
            margin-top: 5px;
        }
        .alert-card .alert-title {
            color: #991b1b;
        }
        .alert-card .alert-desc {
            color: #374151;
        }
        .alert-card-warning .alert-title {
            color: #92400e;
        }
        .alert-card-warning .alert-desc {
            color: #374151;
        }
        
        /* Pred indicators */
        .pred-box {
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            margin: 15px 0;
            box-shadow: 0 4px 10px rgba(0,0,0,0.15);
        }
        .pred-Critical {
            background: rgba(220, 38, 38, 0.15);
            border: 1px solid #dc2626;
            color: #dc2626;
        }
        .pred-High {
            background: rgba(217, 119, 6, 0.15);
            border: 1px solid #d97706;
            color: #d97706;
        }
        .pred-Medium {
            background: rgba(234, 179, 8, 0.15);
            border: 1px solid #eab308;
            color: #eab308;
        }
        .pred-Low {
            background: rgba(22, 163, 74, 0.15);
            border: 1px solid #16a34a;
            color: #16a34a;
        }
        </style>
    """, unsafe_allow_html=True)

# Districts and default coordinates
districts_coords = {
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

# --- LOAD DATA & MODELS ---
@st.cache_data
def load_emergency_data():
    try:
        df = pd.read_csv("data/incidents.csv")
        df["datetime"] = pd.to_datetime(df["datetime"])
        df["year_month"] = df["datetime"].dt.to_period("M").astype(str)
        def get_time_of_day(hr):
            if 5 <= hr < 12: return "Morning"
            elif 12 <= hr < 17: return "Afternoon"
            elif 17 <= hr < 22: return "Evening"
            else: return "Night"
        df["time_of_day"] = df["hour"].apply(get_time_of_day)
        return df
    except Exception as e:
        st.error(f"Error loading emergency data: {e}")
        return pd.DataFrame()

@st.cache_resource
def load_urgency_model():
    try:
        with open("models/urgency_model.pkl", "rb") as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"Error loading urgency prediction model: {e}")
        return None

df_emergency = load_emergency_data()
urgency_model = load_urgency_model()

# --- INITIALIZE SESSION STATE SIMULATION STORE ---
if "dispatched_logs" not in st.session_state:
    st.session_state["dispatched_logs"] = []

# --- APP LAYOUT ---
inject_custom_css()

st.sidebar.markdown(
    '<div class="sidebar-header">'
    '<h2 style="margin:0;color:#f97316;font-family:\'Outfit\'">CrisisNexus AI</h2>'
    '<span style="color:#6b7280;font-size:0.8rem">Joint Command Center</span>'
    '</div>', 
    unsafe_allow_html=True
)

pages = {
    "📌 Home / Overview": "home",
    "📊 Incident & Fleet Dashboard": "dashboard",
    "📍 Interactive Hotspot Map": "map",
    "🧠 ML Response Urgency": "prediction",
    "🕸️ Multi-Agency Dispatch Network": "network",
    "🚨 Emergency Surge Alerts": "anomaly",
    "📄 Crisis Deployment Reports": "reports"
}

selected_page_title = st.sidebar.radio("Navigation", list(pages.keys()))
current_page = pages[selected_page_title]

st.sidebar.markdown("---")
st.sidebar.markdown(
    '<div style="text-align:center;font-size:0.75rem;color:#4b5563">'
    'Karnataka Emergency Services Command<br>'
    'CrisisNexus AI Platform v1.1.0<br>'
    'Multi-Agency Response Coordinator'
    '</div>',
    unsafe_allow_html=True
)

# ----------------- PAGE 1: HOME -----------------
if current_page == "home":
    st.markdown(
        '<div class="hero-banner">'
        '<h1 class="hero-title">CrisisNexus AI</h1>'
        '<div class="hero-subtitle">AI-Native Resource Allocation & Tactical Coordination Platform</div>'
        '<div class="hero-desc">An advanced multi-agency operations orchestrator engineered to coordinate Ambulances, Police, Fire Brigades, and Disaster-Response teams in real-time. CrisisNexus AI forecasts incident urgency level, optimizes fleet deployments, identifies spatial-temporal demand surges, and connects field nodes into a single resilient command network.</div>'
        '</div>',
        unsafe_allow_html=True
    )
    
    st.markdown("### 🛠️ Core Capabilities")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">📊</div>'
            '<div class="feature-title">Multi-Agency Analytics</div>'
            '<div class="feature-desc">Interactive dashboard tracking response times, workload balancing, hospital capacity margins, and incident distribution trends.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">📍</div>'
            '<div class="feature-title">Geospatial Hotspots</div>'
            '<div class="feature-desc">High-fidelity Pydeck spatial mapping overlays of active emergencies color-coded by agency and urgency profile.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">🧠</div>'
            '<div class="feature-title">ML Urgency Forecaster</div>'
            '<div class="feature-desc">Random Forest model trained to classify incident response urgency (Low, Medium, High, Critical) using active local metrics.</div>'
            '</div>',
            unsafe_allow_html=True
        )
        
    st.markdown("<div style='margin-top:20px'></div>", unsafe_allow_html=True)
    
    col4, col5, col6 = st.columns(3)
    with col4:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">🕸️</div>'
            '<div class="feature-title">Dispatch Link Network</div>'
            '<div class="feature-desc">Graph-theoretic link analysis connecting responding depots, dispatched resource units, and target incident nodes.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    with col5:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">🚨</div>'
            '<div class="feature-title">Emergency Surge Alerts</div>'
            '<div class="feature-desc">Statistical detection of anomalous localized surges in incident rates, triggering preemptive staging recommendations.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    with col6:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">📄</div>'
            '<div class="feature-title">Crisis Brief Generator</div>'
            '<div class="feature-desc">Automated compilation of crisis action briefs, resource allocation spreadsheets, and ReportLab PDF documents.</div>'
            '</div>',
            unsafe_allow_html=True
        )
        
    st.markdown("---")
    
    st.markdown("### 🔍 Joint Command Status")
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.metric("Database Status", "Active 🟢", help="Connection status to incidents and fleet catalogs")
    with sc2:
        st.metric("Historical Incidents Logged", len(df_emergency), help="Records in data/incidents.csv")
    with sc3:
        st.metric("Triage Model", "RF_Urgency v2.0" if urgency_model is not None else "Inactive 🔴", help="State of scikit-learn pipeline")
    with sc4:
        st.metric("Active Sim Allocations", len(st.session_state["dispatched_logs"]), help="Dispatches registered in current session state")

# ----------------- PAGE 2: DASHBOARD -----------------
elif current_page == "dashboard":
    st.title("📊 Incident & Fleet Dashboard")
    st.markdown("Monitor multi-agency crisis parameters and dispatch trends. Use the filters to slice data fields.")
    
    st.sidebar.markdown("### Filter Dashboard")
    all_districts = sorted(df_emergency["district"].unique())
    selected_districts = st.sidebar.multiselect("Select Districts", all_districts, default=all_districts)
    
    all_types = sorted(df_emergency["incident_type"].unique())
    selected_types = st.sidebar.multiselect("Select Incident Types", all_types, default=all_types)
    
    min_date = df_emergency["datetime"].min().to_pydatetime()
    max_date = df_emergency["datetime"].max().to_pydatetime()
    selected_date_range = st.sidebar.slider("Select Date Range", min_value=min_date, max_value=max_date, value=(min_date, max_date))
    
    # Filter dataset
    filtered_df = df_emergency[
        (df_emergency["district"].isin(selected_districts)) &
        (df_emergency["incident_type"].isin(selected_types)) &
        (df_emergency["datetime"] >= pd.Timestamp(selected_date_range[0])) &
        (df_emergency["datetime"] <= pd.Timestamp(selected_date_range[1]))
    ]
    
    if filtered_df.empty:
        st.warning("No incidents match the selected criteria. Please expand the sliders or filters.")
    else:
        # Load resources for summary metrics
        if os.path.exists("data/resources.csv"):
            df_res = pd.read_csv("data/resources.csv")
            available_cnt = len(df_res[df_res["availability_status"] == "Available"])
            total_fleet = len(df_res)
        else:
            available_cnt, total_fleet = 0, 0
            
        total_incidents = len(filtered_df)
        critical_urgency_cnt = len(filtered_df[filtered_df["urgency_level"] == "Critical"])
        high_urgency_cnt = len(filtered_df[filtered_df["urgency_level"] == "High"])
        urgent_total = critical_urgency_cnt + high_urgency_cnt
        
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-card">
                    <div class="metric-title">Total Incidents</div>
                    <div class="metric-val">{total_incidents}</div>
                    <div class="metric-desc">Registered events in selected window</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Critical & High Urgency</div>
                    <div class="metric-val" style="color: #dc2626;">{urgent_total}</div>
                    <div class="metric-desc">{((urgent_total/total_incidents)*100) if total_incidents>0 else 0:.1f}% of total load</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Available Fleet</div>
                    <div class="metric-val" style="color: #16a34a;">{available_cnt}</div>
                    <div class="metric-desc">{available_cnt} / {total_fleet} active vehicles online</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Active Jurisdictions</div>
                    <div class="metric-val" style="color: #d97706;">{len(filtered_df["district"].unique())}</div>
                    <div class="metric-desc">Districts currently reporting emergencies</div>
                </div>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
        c1, c2 = st.columns(2)
        with c1:
            # 1. District-wise incident distribution
            district_counts = filtered_df["district"].value_counts().reset_index()
            district_counts.columns = ["District", "Count"]
            fig_district = px.bar(
                district_counts, 
                x="Count", 
                y="District", 
                orientation="h",
                title="Emergency Incidents by District",
                labels={"Count": "Number of Emergencies", "District": "District"},
                color="Count",
                color_continuous_scale="Oranges",
                template="plotly_dark"
            )
            fig_district.update_layout(yaxis={"categoryorder": "total ascending"}, height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_district, use_container_width=True)
            
            # 2. Monthly Trend Chart
            trend_df = filtered_df.groupby("year_month").size().reset_index(name="Count").sort_values("year_month")
            fig_trend = px.area(
                trend_df,
                x="year_month",
                y="Count",
                title="Monthly Emergency Trends",
                labels={"year_month": "Month", "Count": "Number of Incidents"},
                template="plotly_dark",
                color_discrete_sequence=["#f97316"]
            )
            fig_trend.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_trend, use_container_width=True)
            
        with c2:
            # 3. Incident Type Distribution
            type_counts = filtered_df["incident_type"].value_counts().reset_index()
            type_counts.columns = ["Incident Type", "Count"]
            fig_type = px.pie(
                type_counts,
                values="Count",
                names="Incident Type",
                hole=0.4,
                title="Crisis Distribution by Type",
                template="plotly_dark",
                color_discrete_sequence=px.colors.sequential.Oranges_r
            )
            fig_type.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_type, use_container_width=True)
            
            # 4. Severity by incident type
            fig_sev = px.histogram(
                filtered_df,
                x="incident_type",
                color="reported_severity",
                title="Reported Severity by Incident Type",
                labels={"incident_type": "Incident Type", "reported_severity": "Severity Level"},
                barmode="stack",
                template="plotly_dark",
                color_discrete_map={"Low": "#16a34a", "Medium": "#eab308", "High": "#d97706", "Critical": "#dc2626"}
            )
            fig_sev.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_sev, use_container_width=True)

        st.markdown("### 🕒 Temporal Pattern Analytics")
        tc1, tc2 = st.columns([1, 2])
        with tc1:
            tod_counts = filtered_df["time_of_day"].value_counts().reset_index()
            tod_counts.columns = ["Time of Day", "Count"]
            fig_tod = px.pie(
                tod_counts,
                values="Count",
                names="Time of Day",
                title="Incidents by Time of Day",
                template="plotly_dark",
                color_discrete_map={"Morning": "#60a5fa", "Afternoon": "#f59e0b", "Evening": "#a5b4fc", "Night": "#1e1b4b"}
            )
            fig_tod.update_layout(height=300)
            st.plotly_chart(fig_tod, use_container_width=True)
        with tc2:
            hourly_counts = filtered_df.groupby("hour").size().reset_index(name="Count")
            fig_hour = px.line(
                hourly_counts,
                x="hour",
                y="Count",
                title="Hourly Incident Frequency (24-Hour Cycle)",
                labels={"hour": "Hour of Day", "Count": "Number of Incidents"},
                template="plotly_dark",
                markers=True
            )
            fig_hour.update_layout(height=300)
            st.plotly_chart(fig_hour, use_container_width=True)

# ----------------- PAGE 3: HOTSPOT MAP -----------------
elif current_page == "map":
    st.title("📍 Interactive Hotspot Map")
    st.markdown("Visualize localized incident coordinates and resource deployments. Filter map overlays below.")
    
    st.sidebar.markdown("### Map Filters")
    map_district = st.sidebar.selectbox("Select District", ["All"] + sorted(list(df_emergency["district"].unique())))
    map_type = st.sidebar.multiselect("Incident Types", sorted(list(df_emergency["incident_type"].unique())), default=sorted(list(df_emergency["incident_type"].unique())))
    map_urgency = st.sidebar.multiselect("Urgency Levels", ["Low", "Medium", "High", "Critical"], default=["Low", "Medium", "High", "Critical"])
    map_severity = st.sidebar.multiselect("Reported Severity", ["Low", "Medium", "High", "Critical"], default=["Low", "Medium", "High", "Critical"])
    map_layer_style = st.sidebar.radio("Visualization Overlay", ["Agency Color Scatter", "Density Heatmap"])
    
    # Filter coordinates
    map_df = df_emergency.copy()
    if map_district != "All":
        map_df = map_df[map_df["district"] == map_district]
        
    map_df = map_df[
        (map_df["incident_type"].isin(map_type)) &
        (map_df["urgency_level"].isin(map_urgency)) &
        (map_df["reported_severity"].isin(map_severity))
    ]
    
    if map_df.empty:
        st.warning("No incident data matches current map selections.")
    else:
        avg_lat = map_df["latitude"].mean()
        avg_lon = map_df["longitude"].mean()
        zoom_val = 11 if map_district != "All" else 7
        
        # Color coding markers by primary agency
        # Ambulance: Green, Fire Brigade: Red, Police: Blue, Disaster: Orange
        def get_agency_color(row):
            agency = row["primary_agency"]
            if agency == "Fire Brigade": return [220, 38, 38, 200]
            elif agency == "Ambulance": return [22, 163, 74, 200]
            elif agency == "Police": return [37, 99, 235, 200]
            else: return [249, 115, 22, 200] # Disaster Response
            
        map_df["color"] = map_df.apply(get_agency_color, axis=1)
        
        layers = []
        if map_layer_style == "Agency Color Scatter":
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=map_df,
                    get_position="[longitude, latitude]",
                    get_color="color",
                    get_radius=200 if map_district != "All" else 1200,
                    pickable=True,
                    auto_highlight=True
                )
            )
        else:
            layers.append(
                pdk.Layer(
                    "HexagonLayer",
                    data=map_df,
                    get_position="[longitude, latitude]",
                    radius=600 if map_district != "All" else 4000,
                    elevation_scale=50,
                    elevation_range=[0, 1500],
                    extruded=True,
                    coverage=1,
                    pickable=True
                )
            )
            
        tooltip = {
            "html": "<b>Incident ID:</b> {incident_id}<br/>"
                    "<b>Type:</b> {incident_type}<br/>"
                    "<b>Agency Required:</b> {primary_agency}<br/>"
                    "<b>Severity:</b> {reported_severity}<br/>"
                    "<b>Urgency Level:</b> {urgency_level}<br/>"
                    "<b>Status:</b> {status}",
            "style": {"backgroundColor": "#0f172a", "color": "white"}
        }
        
        r_deck = pdk.Deck(
            map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
            initial_view_state=pdk.ViewState(
                latitude=avg_lat,
                longitude=avg_lon,
                zoom=zoom_val,
                pitch=50 if map_layer_style == "Density Heatmap" else 0
            ),
            layers=layers,
            tooltip=tooltip
        )
        
        st.pydeck_chart(r_deck)
        
        if map_layer_style == "Agency Color Scatter":
            st.markdown(
                """
                <div style="display:flex; gap:20px; font-size:0.85rem; margin-top:10px; background:#1f2937; padding:10px 15px; border-radius:5px; width:fit-content; border:1px solid #374151">
                    <div style="display:flex; align-items:center; gap:5px">
                        <span style="display:inline-block; width:12px; height:12px; background-color:#dc2626; border-radius:50%"></span>
                        <span style="color:#f1f5f9;">Fire Brigade</span>
                    </div>
                    <div style="display:flex; align-items:center; gap:5px">
                        <span style="display:inline-block; width:12px; height:12px; background-color:#12a04a; border-radius:50%"></span>
                        <span style="color:#f1f5f9;">Ambulance</span>
                    </div>
                    <div style="display:flex; align-items:center; gap:5px">
                        <span style="display:inline-block; width:12px; height:12px; background-color:#2563eb; border-radius:50%"></span>
                        <span style="color:#f1f5f9;">Police</span>
                    </div>
                    <div style="display:flex; align-items:center; gap:5px">
                        <span style="display:inline-block; width:12px; height:12px; background-color:#f97316; border-radius:50%"></span>
                        <span style="color:#f1f5f9;">Disaster-Response</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        st.markdown("### 📋 Filtered Operational Logs")
        st.dataframe(
            map_df[["incident_id", "datetime", "district", "incident_type", "reported_severity", "urgency_level", "status", "primary_agency"]],
            use_container_width=True
        )

# ----------------- PAGE 4: ML RESPONSE URGENCY -----------------
elif current_page == "prediction":
    st.title("🧠 ML Response Urgency & Dispatch")
    st.markdown("Predict crisis urgency level using the trained RandomForest model and simulate resource dispatches.")
    
    if urgency_model is None:
        st.error("Urgency forecaster model is not trained. Check pipeline setup.")
    else:
        col_in, col_res = st.columns([1, 1])
        
        districts_list = sorted(list(df_emergency["district"].unique()))
        incident_types_list = sorted(list(df_emergency["incident_type"].unique()))
        
        with col_in:
            st.markdown("### 🖊️ Input Emergency Incident Details")
            p_district = st.selectbox("Select District", districts_list)
            p_type = st.selectbox("Incident Type", incident_types_list)
            p_severity = st.selectbox("Reported Severity (Caller-Provided)", ["Low", "Medium", "High", "Critical"])
            
            p_active = st.slider("Active Emergencies in Vicinity", 0, 10, 1)
            
            base_density = int(districts_coords[p_district]["density"])
            p_density = st.slider("Population Density (people/sq km)", 100, 5000, base_density)
            p_hour = st.slider("Reporting Hour (24-Hour format)", 0, 23, 14)
            
            predict_btn = st.button("Evaluate Threat Urgency", type="primary")
            
        with col_res:
            st.markdown("### 🔍 Model Threat Triage")
            
            if predict_btn:
                # Prepare single-row DF
                input_df = pd.DataFrame([{
                    "district": p_district,
                    "incident_type": p_type,
                    "reported_severity": p_severity,
                    "active_incidents_in_area": p_active,
                    "population_density": p_density,
                    "hour": p_hour
                }])
                
                # Make prediction
                # 0 -> Low, 1 -> Medium, 2 -> High, 3 -> Critical
                pred_idx = urgency_model.predict(input_df)[0]
                pred_probs = urgency_model.predict_proba(input_df)[0]
                
                urgency_labels = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}
                predicted_urgency = urgency_labels[pred_idx]
                confidence_score = pred_probs[pred_idx] * 100
                
                st.markdown(
                    f"""
                    <div class="pred-box pred-{predicted_urgency}">
                        <h2 style="margin:0; font-family:'Outfit'">{predicted_urgency.upper()} URGENCY DETECTED</h2>
                        <div style="font-size:1.1rem; margin-top:5px">Model Classifier Confidence: <b>{confidence_score:.2f}%</b></div>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
                
                prob_df = pd.DataFrame({
                    "Urgency Level": ["Low", "Medium", "High", "Critical"],
                    "Probability": [pred_probs[0], pred_probs[1], pred_probs[2], pred_probs[3]]
                })
                
                fig_probs = px.bar(
                    prob_df,
                    x="Probability",
                    y="Urgency Level",
                    orientation="h",
                    title="Classifier Confidence Distribution",
                    template="plotly_dark",
                    color="Urgency Level",
                    color_discrete_map={"Low": "#16a34a", "Medium": "#eab308", "High": "#d97706", "Critical": "#dc2626"}
                )
                fig_probs.update_layout(xaxis_range=[0, 1], height=240, showlegend=False)
                st.plotly_chart(fig_probs, use_container_width=True)
            else:
                st.info("Input incident details and click 'Evaluate Threat Urgency' to execute prediction.")

        # Display XAI and Allocation recommendation below
        if predict_btn:
            st.markdown("---")
            xai_col, alloc_col = st.columns(2)
            
            with xai_col:
                st.markdown("### 🔬 Explainable AI Triage Factors")
                
                def _impact_badge(level):
                    colour = {"High": "#dc2626", "Medium": "#d97706", "Low": "#16a34a"}[level]
                    return f'<span style="background:{colour};color:#fff;font-size:0.75rem;padding:2px 10px;border-radius:999px;font-weight:600">{level} Impact</span>'
                
                # Dynamic factors calculation
                # 1. Incident Type
                crit_types = ["Natural Disaster", "Hazmat Leak"]
                med_types = ["Fire Outbreak", "Civil Unrest"]
                if p_type in crit_types:
                    ct_impact, ct_note = "High", f"{p_type} poses systemic hazard vectors to population clusters."
                elif p_type in med_types:
                    ct_impact, ct_note = "Medium", f"{p_type} represents isolated threat vectors requiring fast response."
                else:
                    ct_impact, ct_note = "Low", f"{p_type} represents low-risk medical or safety profiles."
                    
                # 2. Severity
                sev_impact = "High" if p_severity in ["Critical", "High"] else ("Medium" if p_severity == "Medium" else "Low")
                sev_note = f"Caller-provided reported severity is {p_severity.upper()}."
                
                # 3. Active Incidents load
                load_impact = "High" if p_active >= 5 else ("Medium" if p_active >= 2 else "Low")
                load_note = f"Command load indicator: {p_active} active incidents in sector limits."
                
                # 4. Density
                dens_impact = "High" if p_density >= 3000 else ("Medium" if p_density >= 1000 else "Low")
                dens_note = f"Urban zone density of {p_density}/sq km affects evacuation speed."
                
                # 5. Hour
                if p_hour >= 22 or p_hour <= 4:
                    hr_impact, hr_note = "High", "Reporting hour falls inside nighttime shift (reduced site visibility)."
                elif (8 <= p_hour <= 10) or (17 <= p_hour <= 21):
                    hr_impact, hr_note = "Medium", "Hour falls in transit rush-hour (increased delay bottlenecks)."
                else:
                    hr_impact, hr_note = "Low", "Daytime incident reporting hours."
                    
                factors = [
                    ("🚨 Incident Type", ct_impact, ct_note),
                    ("⚠️ Reported Severity", sev_impact, sev_note),
                    ("⚙️ Operational Load", load_impact, load_note),
                    ("🏙️ Population Density", dens_impact, dens_note),
                    ("🕐 Reporting Hour", hr_impact, hr_note)
                ]
                
                for label, impact, note in factors:
                    st.markdown(
                        f"""
                        <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;padding:12px 15px;margin-bottom:10px;">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                                <span style="font-weight:600;color:#f1f5f9;font-size:0.9rem;">{label}</span>
                                {_impact_badge(impact)}
                            </div>
                            <div style="color:#94a3b8;font-size:0.82rem;line-height:1.4;">{note}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            
            with alloc_col:
                st.markdown("### 🚑 Resource Allocation Recommendation")
                
                # Run the allocation engine
                lat = districts_coords[p_district]["lat"]
                lon = districts_coords[p_district]["lon"]
                
                # Assign a unique incident ID for simulation
                sim_inc_id = f"INC-SIM-{random.randint(1000, 9999)}"
                
                alloc_res = allocate_resources(
                    incident_id=sim_inc_id,
                    incident_type=p_type,
                    lat=lat,
                    lon=lon,
                    urgency_level=predicted_urgency,
                    reported_severity=p_severity
                )
                
                if alloc_res.get("allocated"):
                    st.session_state["dispatched_logs"].append({
                        "incident_id": sim_inc_id,
                        "incident_type": p_type,
                        "urgency": predicted_urgency,
                        "resource_id": alloc_res["selected_resource_ids"][0],
                        "resource_type": alloc_res["resource_type"],
                        "agency": alloc_res["responding_agencies"][0],
                        "response_time": alloc_res["estimated_response_time"],
                        "distance": alloc_res["distance_km"],
                        "hospital": alloc_res.get("hospital_assigned"),
                        "explanation": alloc_res["explanation"]
                    })
                    
                    st.markdown(
                        f"""
                        <div style="background:#0f172a;border:2px solid #16a34a;border-radius:10px;padding:18px 20px;margin-bottom:12px;">
                            <div style="font-size:1.1rem;font-weight:700;color:#16a34a;margin-bottom:8px;">
                                ✅ Allocation Recommendation: DISPATCHED
                            </div>
                            <div style="color:#cbd5e1;font-size:0.85rem;line-height:1.5;">
                                Assigned <b>{alloc_res['selected_resource_ids'][0]} ({alloc_res['resource_type']})</b>. <br>
                                Estimated travel distance: <b>{alloc_res['distance_km']} km</b>. <br>
                                Response travel time estimate: <b>{alloc_res['estimated_response_time']} minutes</b>.<br>
                                <i>Allocation Score: {alloc_res['allocation_score']}</i>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    st.success(f"📟 {alloc_res['explanation']}")
                    if alloc_res.get("warning"):
                        st.warning(f"⚠️ Warning: {alloc_res['warning']}")
                else:
                    st.markdown(
                        f"""
                        <div style="background:#0f172a;border:2px solid #dc2626;border-radius:10px;padding:18px 20px;margin-bottom:12px;">
                            <div style="font-size:1.1rem;font-weight:700;color:#dc2626;margin-bottom:8px;">
                                ❌ Dispatch Failed: Resource Shortage
                            </div>
                            <div style="color:#cbd5e1;font-size:0.85rem;line-height:1.5;">
                                {alloc_res.get('warning') or alloc_res.get('error')}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

# ----------------- PAGE 5: NETWORK ANALYSIS -----------------
elif current_page == "network":
    st.title("🕸️ Multi-Agency Dispatch Network")
    st.markdown("Analyze topological relationships between Responding Agency Depots, active Dispatched Fleet Units, and Emergency Incidents.")
    
    net_mode = st.radio("Focus Map Style", ["Active Dispatches", "Depot Node Structure", "Simulated Incidents Network"])
    
    # Load resources
    if os.path.exists("data/resources.csv"):
        df_res = pd.read_csv("data/resources.csv")
    else:
        df_res = pd.DataFrame()
        
    if df_res.empty:
        st.warning("No resource fleet database exists. Generate data first.")
    else:
        # Build NetworkX Graph
        G = nx.Graph()
        
        # We will filter resources by status to prevent node clutter
        if net_mode == "Active Dispatches":
            # Focus on Dispatched resources
            res_subset = df_res[df_res["availability_status"] == "Dispatched"]
            st.write(f"Displaying {len(res_subset)} active resource dispatches linking depots to target incident nodes.")
        elif net_mode == "Depot Node Structure":
            # Sample of available resources
            res_subset = df_res.head(40)
            st.write("Displaying depot structural organization showing fleet attachment hierarchies.")
        else:
            # Show simulated dispatches from session state
            sim_logs = st.session_state["dispatched_logs"]
            st.write(f"Displaying {len(sim_logs)} simulated dispatches registered in current session state.")
            
        if net_mode == "Simulated Incidents Network":
            for log in st.session_state["dispatched_logs"]:
                inc_node = f"Incident: {log['incident_type']} ({log['incident_id']})"
                res_node = f"Resource: {log['resource_id']}"
                dep_node = f"Depot: {log['agency']} HQ"
                
                G.add_node(inc_node, type="Incident", label=log["incident_type"])
                G.add_node(res_node, type="Resource", label=log["resource_type"])
                G.add_node(dep_node, type="Depot", label=log["agency"])
                
                G.add_edge(dep_node, res_node, relation="allocates")
                G.add_edge(res_node, inc_node, relation="responded")
        else:
            for idx, row in res_subset.iterrows():
                depot = row["depot"]
                res = f"Unit: {row['resource_id']}"
                agency = row["agency"]
                
                G.add_node(depot, type="Depot", label=agency)
                G.add_node(res, type="Resource", label=row["resource_type"])
                G.add_edge(depot, res, relation="hosts")
                
                if row["availability_status"] == "Dispatched" and not pd.isna(row["current_incident_id"]):
                    inc = f"Incident: {row['current_incident_id']}"
                    G.add_node(inc, type="Incident", label="Active Dispatch")
                    G.add_edge(res, inc, relation="dispatched_to")
                    
        if len(G.nodes) == 0:
            st.info("No active dispatch connections to visualize in this focus mode.")
        else:
            pos = nx.spring_layout(G, k=0.4, seed=42)
            
            # Edges
            edge_x = []
            edge_y = []
            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
                
            edge_trace = go.Scatter(
                x=edge_x, y=edge_y,
                line=dict(width=1, color='#4b5563'),
                hoverinfo='none',
                mode='lines'
            )
            
            node_types = ["Depot", "Resource", "Incident"]
            colors = {
                "Depot": "#2563eb",      # Blue
                "Resource": "#16a34a",   # Green
                "Incident": "#dc2626"    # Red
            }
            sizes = {
                "Depot": 15,
                "Resource": 10,
                "Incident": 14
            }
            
            node_traces = []
            for nt in node_types:
                nodes_x = []
                nodes_y = []
                node_text = []
                
                for node in G.nodes():
                    if G.nodes[node]["type"] == nt:
                        x, y = pos[node]
                        nodes_x.append(x)
                        nodes_y.append(y)
                        node_text.append(f"Node: {node}<br>Classification: {G.nodes[node]['type']}<br>Details: {G.nodes[node]['label']}")
                        
                trace = go.Scatter(
                    x=nodes_x, y=nodes_y,
                    mode='markers',
                    hoverinfo='text',
                    hovertext=node_text,
                    name=nt,
                    marker=dict(
                        color=colors[nt],
                        size=sizes[nt],
                        line=dict(width=2, color='white')
                    )
                )
                node_traces.append(trace)
                
            fig_net = go.Figure(
                data=[edge_trace] + node_traces,
                layout=go.Layout(
                    showlegend=True,
                    hovermode='closest',
                    margin=dict(b=20, l=5, r=5, t=40),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    template="plotly_dark",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
            )
            fig_net.update_layout(title="Crisis Dispatch Link Relationship Network")
            st.plotly_chart(fig_net, use_container_width=True)
            
            st.markdown("### 📋 Responding Fleet Registry Overview")
            st.dataframe(df_res[["resource_id", "resource_type", "agency", "depot", "availability_status", "capabilities", "current_incident_id"]], use_container_width=True)

# ----------------- PAGE 6: ANOMALY ALERT -----------------
elif current_page == "anomaly":
    st.title("🚨 Emergency Surge Alerts")
    st.markdown("Monitors sudden spikes in regional emergencies. Reallocates resources dynamically to minimize delay bottlenecks.")
    
    # Historical cutoff (last 60 days)
    latest_date = df_emergency["datetime"].max()
    hist_cutoff = latest_date - timedelta(days=60)
    
    hist_df = df_emergency[df_emergency["datetime"] < hist_cutoff]
    curr_df = df_emergency[df_emergency["datetime"] >= hist_cutoff]
    
    num_hist_months = 10.0
    num_curr_months = 2.0
    
    hist_counts = hist_df.groupby(["district", "incident_type"]).size().reset_index(name="hist_count")
    curr_counts = curr_df.groupby(["district", "incident_type"]).size().reset_index(name="curr_count")
    
    anomaly_df = pd.merge(hist_counts, curr_counts, on=["district", "incident_type"], how="outer").fillna(0)
    anomaly_df["hist_avg_monthly"] = anomaly_df["hist_count"] / num_hist_months
    anomaly_df["curr_avg_monthly"] = anomaly_df["curr_count"] / num_curr_months
    
    anomaly_df["anomaly_ratio"] = anomaly_df.apply(
        lambda r: r["curr_avg_monthly"] / r["hist_avg_monthly"] if r["hist_avg_monthly"] > 0 
        else (r["curr_avg_monthly"] * 2.0 if r["curr_avg_monthly"] > 0 else 0),
        axis=1
    )
    
    # Filter surge incidents
    anomalies = anomaly_df[
        (anomaly_df["anomaly_ratio"] >= 1.5) & 
        (anomaly_df["curr_count"] >= 3)
    ].sort_values("anomaly_ratio", ascending=False)
    
    col_al, col_cht = st.columns([1, 1])
    with col_al:
        st.markdown("### 🔔 Active Incident Surge Warnings")
        if anomalies.empty:
            st.success("🟢 Emergency indicators stable. All localized incident rates are within normal variance margins.")
        else:
            for idx, row in anomalies.iterrows():
                dist = row["district"]
                inc_t = row["incident_type"]
                ratio = row["anomaly_ratio"]
                curr_c = row["curr_count"]
                hist_avg = row["hist_avg_monthly"]
                
                if ratio >= 2.2:
                    st.markdown(
                        f"""
                        <div class="alert-card">
                            <div class="alert-title">🚨 CRITICAL SURGE: {inc_t.upper()} in {dist}</div>
                            <div class="alert-desc">
                                Incidents scaled to <b>{curr_c} cases</b> recently (avg <b>{(curr_c/2.0):.1f}/mo</b>) 
                                vs historical monthly baseline of <b>{hist_avg:.1f}/mo</b>. 
                                <br><b>Surge Multiplier: {ratio:.1f}x</b>. Recommend pre-staging extra responding units.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="alert-card-warning">
                            <div class="alert-title">⚠️ WARNING: {inc_t.upper()} in {dist}</div>
                            <div class="alert-desc">
                                Upward trend of <b>{curr_c} cases</b> recently (avg <b>{(curr_c/2.0):.1f}/mo</b>) 
                                vs baseline of <b>{hist_avg:.1f}/mo</b>. 
                                <br><b>Surge Multiplier: {ratio:.1f}x</b>. Alerting regional coordinators.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
    with col_cht:
        st.markdown("### 📈 Historical vs Recent Rate Spikes")
        if not anomalies.empty:
            top_anom = anomalies.head(8)
            melted_anom = pd.melt(
                top_anom,
                id_vars=["district", "incident_type"],
                value_vars=["hist_avg_monthly", "curr_avg_monthly"],
                var_name="Period",
                value_name="Monthly Average"
            )
            melted_anom["Period"] = melted_anom["Period"].map({
                "hist_avg_monthly": "Historical Baseline",
                "curr_avg_monthly": "Recent Surge Rate"
            })
            melted_anom["Sect-Type"] = melted_anom["district"] + " - " + melted_anom["incident_type"]
            
            fig_anom = px.bar(
                melted_anom,
                x="Sect-Type",
                y="Monthly Average",
                color="Period",
                barmode="group",
                title="Crisis Outbreak Analysis in Spike Sectors",
                template="plotly_dark",
                color_discrete_map={"Historical Baseline": "#4b5563", "Recent Surge Rate": "#dc2626"}
            )
            fig_anom.update_layout(xaxis_tickangle=-45, height=450)
            st.plotly_chart(fig_anom, use_container_width=True)
        else:
            st.info("No active anomalies detected.")

# ----------------- PAGE 7: REPORTS -----------------
elif current_page == "reports":
    st.title("📄 Crisis Deployment Reports")
    st.markdown("Compile executive crisis brief reports summarizing resources, dispatch parameters, and hospital margins.")
    
    st.markdown("### ⚙️ Select Deployment Briefing Scope")
    r_cols = st.columns(3)
    with r_cols[0]:
        rep_dist = st.selectbox("Select Territory (District)", sorted(df_emergency["district"].unique()))
    with r_cols[1]:
        rep_incidents = st.multiselect("Incident Types to Audit", sorted(df_emergency["incident_type"].unique()), default=["Fire Outbreak", "Medical Emergency", "Road Accident"])
    with r_cols[2]:
        rep_urgency = st.multiselect("Response Urgency", ["Low", "Medium", "High", "Critical"], default=["High", "Critical"])
        
    generate_btn = st.button("Generate Tactical Incident Brief", type="primary")
    
    if generate_btn:
        rep_df = df_emergency[
            (df_emergency["district"] == rep_dist) &
            (df_emergency["incident_type"].isin(rep_incidents)) &
            (df_emergency["urgency_level"].isin(rep_urgency))
        ]
        
        if rep_df.empty:
            st.warning("No incidents match these criteria in the database. Expand filters.")
        else:
            total_cases = len(rep_df)
            high_urgency_cases = len(rep_df[rep_df["urgency_level"].isin(["High", "Critical"])])
            
            top_incident = rep_df["incident_type"].value_counts().index[0]
            top_incident_count = rep_df["incident_type"].value_counts().values[0]
            top_incident_pct = (top_incident_count / total_cases) * 100
            
            # Responding agencies stats
            primary_agency_counts = rep_df["primary_agency"].value_counts()
            top_agency = primary_agency_counts.index[0]
            
            night_incidents = len(rep_df[(rep_df["hour"] >= 22) | (rep_df["hour"] <= 4)])
            night_pct = (night_incidents / total_cases) * 100
            
            avg_density = int(rep_df["population_density"].mean())
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            report_text = f"""======================================================================
CRISISNEXUS AI - JOINT COMMAND OPERATIONS BRIEF
Generated: {timestamp}
Territory Focus: {rep_dist} District Joint Response Sector
Classification: CONFIDENTIAL / INTER-AGENCY OPERATIONS
======================================================================

1. SITUATION REPORT BRIEFING
----------------------------
This crisis action brief reviews active emergency responses in the {rep_dist} sector 
focusing on incident vectors: {', '.join(rep_incidents)}.

A total of {total_cases} incidents are registered matching the query constraints. 
Of these, {high_urgency_cases} cases ({((high_urgency_cases/total_cases)*100):.1f}%) are flagged as HIGH/CRITICAL URGENCY.
The dominant emergency vector is {top_incident}, representing {top_incident_count} reports 
({top_incident_pct:.1f}% of total).

2. OPERATIONAL ENVIRONMENT DATA
--------------------------------
Sector Population Density: Avg {avg_density} people/sq km.
Spatial Hotspot Vector: Sector patrols coordinate dispatch loads.

Temporal Allocation Alert:
Approximately {night_pct:.1f}% of emergencies occurred during night hours (22:00 - 05:00). 
This requires adjusting fleet shift rotations.

3. RESOURCE AND AGENCY DISPATCH METRICS
---------------------------------------
The primary responding agency is {top_agency}. 
Simulation logs record active dispatches to this sector.

Nearest Hospital Facility:
Ambulance dispatches coordinate with the local district General Hospital. 
Total patient routes have been routed to handle medical capacity.

4. ACTIONABLE TACTICAL RECOMMENDATIONS
--------------------------------------
To optimize multi-agency response metrics, the command board advises:
  * Adjust fleet staging areas in {rep_dist} to concentrate within high-density zones.
  * Mobilize {top_agency} units during nighttime window (22:00 - 05:00) to combat dispatch delay bottlenecks.
  * Audit available hospital beds continuously before ambulance dispatch routing.
  * Monitor surge indices in {rep_dist} for {top_incident} to trigger preemptive staging calls.

======================================================================
END OF BRIEF - KARNATAKA EMERGENCY SERVICES JOINT COMMAND BOARD
======================================================================
"""
            
            st.markdown("### 📋 Generated Tactical Briefing Preview")
            st.text_area("Operations Report Text Preview", report_text, height=450)
            
            dl_c1, dl_c2 = st.columns(2)
            with dl_c1:
                st.download_button(
                    label="⬇️ Download Operations Brief (TXT)",
                    data=report_text,
                    file_name=f"CrisisNexus_Deployment_Report_{rep_dist}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            with dl_c2:
                if REPORTLAB_OK:
                    pdf_buffer = io.BytesIO()
                    doc = SimpleDocTemplate(
                        pdf_buffer,
                        pagesize=A4,
                        rightMargin=2*cm, leftMargin=2*cm,
                        topMargin=2*cm, bottomMargin=2*cm
                    )
                    styles = getSampleStyleSheet()
                    
                    title_style = ParagraphStyle(
                        "Title", parent=styles["Heading1"],
                        fontSize=18, textColor=rl_colors.HexColor("#1e3a8a"),
                        spaceAfter=6
                    )
                    subtitle_style = ParagraphStyle(
                        "Subtitle", parent=styles["Normal"],
                        fontSize=10, textColor=rl_colors.HexColor("#4b5563"),
                        spaceAfter=12
                    )
                    section_style = ParagraphStyle(
                        "Section", parent=styles["Heading2"],
                        fontSize=12, textColor=rl_colors.HexColor("#1f2937"),
                        spaceBefore=14, spaceAfter=4
                    )
                    body_style = ParagraphStyle(
                        "Body", parent=styles["Normal"],
                        fontSize=10, textColor=rl_colors.HexColor("#1f2937"),
                        leading=15, spaceAfter=6
                    )
                    bullet_style = ParagraphStyle(
                        "Bullet", parent=styles["Normal"],
                        fontSize=10, textColor=rl_colors.HexColor("#374151"),
                        leftIndent=14, leading=14, spaceAfter=4
                    )
                    label_style = ParagraphStyle(
                        "Label", parent=styles["Normal"],
                        fontSize=9, textColor=rl_colors.HexColor("#64748b"),
                        spaceAfter=2
                    )
                    
                    high_share = (high_urgency_cases / total_cases) * 100 if total_cases > 0 else 0
                    if high_share >= 50:
                        urg_badge = "CRITICAL LIMIT"
                        badge_color = rl_colors.HexColor("#dc2626")
                    elif high_share >= 20:
                        urg_badge = "ELEVATED ROAD LOAD"
                        badge_color = rl_colors.HexColor("#d97706")
                    else:
                        urg_badge = "STANDARD DEMAND"
                        badge_color = rl_colors.HexColor("#16a34a")
                        
                    story = []
                    story.append(Paragraph("CrisisNexus AI Joint Command", title_style))
                    story.append(Paragraph(
                        f"Tactical Action Briefing — {rep_dist} Response Sector",
                        subtitle_style
                    ))
                    story.append(Paragraph(f"Generated: {timestamp} | System: SECURE_COMMS", label_style))
                    story.append(HRFlowable(width="100%", thickness=1, color=rl_colors.HexColor("#cbd5e1"), spaceAfter=10))
                    
                    summary_data = [
                        ["Operational Metric", "Sector Summary Details"],
                        ["Total Incident Reports", str(total_cases)],
                        ["High/Critical Urgency Cases", f"{high_urgency_cases} ({high_share:.1f}%)"],
                        ["Sector Threat Status", urg_badge],
                        ["Dominant Incident Vector", f"{top_incident} ({top_incident_pct:.1f}%)"],
                        ["Primary Agency Dispatched", top_agency],
                        ["Nighttime Incident Share", f"{night_pct:.1f}%"],
                    ]
                    tbl = Table(summary_data, colWidths=[7*cm, 9*cm])
                    tbl.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#1e3a8a")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, 0), 10),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.HexColor("#f8fafc"), rl_colors.HexColor("#f1f5f9")]),
                        ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#cbd5e1")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("TEXTCOLOR", (1, 3), (1, 3), badge_color),
                        ("FONTNAME", (1, 3), (1, 3), "Helvetica-Bold"),
                    ]))
                    story.append(tbl)
                    story.append(Spacer(1, 14))
                    
                    story.append(Paragraph("1. Situation Report Briefing", section_style))
                    story.append(Paragraph(
                        f"An audit of {total_cases} reports in the {rep_dist} sector covering incident vectors "
                        f"{', '.join(rep_incidents)} indicates that {high_urgency_cases} incidents are classified as High/Critical urgency. "
                        f"The primary crisis type reported is {top_incident} ({top_incident_pct:.1f}% of total events), which is monitored by {top_agency}.",
                        body_style
                    ))
                    
                    story.append(Paragraph("2. Operational Environment Data", section_style))
                    story.append(Paragraph(
                        f"Active incident load coordinates with average density profiles of {avg_density} people/sq km. "
                        f"Approximately {night_pct:.1f}% of emergencies are reported during nighttime hours, which influences vehicle shift timings.",
                        body_style
                    ))
                    
                    story.append(Paragraph("3. Tactical Recommendations", section_style))
                    recs = [
                        f"Adjust fleet staging coordinates in {rep_dist} district limits to cover dense traffic zones.",
                        f"Increase nighttime patrol and standby capacity for {top_agency} units to reduce travel response times.",
                        f"Monitor available hospital bed counts continuously during active patient routing operations.",
                        f"Pre-stage disaster response gears in {rep_dist} during seasons showing higher risk of {top_incident} events."
                    ]
                    for rec in recs:
                        story.append(Paragraph(f"• {rec}", bullet_style))
                        
                    story.append(Spacer(1, 16))
                    story.append(HRFlowable(width="100%", thickness=0.5, color=rl_colors.HexColor("#94a3b8")))
                    story.append(Spacer(1, 6))
                    story.append(Paragraph("CrisisNexus AI Joint Command Systems | Confidential tactical operations document", label_style))
                    
                    doc.build(story)
                    pdf_bytes = pdf_buffer.getvalue()
                    
                    st.download_button(
                        label="⬇️ Download Operations Brief (PDF)",
                        data=pdf_bytes,
                        file_name=f"CrisisNexus_Deployment_Report_{rep_dist}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )
                else:
                    st.warning("PDF export requires reportlab library. Install reportlab to activate.")
                    
            st.markdown("---")
            st.markdown("### 🖥️ Operations Center Briefing View")
            st.markdown(
                f"""
                <div style="background-color:#111827; padding:25px; border-radius:10px; border:1px solid #374151">
                    <h2 style="color:#f97316; margin-top:0; font-family:'Outfit'">JOINT COMMAND OPERATIONS SUMMARY</h2>
                    <h4 style="color:#9ca3af; font-family:'Outfit'; margin-top:-10px">{rep_dist.upper()} SECTOR BRIEF</h4>
                    <p style="font-size:0.95rem; line-height:1.6; color:#e5e7eb">
                        Analysis of <b>{total_cases} cases</b> indicates a strong coordination load on the <b>{top_agency}</b>. 
                        The primary threat type is <b>{top_incident}</b> (<b>{top_incident_pct:.1f}%</b>), requiring focus of regional coordinators.
                    </p>
                    <p style="font-size:0.95rem; line-height:1.6; color:#e5e7eb">
                        <b>Shift Staging:</b> Roughly <b>{night_pct:.1f}%</b> of emergencies occur overnight, highlighting the need to shift fleet distributions.
                    </p>
                    <p style="font-size:0.95rem; line-height:1.6; color:#e5e7eb">
                        <b>Staging Priority:</b> Focus resources at coordinates: <b>{rep_df['latitude'].mean():.4f}°N, {rep_df['longitude'].mean():.4f}°E</b>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
