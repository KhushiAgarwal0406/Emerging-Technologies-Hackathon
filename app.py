import io
import os
import pickle
from datetime import datetime, timedelta
import subprocess
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import networkx as nx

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
if not os.path.exists("data/crime_data.csv"):
    st.warning("Data file not found. Bootstrapping synthetic dataset...")
    os.makedirs("data", exist_ok=True)
    # Run data generation script
    subprocess.run(["python", "generate_data.py"])

if not os.path.exists("models/risk_model.pkl"):
    st.warning("Prediction model not found. Training model in background...")
    os.makedirs("models", exist_ok=True)
    # Run model training script
    subprocess.run(["python", "train_model.py"])

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="CrimeNexus AI",
    page_icon="🕵️‍♂️",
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
            border-color: rgba(65, 105, 225, 0.4);
            box-shadow: 0 6px 20px rgba(65, 105, 225, 0.15);
        }
        .metric-val {
            font-size: 2.2rem;
            font-weight: 700;
            color: #3b82f6;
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
            background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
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
            background: radial-gradient(circle, rgba(99, 102, 241, 0.08) 0%, transparent 60%);
            pointer-events: none;
        }
        .hero-title {
            font-size: 2.5rem;
            font-weight: 800;
            background: linear-gradient(90deg, #60a5fa, #a5b4fc);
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
            border-color: rgba(99, 102, 241, 0.3);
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
            border: 1px solid rgba(245, 158, 11, 0.3);
            border-left: 5px solid #f59e0b;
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
        .pred-High {
            background: rgba(239, 68, 68, 0.15);
            border: 1px solid #ef4444;
            color: #ef4444;
        }
        .pred-Medium {
            background: rgba(245, 158, 11, 0.15);
            border: 1px solid #f59e0b;
            color: #f59e0b;
        }
        .pred-Low {
            background: rgba(16, 185, 129, 0.15);
            border: 1px solid #10b981;
            color: #10b981;
        }
        </style>
    """, unsafe_allow_html=True)

# --- LOAD DATA & MODELS ---
@st.cache_data
def load_crime_data():
    try:
        df = pd.read_csv("data/crime_data.csv")
        df["date"] = pd.to_datetime(df["date"])
        # Extract additional columns for analysis
        df["year_month"] = df["date"].dt.to_period("M").astype(str)
        df["hour"] = df["time"].apply(lambda x: int(x.split(":")[0]))
        # Group hours into categories
        def get_time_of_day(hr):
            if 5 <= hr < 12: return "Morning"
            elif 12 <= hr < 17: return "Afternoon"
            elif 17 <= hr < 22: return "Evening"
            else: return "Night"
        df["time_of_day"] = df["hour"].apply(get_time_of_day)
        return df
    except Exception as e:
        st.error(f"Error loading crime data: {e}")
        return pd.DataFrame()

@st.cache_resource
def load_risk_model():
    try:
        with open("models/risk_model.pkl", "rb") as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"Error loading prediction model: {e}")
        return None

# Load data and model
df_crime = load_crime_data()
risk_model = load_risk_model()

# --- APP LAYOUT ---
inject_custom_css()

# Sidebar Setup
st.sidebar.markdown(
    '<div class="sidebar-header">'
    '<h2 style="margin:0;color:#3b82f6;font-family:\'Outfit\'">CrimeNexus AI</h2>'
    '<span style="color:#6b7280;font-size:0.8rem">Crime Intelligence Platform</span>'
    '</div>', 
    unsafe_allow_html=True
)

pages = {
    "📌 Home / Overview": "home",
    "📊 Crime Analytics Dashboard": "dashboard",
    "📍 Interactive Hotspot Map": "map",
    "🧠 Risk Prediction ML": "prediction",
    "🕸️ Criminal Network Analysis": "network",
    "🚨 Anomaly & Spikes Alert": "anomaly",
    "📄 Intelligence Reports": "reports"
}

# Selected page
selected_page_title = st.sidebar.radio("Navigation", list(pages.keys()))
current_page = pages[selected_page_title]

# Sidebar Footer
st.sidebar.markdown("---")
st.sidebar.markdown(
    '<div style="text-align:center;font-size:0.75rem;color:#4b5563">'
    'Karnataka State Police Dept.<br>'
    'Crime Intelligence Platform v1.0.0<br>'
    'Powered by Streamlit & ML'
    '</div>',
    unsafe_allow_html=True
)

# ----------------- PAGE 1: HOME -----------------
if current_page == "home":
    st.markdown(
        '<div class="hero-banner">'
        '<h1 class="hero-title">CrimeNexus AI</h1>'
        '<div class="hero-subtitle">AI-Powered Crime Intelligence & Analytical Platform</div>'
        '<div class="hero-desc">An advanced decision support and intelligence analytics system engineered for the Karnataka State Police. CrimeNexus AI aggregates fragmented records, visualizes hotspots, predicts incident risk, detects anomalies, and maps criminal networks to enable proactive policing.</div>'
        '</div>',
        unsafe_allow_html=True
    )
    
    st.markdown("### 🛠️ Core Capabilities")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">📊</div>'
            '<div class="feature-title">Advanced Analytics</div>'
            '<div class="feature-desc">Interactive dashboard presenting historical trends, district distributions, and demographic metrics across Karnataka districts.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">📍</div>'
            '<div class="feature-title">Hotspot Detection</div>'
            '<div class="feature-desc">Geospatial crime mapping using high-fidelity Pydeck overlays to identify high-density clusters and crime points.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">🧠</div>'
            '<div class="feature-title">ML Risk Prediction</div>'
            '<div class="feature-desc">Trained Random Forest classifier to predict crime risk severity (Low, Medium, High) with confidence scoring.</div>'
            '</div>',
            unsafe_allow_html=True
        )
        
    st.markdown("<div style='margin-top:20px'></div>", unsafe_allow_html=True)
    
    col4, col5, col6 = st.columns(3)
    with col4:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">🕸️</div>'
            '<div class="feature-title">Criminal Network Analysis</div>'
            '<div class="feature-desc">Link-analysis representing connections between suspects, cases, victims, and locations to isolate repeat offenders.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    with col5:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">🚨</div>'
            '<div class="feature-title">Anomaly Detection</div>'
            '<div class="feature-desc">Statistically monitors sudden spikes in localized crimes by comparing current frequencies with historical averages.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    with col6:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-icon">📄</div>'
            '<div class="feature-title">Intelligence Reports</div>'
            '<div class="feature-desc">Generates automated executive briefings, modus operandi summaries, and strategic patrol recommendations.</div>'
            '</div>',
            unsafe_allow_html=True
        )
        
    st.markdown("---")
    
    # System Status / Stats Summary
    st.markdown("### 🔍 System Overview")
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.metric("Database Status", "Active 🟢", help="System connects to the data store")
    with sc2:
        st.metric("Total Records Loaded", len(df_crime), help="Total records loaded from data/crime_data.csv")
    with sc3:
        st.metric("Model Status", "RF_Model v1.0" if risk_model is not None else "Inactive 🔴", help="State of pickled ML pipeline")
    with sc4:
        st.metric("Districts Monitored", len(df_crime["district"].unique()), help="Count of monitored Karnataka districts")

# ----------------- PAGE 2: DASHBOARD -----------------
elif current_page == "dashboard":
    st.title("📊 Crime Analytics Dashboard")
    st.markdown("Monitor and analyze crime trends across various districts of Karnataka. Use the filters on the left to customize the charts.")
    
    # Sidebar Filters specific to Dashboard
    st.sidebar.markdown("### Filter Dashboard")
    
    # District filter
    all_districts = sorted(df_crime["district"].unique())
    selected_districts = st.sidebar.multiselect("Select Districts", all_districts, default=all_districts)
    
    # Crime Type filter
    all_crimes = sorted(df_crime["crime_type"].unique())
    selected_crimes = st.sidebar.multiselect("Select Crime Types", all_crimes, default=all_crimes)
    
    # Date slider
    min_date = df_crime["date"].min().to_pydatetime()
    max_date = df_crime["date"].max().to_pydatetime()
    selected_date_range = st.sidebar.slider("Select Date Range", min_value=min_date, max_value=max_date, value=(min_date, max_date))
    
    # Apply filters
    filtered_df = df_crime[
        (df_crime["district"].isin(selected_districts)) &
        (df_crime["crime_type"].isin(selected_crimes)) &
        (df_crime["date"] >= pd.Timestamp(selected_date_range[0])) &
        (df_crime["date"] <= pd.Timestamp(selected_date_range[1]))
    ]
    
    if filtered_df.empty:
        st.warning("No data matches the selected filters. Please expand your filter selection.")
    else:
        # Dynamic Metric Cards
        total_crimes = len(filtered_df)
        high_risk_crimes = len(filtered_df[filtered_df["risk_level"] == "High"])
        num_districts_act = len(filtered_df["district"].unique())
        num_crime_cat = len(filtered_df["crime_type"].unique())
        
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-card">
                    <div class="metric-title">Total Crimes</div>
                    <div class="metric-val">{total_crimes}</div>
                    <div class="metric-desc">Registered cases in timeframe</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">High-Risk Cases</div>
                    <div class="metric-val" style="color: #ef4444;">{high_risk_crimes}</div>
                    <div class="metric-desc">{((high_risk_crimes/total_crimes)*100):.1f}% of total crimes</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Districts Active</div>
                    <div class="metric-val" style="color: #10b981;">{num_districts_act}</div>
                    <div class="metric-desc">Out of {len(all_districts)} total districts</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Crime Categories</div>
                    <div class="metric-val" style="color: #f59e0b;">{num_crime_cat}</div>
                    <div class="metric-desc">Unique crime classifications</div>
                </div>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
        # Plotly Grid (2x2)
        c1, c2 = st.columns(2)
        
        with c1:
            # 1. District-wise crime chart
            district_counts = filtered_df["district"].value_counts().reset_index()
            district_counts.columns = ["District", "Count"]
            fig_district = px.bar(
                district_counts, 
                x="Count", 
                y="District", 
                orientation="h",
                title="Crime Count by District",
                labels={"Count": "Number of Crimes", "District": "District"},
                color="Count",
                color_continuous_scale="Viridis",
                template="plotly_dark"
            )
            fig_district.update_layout(yaxis={"categoryorder": "total ascending"}, height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_district, use_container_width=True)
            
            # 2. Monthly Trend Chart
            trend_df = filtered_df.groupby("year_month").size().reset_index(name="Count")
            trend_df = trend_df.sort_values("year_month")
            fig_trend = px.area(
                trend_df,
                x="year_month",
                y="Count",
                title="Monthly Crime Trend",
                labels={"year_month": "Month", "Count": "Number of Crimes"},
                template="plotly_dark",
                color_discrete_sequence=["#3b82f6"]
            )
            fig_trend.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_trend, use_container_width=True)
            
        with c2:
            # 3. Crime-type distribution chart
            crime_counts = filtered_df["crime_type"].value_counts().reset_index()
            crime_counts.columns = ["Crime Type", "Count"]
            fig_crime = px.pie(
                crime_counts,
                values="Count",
                names="Crime Type",
                hole=0.4,
                title="Crime Type Distribution",
                template="plotly_dark",
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig_crime.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_crime, use_container_width=True)
            
            # 4. Crime severity distribution by crime type
            fig_sev = px.histogram(
                filtered_df,
                x="crime_type",
                color="severity",
                title="Severity Distribution by Crime Type",
                labels={"crime_type": "Crime Type", "severity": "Severity Level"},
                barmode="stack",
                template="plotly_dark",
                color_discrete_map={"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444", "Critical": "#7c3aed"}
            )
            fig_sev.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_sev, use_container_width=True)

        # Bottom section: Temporal Analysis (Time of Day)
        st.markdown("### 🕒 Temporal Patterns")
        tc1, tc2 = st.columns([1, 2])
        with tc1:
            tod_counts = filtered_df["time_of_day"].value_counts().reset_index()
            tod_counts.columns = ["Time of Day", "Count"]
            fig_tod = px.pie(
                tod_counts,
                values="Count",
                names="Time of Day",
                title="Crime Occurrences by Time of Day",
                template="plotly_dark",
                color_discrete_map={"Morning": "#60a5fa", "Afternoon": "#f59e0b", "Evening": "#a5b4fc", "Night": "#1e1b4b"}
            )
            fig_tod.update_layout(height=300)
            st.plotly_chart(fig_tod, use_container_width=True)
        with tc2:
            # Hourly trend
            hourly_counts = filtered_df.groupby("hour").size().reset_index(name="Count")
            fig_hour = px.line(
                hourly_counts,
                x="hour",
                y="Count",
                title="Hourly Crime Distribution (24-Hour Clock)",
                labels={"hour": "Hour of Day", "Count": "Number of Crimes"},
                template="plotly_dark",
                markers=True
            )
            fig_hour.update_layout(height=300)
            st.plotly_chart(fig_hour, use_container_width=True)

# ----------------- PAGE 3: HOTSPOT MAP -----------------
elif current_page == "map":
    st.title("📍 Interactive Hotspot Map")
    st.markdown("Visualize localized incident coordinates across Karnataka. Filter map data using the sidebar options.")
    
    # Sidebar Filters
    st.sidebar.markdown("### Map Filters")
    map_district = st.sidebar.selectbox("Select District", ["All"] + sorted(list(df_crime["district"].unique())))
    map_crime = st.sidebar.multiselect("Select Crime Types", sorted(list(df_crime["crime_type"].unique())), default=sorted(list(df_crime["crime_type"].unique())))
    map_risk = st.sidebar.multiselect("Select Risk Levels", ["Low", "Medium", "High"], default=["Low", "Medium", "High"])
    map_severity = st.sidebar.multiselect("Select Severity", ["Low", "Medium", "High", "Critical"], default=["Low", "Medium", "High", "Critical"])
    
    map_layer_type = st.sidebar.radio("Map Visualization Style", ["Scatter Points", "Hexagon Heatmap"])
    
    # Filter dataset
    map_df = df_crime.copy()
    if map_district != "All":
        map_df = map_df[map_df["district"] == map_district]
    
    map_df = map_df[
        (map_df["crime_type"].isin(map_crime)) &
        (map_df["risk_level"].isin(map_risk)) &
        (map_df["severity"].isin(map_severity))
    ]
    
    if map_df.empty:
        st.warning("No data points available with the current filter selection.")
    else:
        # Define coordinates for map center
        avg_lat = map_df["latitude"].mean()
        avg_lon = map_df["longitude"].mean()
        zoom_val = 11 if map_district != "All" else 7
        
        # Color mapping for scatter plot
        # Red: [239, 68, 68] (High), Orange: [245, 158, 11] (Medium), Green: [16, 185, 129] (Low)
        def assign_color(row):
            if row["risk_level"] == "High": return [239, 68, 68, 180]
            elif row["risk_level"] == "Medium": return [245, 158, 11, 180]
            else: return [16, 185, 129, 180]
            
        map_df["color"] = map_df.apply(assign_color, axis=1)
        
        # Pydeck Layers
        layers = []
        if map_layer_type == "Scatter Points":
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=map_df,
                    get_position="[longitude, latitude]",
                    get_color="color",
                    get_radius=150 if map_district != "All" else 1000,
                    pickable=True,
                    auto_highlight=True,
                )
            )
        else: # Hexagon Heatmap
            layers.append(
                pdk.Layer(
                    "HexagonLayer",
                    data=map_df,
                    get_position="[longitude, latitude]",
                    radius=500 if map_district != "All" else 3000,
                    elevation_scale=50,
                    elevation_range=[0, 1000],
                    extruded=True,
                    coverage=1,
                    pickable=True
                )
            )
            
        # Tooltip content
        tooltip = {
            "html": "<b>Case ID:</b> {case_id}<br/>"
                    "<b>District:</b> {district}<br/>"
                    "<b>Station:</b> {police_station}<br/>"
                    "<b>Type:</b> {crime_type}<br/>"
                    "<b>Modus Operandi:</b> {modus_operandi}<br/>"
                    "<b>Severity:</b> {severity}<br/>"
                    "<b>Risk Level:</b> {risk_level}",
            "style": {"backgroundColor": "#1e293b", "color": "white"}
        }
        
        # Render Deck
        r_deck = pdk.Deck(
            map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
            initial_view_state=pdk.ViewState(
                latitude=avg_lat,
                longitude=avg_lon,
                zoom=zoom_val,
                pitch=50 if map_layer_type == "Hexagon Heatmap" else 0
            ),
            layers=layers,
            tooltip=tooltip
        )
        
        st.pydeck_chart(r_deck)
        
        # Legend (only for Scatter points)
        if map_layer_type == "Scatter Points":
            st.markdown(
                """
                <div style="display:flex; gap:20px; font-size:0.85rem; margin-top:10px; background:#1f2937; padding:10px 15px; border-radius:5px; width:fit-content; border:1px solid #374151">
                    <div style="display:flex; align-items:center; gap:5px">
                        <span style="display:inline-block; width:12px; height:12px; background-color:#ef4444; border-radius:50%"></span>
                        <span style="color:#f1f5f9;">High Risk</span>
                    </div>
                    <div style="display:flex; align-items:center; gap:5px">
                        <span style="display:inline-block; width:12px; height:12px; background-color:#f59e0b; border-radius:50%"></span>
                        <span style="color:#f1f5f9;">Medium Risk</span>
                    </div>
                    <div style="display:flex; align-items:center; gap:5px">
                        <span style="display:inline-block; width:12px; height:12px; background-color:#10b981; border-radius:50%"></span>
                        <span style="color:#f1f5f9;">Low Risk</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        # Display filtered data table
        st.markdown("### 📋 Filtered Incidents Table")
        st.dataframe(
            map_df[["case_id", "date", "district", "police_station", "crime_type", "severity", "risk_level", "location_type"]],
            use_container_width=True
        )

# ----------------- PAGE 4: RISK PREDICTION -----------------
elif current_page == "prediction":
    st.title("🧠 Crime Risk Prediction Model (ML)")
    st.markdown("Input crime incident parameters to predict case risk classification using our Random Forest ML pipeline.")
    
    if risk_model is None:
        st.error("Prediction model is not trained. Check backend initialization.")
    else:
        # Standard layout: Left column inputs, right column results
        col_in, col_res = st.columns([1, 1])
        
        # Prepopulate inputs or get unique options
        districts_list = sorted(list(df_crime["district"].unique()))
        crime_list = sorted(list(df_crime["crime_type"].unique()))
        
        with col_in:
            st.markdown("### 🖊️ Input Parameters")
            
            p_district = st.selectbox("Select District", districts_list, index=0)
            p_crime = st.selectbox("Select Crime Type", crime_list, index=0)
            p_severity = st.selectbox("Select Severity Level", ["Low", "Medium", "High", "Critical"], index=1)
            
            p_prev_crimes = st.slider("Previous Crime Count of Suspect", 0, 20, 1)
            
            # Base density for district
            base_density = int(df_crime[df_crime["district"] == p_district]["population_density"].mean())
            p_density = st.slider("Population Density (people/sq km)", 100, 5000, base_density)
            
            p_time = st.slider("Time of Day (Hour - 24h format)", 0, 23, 20)
            
            predict_btn = st.button("Generate Risk Assessment", type="primary")
            
        with col_res:
            st.markdown("### 🔍 Machine Learning Assessment")
            
            if predict_btn:
                # Prepare single-row df
                input_df = pd.DataFrame([{
                    "district": p_district,
                    "crime_type": p_crime,
                    "severity": p_severity,
                    "previous_crime_count": p_prev_crimes,
                    "population_density": p_density,
                    "hour": p_time
                }])
                
                # Make prediction
                # pipeline maps: 0 -> Low, 1 -> Medium, 2 -> High
                pred_idx = risk_model.predict(input_df)[0]
                pred_probs = risk_model.predict_proba(input_df)[0]
                
                risk_labels = {0: "Low", 1: "Medium", 2: "High"}
                predicted_risk = risk_labels[pred_idx]
                confidence_score = pred_probs[pred_idx] * 100
                
                # Custom result alert
                st.markdown(
                    f"""
                    <div class="pred-box pred-{predicted_risk}">
                        <h2 style="margin:0; font-family:'Outfit'">{predicted_risk.upper()} RISK DETECTED</h2>
                        <div style="font-size:1.1rem; margin-top:5px">Model Confidence: <b>{confidence_score:.2f}%</b></div>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
                
                # Confidence breakdown chart
                prob_df = pd.DataFrame({
                    "Risk Level": ["Low", "Medium", "High"],
                    "Probability": [pred_probs[0], pred_probs[1], pred_probs[2]]
                })
                
                fig_probs = px.bar(
                    prob_df,
                    x="Probability",
                    y="Risk Level",
                    orientation="h",
                    title="Model Confidence Distribution",
                    template="plotly_dark",
                    color="Risk Level",
                    color_discrete_map={"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444"}
                )
                fig_probs.update_layout(xaxis_range=[0, 1], height=240, showlegend=False)
                st.plotly_chart(fig_probs, use_container_width=True)
                
            else:
                st.info("Input incident details and click 'Generate Risk Assessment' to view predictions.")

        # ---- EXPLAINABLE AI + PATROL RECOMMENDATION (renders below both columns after prediction) ----
        if predict_btn and risk_model is not None:
            st.markdown("---")

            xai_col, patrol_col = st.columns(2)

            # ---- EXPLAINABLE AI ----
            with xai_col:
                st.markdown("### 🔬 Explainable AI — Why this risk?")

                # Build factor rows: (label, value_text, impact_level)
                def _impact_bar(level):
                    """Return a coloured HTML pill showing impact level."""
                    colour = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"}[level]
                    return (f'<span style="background:{colour};color:#fff;font-size:0.75rem;'
                            f'padding:2px 10px;border-radius:999px;font-weight:600">{level} Impact</span>')

                # --- Crime Type ---
                high_crimes = ["Homicide", "Drug Trafficking", "Robbery"]
                med_crimes  = ["Burglary", "Assault"]
                if p_crime in high_crimes:
                    ct_impact, ct_note = "High", f"{p_crime} is classified as a serious offence with elevated threat potential."
                elif p_crime in med_crimes:
                    ct_impact, ct_note = "Medium", f"{p_crime} carries moderate criminality indicators."
                else:
                    ct_impact, ct_note = "Low", f"{p_crime} is a lower-severity offence category."

                # --- Severity ---
                sev_map = {"Critical": "High", "High": "High", "Medium": "Medium", "Low": "Low"}
                sev_impact = sev_map[p_severity]
                sev_note = (
                    "Critical/High severity indicates life-threatening or property-significant outcomes."
                    if sev_impact == "High" else
                    "Medium severity — incident requires monitoring but not immediate escalation."
                    if sev_impact == "Medium" else
                    "Low severity — minor incident with limited systemic risk."
                )

                # --- Previous crime count ---
                if p_prev_crimes >= 8:
                    pc_impact, pc_note = "High", f"Suspect has {p_prev_crimes} prior offences — confirmed repeat offender profile."
                elif p_prev_crimes >= 3:
                    pc_impact, pc_note = "Medium", f"Suspect has {p_prev_crimes} prior offences — prior criminal history noted."
                else:
                    pc_impact, pc_note = "Low", f"Suspect has {p_prev_crimes} prior offence(s) — limited prior history."

                # --- Population density ---
                if p_density >= 3000:
                    pd_impact, pd_note = "High", f"Density {p_density}/sq km — high-urban zone with elevated escape/crowd risk."
                elif p_density >= 1000:
                    pd_impact, pd_note = "Medium", f"Density {p_density}/sq km — semi-urban area, moderate contextual risk."
                else:
                    pd_impact, pd_note = "Low", f"Density {p_density}/sq km — low-density area, reduced environmental risk."

                # --- Time of day ---
                if p_time >= 22 or p_time <= 4:
                    tod_impact, tod_note = "High", f"Hour {p_time:02d}:00 falls in late-night window (22:00–04:00) — high-risk period."
                elif 17 <= p_time < 22:
                    tod_impact, tod_note = "Medium", f"Hour {p_time:02d}:00 is evening hours — moderate risk period."
                else:
                    tod_impact, tod_note = "Low", f"Hour {p_time:02d}:00 is daytime — lower risk temporal window."

                # --- District crime history ---
                district_crime_count = len(df_crime[df_crime["district"] == p_district])
                total_crimes_global  = len(df_crime)
                dist_pct = (district_crime_count / total_crimes_global) * 100
                if dist_pct >= 15:
                    dh_impact, dh_note = "High", f"{p_district} accounts for {dist_pct:.1f}% of all registered cases — high-activity district."
                elif dist_pct >= 8:
                    dh_impact, dh_note = "Medium", f"{p_district} accounts for {dist_pct:.1f}% of all cases — moderate-activity district."
                else:
                    dh_impact, dh_note = "Low", f"{p_district} accounts for {dist_pct:.1f}% of all cases — lower-activity district."

                factors_xai = [
                    ("🔫 Crime Type",            ct_impact,  ct_note),
                    ("⚠️ Incident Severity",    sev_impact, sev_note),
                    ("🕵️ Prior Crime Count",     pc_impact,  pc_note),
                    ("🏙️ Population Density",   pd_impact,  pd_note),
                    ("🕐 Time of Day",           tod_impact, tod_note),
                    ("📍 District Crime History", dh_impact,  dh_note),
                ]

                # Render as styled cards
                for label, impact, note in factors_xai:
                    bar_html = _impact_bar(impact)
                    st.markdown(
                        f"""
                        <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;
                                    padding:12px 15px;margin-bottom:10px;">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                                <span style="font-weight:600;color:#f1f5f9;font-size:0.9rem;">{label}</span>
                                {bar_html}
                            </div>
                            <div style="color:#94a3b8;font-size:0.82rem;line-height:1.4;">{note}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            # ---- PATROL RECOMMENDATION ----
            with patrol_col:
                st.markdown("### 🚔 Patrol Recommendation")

                if predicted_risk == "Low":
                    patrol_color  = "#10b981"
                    patrol_icon   = "🟢"
                    patrol_header = "Standard Monitoring Protocol"
                    patrol_items  = [
                        "Maintain regular scheduled patrols in the area.",
                        "Conduct routine checks at key public locations.",
                        "Log and monitor any suspicious activity reports.",
                        "Ensure first-responder readiness at the nearest station.",
                        "Continue community engagement and awareness drives.",
                    ]
                    patrol_summary = (f"The assessed risk level for this incident profile is LOW. "
                                      f"Standard patrol cadence is sufficient. No immediate escalation required.")

                elif predicted_risk == "Medium":
                    patrol_color  = "#f59e0b"
                    patrol_icon   = "🟡"
                    patrol_header = "Heightened Vigilance Protocol"
                    patrol_items  = [
                        "Increase patrol frequency in the flagged zone during evening hours.",
                        "Deploy plainclothes officers for preventive surveillance.",
                        "Cross-check suspect profiles against active watch lists.",
                        "Alert nearest rapid response unit for standby readiness.",
                        "Coordinate with local informant networks for early intelligence.",
                        "Assign a dedicated sub-inspector for district-level coordination.",
                    ]
                    patrol_summary = (f"The assessed risk level is MEDIUM. Preventive action is advised. "
                                      f"Increase patrol density and conduct proactive suspect tracking.")

                else:  # High
                    patrol_color  = "#ef4444"
                    patrol_icon   = "🔴"
                    patrol_header = "Critical Response Deployment"
                    patrol_items  = [
                        "Deploy additional armed patrol units to the hotspot zone immediately.",
                        "Activate targeted surveillance and CCTV monitoring.",
                        "Establish a dedicated rapid response team on active standby.",
                        "Issue a district-wide alert to all field officers.",
                        "Initiate suspect identification and apprehension protocols.",
                        "Coordinate with the DSP office for inter-division task force support.",
                        "Implement access restrictions in identified high-risk location types.",
                    ]
                    patrol_summary = (f"The assessed risk level is HIGH. Immediate tactical escalation is required. "
                                      f"All rapid response resources should be placed on active readiness.")

                # Render recommendation card
                st.markdown(
                    f"""
                    <div style="background:#0f172a;border:2px solid {patrol_color};
                                border-radius:10px;padding:18px 20px;margin-bottom:12px;">
                        <div style="font-size:1.1rem;font-weight:700;color:{patrol_color};margin-bottom:8px;">
                            {patrol_icon}&nbsp; {patrol_header}
                        </div>
                        <div style="color:#cbd5e1;font-size:0.85rem;line-height:1.5;">
                            {patrol_summary}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown("**📋 Recommended Actions:**")
                for item in patrol_items:
                    st.markdown(
                        f'<div style="display:flex;gap:8px;align-items:flex-start;margin-bottom:7px;">'
                        f'<span style="color:{patrol_color};font-size:1rem;flex-shrink:0;">▶</span>'
                        f'<span style="color:#1e293b;font-size:0.88rem;font-weight:500;">{item}</span></div>',
                        unsafe_allow_html=True
                    )

# ----------------- PAGE 5: NETWORK ANALYSIS -----------------
elif current_page == "network":
    st.title("🕸️ Criminal Network Analysis")
    st.markdown("Examine relationships between suspects, victims, cases, and locations. Isolate repeat offenders and explore crime rings.")
    
    # We will build a network using NetworkX and render it in Plotly.
    # To keep it readable, let's provide options:
    net_mode = st.radio("Graph Focus Mode", ["Repeat Suspect Focus", "Single Suspect Search", "Case Connectivity View"])
    
    # Pool of repeat suspects for quick search
    # Let's count cases per suspect
    suspect_counts = df_crime["suspect_id"].value_counts()
    repeat_suspects_list = suspect_counts[suspect_counts > 1].index.tolist()
    
    if net_mode == "Repeat Suspect Focus":
        st.markdown("### 🕵️ Repeat Suspect Relationships")
        st.write("Displaying connections for suspects with multiple offenses (limited to top 10 repeat offenders to prevent visual clutter).")
        
        # Get cases for top 10 repeat suspects
        top_repeats = suspect_counts.head(10).index.tolist()
        net_df = df_crime[df_crime["suspect_id"].isin(top_repeats)]
        
    elif net_mode == "Single Suspect Search":
        st.markdown("### 🔍 Select Suspect Network")
        search_suspect = st.selectbox("Choose Suspect Profile", sorted(df_crime["suspect_id"].unique()))
        net_df = df_crime[df_crime["suspect_id"] == search_suspect]
        
    else: # Case Connectivity View
        st.markdown("### 📂 Choose Case Network")
        search_case = st.selectbox("Choose Case ID", sorted(df_crime["case_id"].unique()))
        # Get suspect in that case
        susp_id = df_crime[df_crime["case_id"] == search_case]["suspect_id"].values[0]
        # Get all cases this suspect is connected to
        net_df = df_crime[df_crime["suspect_id"] == susp_id]
        
    # Build NetworkX Graph
    G = nx.Graph()
    
    for idx, row in net_df.iterrows():
        case = row["case_id"]
        suspect = row["suspect_id"]
        victim = row["victim_id"]
        location = f"{row['district']} ({row['police_station']})"
        
        # Add Nodes with attributes
        G.add_node(suspect, type="Suspect", name=suspect)
        G.add_node(case, type="Case", name=case, label=f"Case: {row['crime_type']}")
        G.add_node(victim, type="Victim", name=victim)
        G.add_node(location, type="Location", name=location)
        
        # Add edges
        G.add_edge(suspect, case, relation="committed")
        G.add_edge(case, victim, relation="targeted")
        G.add_edge(case, location, relation="occurred_at")
        
    # Run spring layout
    pos = nx.spring_layout(G, k=0.4, seed=42)
    
    # Separate nodes by type for visual rendering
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
    
    # Create Node traces for different types
    node_types = ["Suspect", "Case", "Victim", "Location"]
    colors = {
        "Suspect": "#ef4444",   # Red
        "Case": "#f59e0b",      # Yellow
        "Victim": "#10b981",    # Green
        "Location": "#8b5cf6"  # Purple
    }
    sizes = {
        "Suspect": 15,
        "Case": 12,
        "Victim": 10,
        "Location": 14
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
                
                # Check if repeat offender
                if nt == "Suspect":
                    num_crimes = len(df_crime[df_crime["suspect_id"] == node])
                    node_text.append(f"Suspect: {node}<br/>Registered offenses: {num_crimes}")
                elif nt == "Case":
                    case_details = net_df[net_df["case_id"] == node].iloc[0]
                    node_text.append(f"Case: {node}<br/>Type: {case_details['crime_type']}<br/>Severity: {case_details['severity']}<br/>MO: {case_details['modus_operandi']}")
                elif nt == "Victim":
                    node_text.append(f"Victim: {node}")
                else:
                    node_text.append(f"Location: {node}")
                    
        # Apply larger size for repeat offenders
        node_size_list = []
        for node in G.nodes():
            if G.nodes[node]["type"] == nt:
                if nt == "Suspect":
                    num_crimes = len(df_crime[df_crime["suspect_id"] == node])
                    node_size_list.append(sizes[nt] + (num_crimes * 2))
                else:
                    node_size_list.append(sizes[nt])
                    
        trace = go.Scatter(
            x=nodes_x, y=nodes_y,
            mode='markers+text',
            hoverinfo='text',
            text=[node for node in G.nodes() if G.nodes[node]["type"] == nt],
            textposition="bottom center",
            hovertext=node_text,
            name=nt,
            marker=dict(
                showscale=False,
                color=colors[nt],
                size=node_size_list,
                line=dict(width=2, color='white')
            )
        )
        node_traces.append(trace)
        
    # Render network in Plotly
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
    fig_net.update_layout(
        title=dict(
            text="Link-Analysis Criminal Relationship Network",
            font=dict(size=16)
        )
    )
    
    st.plotly_chart(fig_net, use_container_width=True)
    
    # Legend Explanation
    st.markdown(
        """
        > [!NOTE]
        > **Suspect node sizes** scale based on their total offenses in the system database. Large red nodes highlight prominent repeat offenders.
        """
    )
    
    # Detail analysis table for selected elements
    st.markdown("### 📋 Network Connections Data")
    st.dataframe(net_df[["case_id", "crime_type", "suspect_id", "victim_id", "district", "police_station", "severity"]], use_container_width=True)

# ----------------- PAGE 6: ANOMALY ALERT -----------------
elif current_page == "anomaly":
    st.title("🚨 Anomaly & Spikes Alert System")
    st.markdown("Our engine monitors sudden spikes in localized crime by comparing recent crime frequency against historical baselines.")
    
    # We will split data into Historical (first 10 months) and Current (last 2 months)
    # The start_date generated was 365 days ago.
    latest_date = df_crime["date"].max()
    historical_cutoff = latest_date - timedelta(days=60)
    
    hist_df = df_crime[df_crime["date"] < historical_cutoff]
    curr_df = df_crime[df_crime["date"] >= historical_cutoff]
    
    # Number of months in historical and current periods
    num_hist_months = 10.0
    num_curr_months = 2.0
    
    # Group by district and crime_type to calculate counts
    hist_counts = hist_df.groupby(["district", "crime_type"]).size().reset_index(name="hist_count")
    curr_counts = curr_df.groupby(["district", "crime_type"]).size().reset_index(name="curr_count")
    
    # Merge counts
    anomaly_df = pd.merge(hist_counts, curr_counts, on=["district", "crime_type"], how="outer").fillna(0)
    
    # Calculate monthly averages
    anomaly_df["hist_avg_monthly"] = anomaly_df["hist_count"] / num_hist_months
    anomaly_df["curr_avg_monthly"] = anomaly_df["curr_count"] / num_curr_months
    
    # Compute Anomaly Ratio (Current Month Avg / Hist Month Avg)
    # Avoid division by zero
    anomaly_df["anomaly_ratio"] = anomaly_df.apply(
        lambda r: r["curr_avg_monthly"] / r["hist_avg_monthly"] if r["hist_avg_monthly"] > 0 
        else (r["curr_avg_monthly"] * 2.0 if r["curr_avg_monthly"] > 0 else 0),
        axis=1
    )
    
    # Filter anomalies: Ratio > 1.5 and Current count is significant (>= 3 cases in last 2 months)
    anomalies = anomaly_df[
        (anomaly_df["anomaly_ratio"] >= 1.5) & 
        (anomaly_df["curr_count"] >= 3)
    ].sort_values("anomaly_ratio", ascending=False)
    
    col_al, col_cht = st.columns([1, 1])
    
    with col_al:
        st.markdown("### 🔔 Active Intelligence Alerts")
        
        if anomalies.empty:
            st.success("🟢 No critical crime spikes detected across districts. Crime frequencies are within normal statistical variance.")
        else:
            for idx, row in anomalies.iterrows():
                dist = row["district"]
                crime = row["crime_type"]
                ratio = row["anomaly_ratio"]
                curr_c = row["curr_count"]
                hist_avg = row["hist_avg_monthly"]
                
                # Check status class (Critical vs Warning)
                if ratio >= 2.2:
                    st.markdown(
                        f"""
                        <div class="alert-card">
                            <div class="alert-title">🚨 CRITICAL SPIKE: {crime.upper()} in {dist}</div>
                            <div class="alert-desc">
                                Registered cases surged to <b>{curr_c} cases</b> in the last 60 days (avg <b>{(curr_c/2.0):.1f}/mo</b>) 
                                compared to the historical monthly average of <b>{hist_avg:.1f}/mo</b>. 
                                <br><b>Anomalous multiplier: {ratio:.1f}x</b>. Recommend increased night patrols.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="alert-card-warning">
                            <div class="alert-title">⚠️ WARNING: {crime.upper()} in {dist}</div>
                            <div class="alert-desc">
                                Cases show an upward trend of <b>{curr_c} cases</b> in the last 60 days (avg <b>{(curr_c/2.0):.1f}/mo</b>) 
                                vs historical monthly average of <b>{hist_avg:.1f}/mo</b>. 
                                <br><b>Anomalous multiplier: {ratio:.1f}x</b>. Local division advised to audit modus operandi.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
    with col_cht:
        st.markdown("### 📈 Visualizing Spikes")
        if not anomalies.empty:
            # Show top 8 anomalies
            top_anom = anomalies.head(8)
            
            # Melt for side-by-side bar chart
            melted_anom = pd.melt(
                top_anom,
                id_vars=["district", "crime_type"],
                value_vars=["hist_avg_monthly", "curr_avg_monthly"],
                var_name="Period",
                value_name="Monthly Average"
            )
            melted_anom["Period"] = melted_anom["Period"].map({
                "hist_avg_monthly": "Historical Avg",
                "curr_avg_monthly": "Recent Avg (Last 60d)"
            })
            melted_anom["Location-Type"] = melted_anom["district"] + " - " + melted_anom["crime_type"]
            
            fig_anom = px.bar(
                melted_anom,
                x="Location-Type",
                y="Monthly Average",
                color="Period",
                barmode="group",
                title="Historical vs Recent Crime Rates for Spike Sectors",
                template="plotly_dark",
                color_discrete_map={"Historical Avg": "#4b5563", "Recent Avg (Last 60d)": "#ef4444"}
            )
            fig_anom.update_layout(xaxis_tickangle=-45, height=450)
            st.plotly_chart(fig_anom, use_container_width=True)
        else:
            st.info("No anomalies to graph.")

# ----------------- PAGE 7: REPORTS -----------------
elif current_page == "reports":
    st.title("📄 Intelligence Report Generator")
    st.markdown("Compile comprehensive criminal intelligence briefs based on specific territorial and operational parameters.")
    
    # Filter selection
    st.markdown("### ⚙️ Select Briefing Scope")
    r_cols = st.columns(3)
    with r_cols[0]:
        rep_dist = st.selectbox("Territory (District)", sorted(df_crime["district"].unique()))
    with r_cols[1]:
        rep_crimes = st.multiselect("Incident Focus (Crime Types)", sorted(df_crime["crime_type"].unique()), default=["Theft", "Robbery", "Burglary"])
    with r_cols[2]:
        rep_level = st.multiselect("Threat Categorization (Risk Levels)", ["Low", "Medium", "High"], default=["Medium", "High"])
        
    generate_rep = st.button("Generate Intelligence Report", type="primary")
    
    if generate_rep:
        # Filter data for report
        rep_df = df_crime[
            (df_crime["district"] == rep_dist) &
            (df_crime["crime_type"].isin(rep_crimes)) &
            (df_crime["risk_level"].isin(rep_level))
        ]
        
        if rep_df.empty:
            st.warning("No incidents matched the report constraints. Expand your query parameters.")
        else:
            total_cases = len(rep_df)
            high_risk_cases = len(rep_df[rep_df["risk_level"] == "High"])
            
            # Most frequent crime
            top_crime = rep_df["crime_type"].value_counts().index[0]
            top_crime_count = rep_df["crime_type"].value_counts().values[0]
            top_crime_pct = (top_crime_count / total_cases) * 100
            
            # Most frequent location
            top_loc = rep_df["location_type"].value_counts().index[0]
            
            # Most active police station
            top_ps = rep_df["police_station"].value_counts().index[0]
            
            # Repeat offender suspect
            rep_susp_counts = rep_df["suspect_id"].value_counts()
            top_susp = rep_susp_counts.index[0]
            top_susp_cnt = rep_susp_counts.values[0]
            
            # Most common MO
            top_mo = rep_df[rep_df["crime_type"] == top_crime]["modus_operandi"].value_counts().index[0]
            
            # Temporal concentration (night vs day)
            night_crimes = len(rep_df[rep_df["time_of_day"] == "Night"])
            night_pct = (night_crimes / total_cases) * 100
            
            # Format report content
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            report_text = f"""======================================================================
CRIMENEXUS AI - CONFIDENTIAL INTELLIGENCE BRIEF
Generated: {timestamp}
Territory Focus: {rep_dist} District, Karnataka
======================================================================

1. EXECUTIVE BRIEF
------------------
This intelligence report compiles active criminal records in the {rep_dist} district 
spanning the target focus sectors: {', '.join(rep_crimes)}.

A total of {total_cases} active cases have been cataloged matching these constraints. 
Of these, {high_risk_cases} cases ({((high_risk_cases/total_cases)*100):.1f}%) are categorized as HIGH RISK. 
The primary crime vector in this scope is {top_crime}, accounting for {top_crime_count} incidents 
({top_crime_pct:.1f}% of total).

Key Hotspot Sector:
The greatest density of incidents is registered under the jurisdiction of the 
{top_ps} sector, with localized activities concentrated in {top_loc} zones.

2. CRIMINAL TACTICS (MODUS OPERANDI)
------------------------------------
Modus Operandi audit reveals a significant concentration of:
  "{top_mo}"
for {top_crime} cases.

Temporal Analysis:
Incidents show high temporal concentration during NIGHT hours, with {night_pct:.1f}% 
of occurrences falling between 22:00 and 05:00.

3. SUSPECT & LINK INTELLIGENCE
------------------------------
Suspect link auditing indicates that repeat offenders are actively driving crime volumes.
The most active suspect link identified is:
  Suspect Profile: {top_susp}
  Linked Case Count in District: {top_susp_cnt} cases.
This individual exhibits linkages across multiple victims and location types in {rep_dist}.

4. ACTIONABLE OPERATIONAL RECOMMENDATIONS
-----------------------------------------
Based on automated risk modeling and spatial-temporal trends, we advise the following:
  * Deploy intensive motorized night patrols (22:00 - 05:00) in {top_loc} areas within the {top_ps} limits.
  * Establish targeted checkpoint coordinates near coordinates {rep_df['latitude'].mean():.4f}°N, {rep_df['longitude'].mean():.4f}°E.
  * Circulate suspect dossier for {top_susp} to all field teams in {rep_dist} for prompt tracking.
  * Enhance public lighting and coordinate CCTV feeds in high-frequency {top_loc} nodes.

======================================================================
END OF BRIEF - KARNATAKA STATE POLICE CRIME INTELLIGENCE DIVISION
======================================================================
"""
            
            st.markdown("### 📋 Generated Intelligence Brief")
            st.text_area("Report Preview", report_text, height=450)
            
            # ---- Download Buttons: TXT + PDF ----
            dl_col1, dl_col2 = st.columns(2)

            with dl_col1:
                st.download_button(
                    label="⬇️ Download Intelligence Brief (TXT)",
                    data=report_text,
                    file_name=f"CrimeNexus_Intelligence_Report_{rep_dist}.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            with dl_col2:
                # Build PDF using ReportLab
                if REPORTLAB_OK:
                    pdf_buffer = io.BytesIO()
                    doc = SimpleDocTemplate(
                        pdf_buffer,
                        pagesize=A4,
                        rightMargin=2*cm, leftMargin=2*cm,
                        topMargin=2*cm, bottomMargin=2*cm
                    )
                    styles = getSampleStyleSheet()

                    # Custom styles
                    title_style = ParagraphStyle(
                        "Title", parent=styles["Heading1"],
                        fontSize=18, textColor=rl_colors.HexColor("#1e3a5f"),
                        spaceAfter=6
                    )
                    subtitle_style = ParagraphStyle(
                        "Subtitle", parent=styles["Normal"],
                        fontSize=10, textColor=rl_colors.HexColor("#64748b"),
                        spaceAfter=12
                    )
                    section_style = ParagraphStyle(
                        "Section", parent=styles["Heading2"],
                        fontSize=12, textColor=rl_colors.HexColor("#1e293b"),
                        spaceBefore=14, spaceAfter=4
                    )
                    body_style = ParagraphStyle(
                        "Body", parent=styles["Normal"],
                        fontSize=10, textColor=rl_colors.HexColor("#1e293b"),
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

                    # Determine overall risk from high_risk_cases share
                    high_share = (high_risk_cases / total_cases) * 100
                    if high_share >= 50:
                        risk_badge = "HIGH"
                        risk_color = rl_colors.HexColor("#dc2626")
                    elif high_share >= 20:
                        risk_badge = "MEDIUM"
                        risk_color = rl_colors.HexColor("#d97706")
                    else:
                        risk_badge = "LOW"
                        risk_color = rl_colors.HexColor("#059669")

                    # Build flowables
                    story = []

                    story.append(Paragraph("CrimeNexus AI", title_style))
                    story.append(Paragraph(
                        f"Confidential Intelligence Brief — {rep_dist} District, Karnataka",
                        subtitle_style
                    ))
                    story.append(Paragraph(f"Generated: {timestamp}", label_style))
                    story.append(HRFlowable(width="100%", thickness=1,
                                            color=rl_colors.HexColor("#cbd5e1"), spaceAfter=10))

                    # Summary table (key metrics)
                    summary_data = [
                        ["Metric", "Value"],
                        ["Total Cases Analyzed",      str(total_cases)],
                        ["High-Risk Cases",            f"{high_risk_cases} ({high_share:.1f}%)"],
                        ["Overall Risk Classification", risk_badge],
                        ["Primary Crime Vector",        f"{top_crime} ({top_crime_pct:.1f}%)"],
                        ["Key Hotspot Station",         top_ps],
                        ["Dominant Location Type",      top_loc],
                        ["Night-Time Crime Share",      f"{night_pct:.1f}%"],
                    ]
                    tbl = Table(summary_data, colWidths=[7*cm, 9*cm])
                    tbl.setStyle(TableStyle([
                        ("BACKGROUND",   (0, 0), (-1, 0), rl_colors.HexColor("#1e3a5f")),
                        ("TEXTCOLOR",    (0, 0), (-1, 0), rl_colors.white),
                        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE",     (0, 0), (-1, 0), 10),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                         [rl_colors.HexColor("#f8fafc"), rl_colors.HexColor("#e2e8f0")]),
                        ("FONTNAME",     (0, 1), (-1, -1), "Helvetica"),
                        ("FONTSIZE",     (0, 1), (-1, -1), 9),
                        ("TEXTCOLOR",    (0, 1), (-1, -1), rl_colors.HexColor("#1e293b")),
                        ("GRID",         (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#cbd5e1")),
                        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING",   (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        # Highlight overall risk row
                        ("TEXTCOLOR",    (1, 3), (1, 3), risk_color),
                        ("FONTNAME",     (1, 3), (1, 3), "Helvetica-Bold"),
                    ]))
                    story.append(tbl)
                    story.append(Spacer(1, 14))

                    # Section 1 – Executive Summary
                    story.append(Paragraph("1. Executive Summary", section_style))
                    story.append(Paragraph(
                        f"An analysis of {total_cases} cases in {rep_dist} district covering the crime types "
                        f"{', '.join(rep_crimes)} reveals that {high_risk_cases} cases ({high_share:.1f}%) "
                        f"are classified as HIGH RISK. The dominant crime vector is {top_crime} "
                        f"({top_crime_pct:.1f}% of cases), primarily concentrated around {top_ps}.",
                        body_style
                    ))

                    # Section 2 – Trend Insight
                    story.append(Paragraph("2. Trend Insight", section_style))
                    story.append(Paragraph(
                        f"{night_pct:.1f}% of incidents occur during night hours (22:00–05:00). "
                        f"The leading modus operandi for {top_crime} is: \"{top_mo}\". "
                        f"Activities are concentrated in {top_loc} zones.",
                        body_style
                    ))

                    # Section 3 – Suspect Intelligence
                    story.append(Paragraph("3. Suspect & Link Intelligence", section_style))
                    story.append(Paragraph(
                        f"Repeat offender analysis identifies suspect {top_susp} as the most active "
                        f"individual in this dataset, linked to {top_susp_cnt} case(s) within {rep_dist}.",
                        body_style
                    ))

                    # Section 4 – Recommended Actions
                    story.append(Paragraph("4. Recommended Actions", section_style))
                    rec_actions = [
                        f"Deploy intensive night patrols (22:00–05:00) in {top_loc} zones under {top_ps} jurisdiction.",
                        f"Establish checkpoints near coordinates {rep_df['latitude'].mean():.4f}°N, {rep_df['longitude'].mean():.4f}°E.",
                        f"Circulate suspect dossier for {top_susp} to all field teams in {rep_dist}.",
                        f"Enhance CCTV coverage and public lighting in high-frequency {top_loc} nodes.",
                    ]
                    for action in rec_actions:
                        story.append(Paragraph(f"• {action}", bullet_style))

                    story.append(Spacer(1, 16))
                    story.append(HRFlowable(width="100%", thickness=0.5,
                                            color=rl_colors.HexColor("#94a3b8")))
                    story.append(Spacer(1, 6))
                    story.append(Paragraph(
                        "Karnataka State Police — Crime Intelligence Division | CrimeNexus AI v1.0",
                        label_style
                    ))

                    doc.build(story)
                    pdf_bytes = pdf_buffer.getvalue()

                    st.download_button(
                        label="⬇️ Download Intelligence Brief (PDF)",
                        data=pdf_bytes,
                        file_name=f"CrimeNexus_Intelligence_Report_{rep_dist}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )
                else:
                    st.warning("PDF export unavailable. Run: `pip install reportlab`")
            
            # Simple PDF/HTML formatted layout for UI screenshot
            st.markdown("---")
            st.markdown("### 🖥️ Briefing Presentation View")
            st.markdown(
                f"""
                <div style="background-color:#1e293b; padding:25px; border-radius:10px; border:1px solid #475569">
                    <h2 style="color:#60a5fa; margin-top:0; font-family:'Outfit'">EXECUTIVE INTELLIGENCE BRIEF</h2>
                    <h4 style="color:#94a3b8; font-family:'Outfit'; margin-top:-10px">{rep_dist.upper()} DISTRICT</h4>
                    <p style="font-size:0.95rem; line-height:1.6; color:#e2e8f0">
                        Analysis of <b>{total_cases} cases</b> indicates a strong crime cluster centered around <b>{top_ps}</b>. 
                        The primary threat type is <b>{top_crime}</b> (<b>{top_crime_pct:.1f}%</b>), with the dominant modus operandi identified as 
                        <i>"{top_mo}"</i>.
                    </p>
                    <p style="font-size:0.95rem; line-height:1.6; color:#e2e8f0">
                        <b>Temporal Spike:</b> Approximately <b>{night_pct:.1f}%</b> of incidents are executed during the night hours, 
                        implying an operational need to shift patrol shifts.
                    </p>
                    <p style="font-size:0.95rem; line-height:1.6; color:#e2e8f0">
                        <b>Repeat Offender Flag:</b> Suspect <b>{top_susp}</b> is linked to <b>{top_susp_cnt} cases</b>, representing a high-priority arrest target.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
