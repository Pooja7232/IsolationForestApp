import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Forest Anomaly Detection",
    page_icon="🌲",
    layout="wide"
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<h1 style='text-align:center;color:#166534'>
🌲 Forest Cover Anomaly Detection Dashboard
</h1>
""", unsafe_allow_html=True)

st.markdown("""
<p style='text-align:center'>
Isolation Forest for Environmental Data Monitoring
</p>
""", unsafe_allow_html=True)

st.divider()

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv("data/covtype.csv")

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("⚙ Model Controls")

contamination = st.sidebar.slider(
    "Contamination Rate",
    0.01,
    0.10,
    0.02
)

sample_size = st.sidebar.slider(
    "Visualization Sample",
    1000,
    10000,
    3000
)

# --------------------------------------------------
# MODEL
# --------------------------------------------------

X = df.iloc[:, :10]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = IsolationForest(
    contamination=contamination,
    random_state=42
)

df["Anomaly"] = model.fit_predict(X_scaled)

# --------------------------------------------------
# KPI
# --------------------------------------------------

anomalies = len(df[df["Anomaly"] == -1])
normal = len(df[df["Anomaly"] == 1])

c1,c2,c3,c4 = st.columns(4)

c1.metric("Records", len(df))
c2.metric("Normal", normal)
c3.metric("Anomalies", anomalies)
c4.metric("Contamination", contamination)

st.divider()

# --------------------------------------------------
# SAMPLE DATA
# --------------------------------------------------

sample = df.sample(
    min(sample_size, len(df)),
    random_state=42
)

# --------------------------------------------------
# SCATTER
# --------------------------------------------------

st.subheader("📊 Elevation vs Slope")

fig = px.scatter(
    sample,
    x="Elevation",
    y="Slope",
    color=sample["Anomaly"].astype(str),
    height=600,
    title="Detected Anomalies"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# --------------------------------------------------
# PIE CHART
# --------------------------------------------------

st.subheader("📈 Anomaly Distribution")

count = df["Anomaly"].value_counts()

pie = px.pie(
    values=count.values,
    names=["Normal","Anomaly"],
    hole=0.5
)

st.plotly_chart(
    pie,
    use_container_width=True
)

# --------------------------------------------------
# HISTOGRAM
# --------------------------------------------------

st.subheader("🌲 Elevation Distribution")

hist = px.histogram(
    sample,
    x="Elevation",
    color=sample["Anomaly"].astype(str),
    nbins=40
)

st.plotly_chart(
    hist,
    use_container_width=True
)

# --------------------------------------------------
# ANOMALY TABLE
# --------------------------------------------------

st.subheader("🚨 Detected Anomalies")

anomaly_df = df[df["Anomaly"] == -1]

st.dataframe(
    anomaly_df.head(50),
    use_container_width=True
)

# --------------------------------------------------
# DOWNLOAD
# --------------------------------------------------

csv = df.to_csv(index=False)

st.download_button(
    "📥 Download Report",
    csv,
    "Forest_Anomaly_Report.csv",
    "text/csv"
)