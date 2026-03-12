import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Predictive Pulse", layout="wide")

st.title("🫀 Predictive Pulse: AI Blood Pressure Risk Analyzer")

st.markdown("""
AI-based system that analyzes **Pulse Rate, Age, and BMI**
to estimate potential **blood pressure risk levels**.
""")

# -------------------------
# USER INPUT
# -------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("Health Parameters")

    pulse = st.slider("Pulse Rate (bpm)", 50, 140, 80)
    age = st.slider("Age", 18, 80, 25)
    bmi = st.slider("BMI", 15.0, 40.0, 22.0)

# -------------------------
# MACHINE LEARNING MODEL
# -------------------------

data = {
"Pulse":[60,70,75,85,95,105,115,125],
"Age":[20,25,30,35,40,50,55,65],
"BMI":[20,22,24,26,28,30,32,34],
"Risk":["Low","Low","Low","Moderate","Moderate","High","High","High"]
}

df = pd.DataFrame(data)

X = df[["Pulse","Age","BMI"]]
y = df["Risk"]

model = DecisionTreeClassifier()
model.fit(X,y)

# -------------------------
# AI RISK SCORE
# -------------------------

risk_score = min((pulse/120 + bmi/30 + age/60)/3 *100,100)

# -------------------------
# PREDICTION
# -------------------------

if st.button("Analyze Blood Pressure Risk"):

    prediction = model.predict([[pulse,age,bmi]])

    if prediction[0] == "Low":
        st.success("🟢 Low Risk")

    elif prediction[0] == "Moderate":
        st.warning("🟡 Moderate Risk")

    else:
        st.error("🔴 High Risk")

# -------------------------
# SPEEDOMETER GAUGE
# -------------------------

with col2:

    st.subheader("AI Health Risk Meter")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        title={'text': "Cardiovascular Risk Score"},
        gauge={
            'axis': {'range': [0,100]},
            'bar': {'color': "red"},
            'steps':[
                {'range':[0,40],'color':'green'},
                {'range':[40,70],'color':'orange'},
                {'range':[70,100],'color':'red'}
            ]
        }
    ))

    st.plotly_chart(fig)

# -------------------------
# HEART WAVEFORM
# -------------------------

st.subheader("Heart Pulse Waveform")

x = np.linspace(0,10,500)
y = np.sin(5*x) + np.random.normal(0,0.1,500)

fig_wave = go.Figure()

fig_wave.add_trace(go.Scatter(
    x=x,
    y=y,
    mode='lines',
    line=dict(color='red', width=3)
))

fig_wave.update_layout(
title="Simulated Heartbeat Signal",
xaxis_title="Time",
yaxis_title="Pulse Amplitude"
)

st.plotly_chart(fig_wave)

# -------------------------
# RISK REGION CHART
# -------------------------

st.subheader("Pulse Risk Regions")

risk_data = pd.DataFrame({
"Pulse":[60,80,100,120],
"Risk":["Safe","Normal","Elevated","High Risk"]
})

fig2 = go.Figure()

fig2.add_trace(go.Bar(
    x=risk_data["Risk"],
    y=risk_data["Pulse"],
    marker_color=["green","blue","orange","red"]
))

fig2.update_layout(
title="Pulse Risk Zones",
xaxis_title="Risk Category",
yaxis_title="Pulse BPM"
)

st.plotly_chart(fig2)

# -------------------------
# MEDICAL REFERENCE
# -------------------------

st.subheader("Medical Reference")

table = pd.DataFrame({

"Metric":["Pulse","Pulse","Pulse","BMI","BMI","BMI"],

"Range":[
"60–80 bpm",
"80–100 bpm",
">100 bpm",
"18.5–24.9",
"25–29.9",
">30"
],

"Meaning":[
"Normal Heart Rate",
"Elevated Pulse",
"High Cardiovascular Stress",
"Healthy Weight",
"Overweight",
"Obesity Risk"
]

})

st.table(table)

# -------------------------
# ARCHITECTURE
# -------------------------

st.subheader("System Architecture")

st.markdown("""

User Health Data Input  
↓  
Feature Processing  
↓  
Machine Learning Model  
↓  
Risk Prediction  
↓  
AI Health Dashboard

""")