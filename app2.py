import streamlit as st
import pandas as pd
import joblib
import numpy as np


def optimize(model, fixed_inputs):

    best_score = -1e9
    best_result = None

    # Search ranges
    sinter_pct_range = np.linspace(0, 100, 10)
    pellet_pct_range = np.linspace(0, 100, 10)
    ratio_range = np.linspace(0.1, 0.4, 100)

    for ratio in ratio_range:
        sinter_pct = ratio * 100 / (1 + ratio)
        pellet_pct = 100 - sinter_pct
        input_df = pd.DataFrame({
            "sinter_pct": [sinter_pct],
            "pellet_pct": [pellet_pct],
            "o2_enrichment": [fixed_inputs["o2_enrichment"]],
            "carbon_rate": [fixed_inputs["carbon_rate"]],
            "wind_volume": [fixed_inputs["wind_volume"]],
            "blast_humidity": [fixed_inputs["blast_humidity"]],
            "blast_temperature": [fixed_inputs["blast_temperature"]],
            "basicity": [fixed_inputs["basicity"]],
            "sinter_pellet_ratio": [ratio]
        })

        productivity = model.predict(input_df)[0][0]

        slag = model.predict(input_df)[0][1]

        score = productivity - 0.002 * slag

        if score > best_score:
            best_score = score
            best_result = {
                "sinter_pellet_ratio": ratio,
                "sinter_pct": sinter_pct,
                "pellet_pct": pellet_pct,
                "productivity": productivity,
                "slag": slag
            }

    return best_result


# Page config
st.set_page_config(
    page_title="Blast Furnace AI",
    page_icon="🔥",
    layout="wide"
)

# Load model and scaler
model = joblib.load("models/blast_furnace_model.pkl")

# Title
st.title("🔥 AI-Based Blast Furnace Optimization System")
st.markdown("### Predict Productivity using Machine Learning")

st.markdown("---")

# Sidebar inputs
st.sidebar.header("Input Parameters")

o2_enrichment = st.sidebar.slider("O₂ Enrichment (%)", 0, 100, 2)
carbon_rate = st.sidebar.slider("Carbon Rate (kg/thm)", 300, 500, 400)
wind_volume = st.sidebar.slider("Wind Volume (Nm³/thm)", 50, 500, 275)
blast_humidity = st.sidebar.slider("Blast Humidity (g/Nm³)", 0, 70, 25)
blast_temperature = st.sidebar.slider("Blast Temperature (°C)", 800, 1200, 1000)
basicity = st.sidebar.slider("Basicity", 0.5, 2.5, 1.5) 
sinter_pellet_ratio = st.sidebar.slider("Sinter/Pellet Ratio", 0.1, 0.4, 0.01)  

# Main layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Parameters")

    st.markdown(f"- **O₂ Enrichment:** {o2_enrichment}%")
    st.markdown(f"- **Carbon Rate:** {carbon_rate} kg/thm")
    st.markdown(f"- **Wind Volume:** {wind_volume} Nm³/thm")
    st.markdown(f"- **Blast Humidity:** {blast_humidity} g/Nm³")
    st.markdown(f"- **Blast Temperature:** {blast_temperature} °C")
    st.markdown(f"- **Basicity:** {basicity}")
    st.markdown(f"- **Sinter/Pellet Ratio:** {sinter_pellet_ratio}")

with col2:

    st.subheader("Model Prediction")

    if st.button("Predict Productivity"):
        sinter_pct = sinter_pellet_ratio * 100 / (1 + sinter_pellet_ratio)
        pellet_pct = 100 - sinter_pct
        input_df = pd.DataFrame({
            "sinter_pct": [sinter_pct],
            "pellet_pct": [pellet_pct],
            "o2_enrichment": [o2_enrichment],
            "carbon_rate": [carbon_rate],
            "wind_volume": [wind_volume],
            "blast_humidity": [blast_humidity],
            "blast_temperature": [blast_temperature],
            "basicity": [basicity],
            "sinter_pellet_ratio": [sinter_pellet_ratio]
        }) 
         
        prediction = model.predict(input_df)
        productivity = prediction[0][0]
        slag = prediction[0][1]

    
        st.markdown("### Results")
        col1, col2 = st.columns(2)
        col1.metric("Productivity", f"{productivity:.8f}", "t/m³/day")
        col2.metric("Slag Volume", f"{slag:.6f}", "kg/thm")

    if st.button("Optimize for Maximum Productivity"):

        fixed_inputs = {
            "o2_enrichment": o2_enrichment,
            "carbon_rate": carbon_rate,
            "wind_volume": wind_volume,
            "blast_humidity": blast_humidity,
            "blast_temperature": blast_temperature,
            "basicity": basicity
       }

        result = optimize(model, fixed_inputs)

        st.success("Optimal Conditions Found!")

        col1, col2, col3 = st.columns(3)
        col1.metric("Optimal Sinter/Pellet Ratio", f"{result['sinter_pellet_ratio']:.4f}")
        col2.metric("Predicted Productivity", f"{result['productivity']:.8f}", "t/m³/day")
        col3.metric("Predicted Slag Volume", f"{result['slag']:.6f}", "kg/thm")

        st.markdown("#### Optimal Sinter and Pellet Percentages")
        st.markdown(f"- **Sinter Percentage:** {result['sinter_pct']:.2f}%")
        st.markdown(f"- **Pellet Percentage:** {result['pellet_pct']:.2f}%")


st.markdown("---")

# Info section
st.markdown("### About This Model")
st.info("""
This application uses a machine learning model trained on blast furnace operational data.
It predicts productivity based on key parameters such as coke rate, air blast, ore quality, and burden rate.
""")