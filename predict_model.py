import pandas as pd
import joblib

model = joblib.load("models/blast_furnace_model.pkl")

new_input = pd.DataFrame({
    "sinter_pct": [65],
    "pellet_pct": [65],
    "o2_enrichment": [2],
    "carbon_rate": [400],
    "wind_volume": [1200],
    "blast_humidity": [50],
    "blast_temperature": [1000],
    "basicity": [1.5],
    "sinter_pellet_ratio": [1]
})

prediction = model.predict(new_input)

print("Predicted Productivity:", prediction[0][0], "t/m³/day\nPredicted Slag:", prediction[0][1], "kg/thm")