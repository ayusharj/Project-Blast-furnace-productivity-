import matplotlib.pyplot as plt
import joblib
import numpy as np 
import pandas as pd

rf_model = joblib.load("models/blast_furnace_model.pkl")

sinter_pct_fixed = 65
pellet_pct_fixed = 65
o2_enrichment_fixed = 2
carbon_rate_fixed = 425
wind_volume_fixed = 1200
blast_humidity_fixed = 10
blast_temperature_fixed = 1050
basicity_fixed = 1.1
sinter_pellet_ratio_fixed = 1.0

var=input("Which variable to plot against productivity? (sinter_pct/pellet_pct/o2_enrichment/carbon_rate/wind_volume/blast_humidity/blast_temperature/basicity/sinter_pellet_ratio): ")
if var == "sinter_pct":
    sinter_pct_range = np.linspace(0, 100, 100)
    df_plot = pd.DataFrame({
        "sinter_pct": sinter_pct_range,
        "pellet_pct": [pellet_pct_fixed] * len(sinter_pct_range),
        "o2_enrichment": [o2_enrichment_fixed] * len(sinter_pct_range),
        "carbon_rate": [carbon_rate_fixed] * len(sinter_pct_range),
        "wind_volume": [wind_volume_fixed] * len(sinter_pct_range),
        "blast_humidity": [blast_humidity_fixed] * len(sinter_pct_range),
        "blast_temperature": [blast_temperature_fixed] * len(sinter_pct_range),
        "basicity": [basicity_fixed] * len(sinter_pct_range),
        "sinter_pellet_ratio": [sinter_pellet_ratio_fixed] * len(sinter_pct_range)
    })
    preds = rf_model.predict(df_plot)[:, 0]
    plt.plot(sinter_pct_range, preds, color='red', linewidth=2)
    plt.xlabel("Sinter Percentage (%)")
    plt.ylabel("Productivity")
    plt.title("Productivity vs Sinter Percentage (Other variables constant)")
    plt.grid()
    plt.show()

elif var == "pellet_pct":
    pellet_pct_range = np.linspace(0, 100, 100)
    df_plot = pd.DataFrame({
        "sinter_pct": [sinter_pct_fixed] * len(pellet_pct_range),
        "pellet_pct": pellet_pct_range,
        "o2_enrichment": [o2_enrichment_fixed] * len(pellet_pct_range),
        "carbon_rate": [carbon_rate_fixed] * len(pellet_pct_range),
        "wind_volume": [wind_volume_fixed] * len(pellet_pct_range),
        "blast_humidity": [blast_humidity_fixed] * len(pellet_pct_range),
        "blast_temperature": [blast_temperature_fixed] * len(pellet_pct_range),
        "basicity": [basicity_fixed] * len(pellet_pct_range),
        "sinter_pellet_ratio": [sinter_pellet_ratio_fixed] * len(pellet_pct_range)
    })
    preds = rf_model.predict(df_plot)[:, 0]
    plt.plot(pellet_pct_range, preds, color='green', linewidth=2)
    plt.xlabel("Pellet Percentage (%)")
    plt.ylabel("Productivity")
    plt.title("Productivity vs Pellet Percentage (Other variables constant)")
    plt.grid()
    plt.show()

elif var == "o2_enrichment":
    o2_enrichment_range = np.linspace(0, 100, 100)
    df_plot = pd.DataFrame({
        "sinter_pct": [sinter_pct_fixed] * len(o2_enrichment_range),
        "pellet_pct": [pellet_pct_fixed] * len(o2_enrichment_range),
        "o2_enrichment": o2_enrichment_range,
        "carbon_rate": [carbon_rate_fixed] * len(o2_enrichment_range),
        "wind_volume": [wind_volume_fixed] * len(o2_enrichment_range),
        "blast_humidity": [blast_humidity_fixed] * len(o2_enrichment_range),
        "blast_temperature": [blast_temperature_fixed] * len(o2_enrichment_range),
        "basicity": [basicity_fixed] * len(o2_enrichment_range),
        "sinter_pellet_ratio": [sinter_pellet_ratio_fixed] * len(o2_enrichment_range)
    })
    preds = rf_model.predict(df_plot)[:, 0]
    plt.plot(o2_enrichment_range, preds, color='purple', linewidth=2)
    plt.xlabel("O₂ Enrichment (%)")
    plt.ylabel("Productivity")
    plt.title("Productivity vs O₂ Enrichment (Other variables constant)")
    plt.grid()
    plt.show()

elif var == "carbon_rate":
    carbon_range = np.linspace(300, 500, 100)
    df_plot = pd.DataFrame({
        "sinter_pct": [sinter_pct_fixed] * len(carbon_range),
        "pellet_pct": [pellet_pct_fixed] * len(carbon_range),
        "o2_enrichment": [o2_enrichment_fixed] * len(carbon_range),
        "carbon_rate": carbon_range,
        "wind_volume": [wind_volume_fixed] * len(carbon_range),
        "blast_humidity": [blast_humidity_fixed] * len(carbon_range),
        "blast_temperature": [blast_temperature_fixed] * len(carbon_range),
        "basicity": [basicity_fixed] * len(carbon_range),
        "sinter_pellet_ratio": [sinter_pellet_ratio_fixed] * len(carbon_range)
    })
    preds = rf_model.predict(df_plot)[:, 0]
    plt.plot(carbon_range, preds, color='blue', linewidth=2)
    plt.xlabel("Carbon Rate (kg/thm)")
    plt.ylabel("Productivity")
    plt.title("Productivity vs Carbon Rate (Other variables constant)")
    plt.grid()
    plt.show()

elif var == "wind_volume":
    wind_range = np.linspace(50, 500, 100)
    df_plot = pd.DataFrame({
        "sinter_pct": [sinter_pct_fixed] * len(wind_range),
        "pellet_pct": [pellet_pct_fixed] * len(wind_range),
        "o2_enrichment": [o2_enrichment_fixed] * len(wind_range),
        "carbon_rate": [carbon_rate_fixed] * len(wind_range),
        "wind_volume": wind_range,
        "blast_humidity": [blast_humidity_fixed] * len(wind_range),
        "blast_temperature": [blast_temperature_fixed] * len(wind_range),
        "basicity": [basicity_fixed] * len(wind_range),
        "sinter_pellet_ratio": [sinter_pellet_ratio_fixed] * len(wind_range)
    })
    preds = rf_model.predict(df_plot)[:, 0]
    plt.plot(wind_range, preds, color='orange', linewidth=2)
    plt.xlabel("Wind Volume (Nm³/thm)")
    plt.ylabel("Productivity")
    plt.title("Productivity vs Wind Volume (Other variables constant)")
    plt.grid()
    plt.show()

elif var == "blast_humidity":
    humidity_range = np.linspace(1, 70, 100)
    df_plot = pd.DataFrame({
        "sinter_pct": [sinter_pct_fixed] * len(humidity_range),
        "pellet_pct": [pellet_pct_fixed] * len(humidity_range),
        "o2_enrichment": [o2_enrichment_fixed] * len(humidity_range),
        "carbon_rate": [carbon_rate_fixed] * len(humidity_range),
        "wind_volume": [wind_volume_fixed] * len(humidity_range),
        "blast_humidity": humidity_range,
        "blast_temperature": [blast_temperature_fixed] * len(humidity_range),
        "basicity": [basicity_fixed] * len(humidity_range),
        "sinter_pellet_ratio": [sinter_pellet_ratio_fixed] * len(humidity_range)
    })
    preds = rf_model.predict(df_plot)[:, 0]
    plt.plot(humidity_range, preds, color='cyan', linewidth=2)
    plt.xlabel("Blast Humidity (g/Nm³)")
    plt.ylabel("Productivity")
    plt.title("Productivity vs Blast Humidity (Other variables constant)")
    plt.grid()
    plt.show()

elif var == "blast_temperature":
    temperature_range = np.linspace(800, 1200, 100)
    df_plot = pd.DataFrame({
        "sinter_pct": [sinter_pct_fixed] * len(temperature_range),
        "pellet_pct": [pellet_pct_fixed] * len(temperature_range),
        "o2_enrichment": [o2_enrichment_fixed] * len(temperature_range),
        "carbon_rate": [carbon_rate_fixed] * len(temperature_range),
        "wind_volume": [wind_volume_fixed] * len(temperature_range),
        "blast_humidity": [blast_humidity_fixed] * len(temperature_range),
        "blast_temperature": temperature_range,
        "basicity": [basicity_fixed] * len(temperature_range),
        "sinter_pellet_ratio": [sinter_pellet_ratio_fixed] * len(temperature_range)
    })
    preds = rf_model.predict(df_plot)[:, 0]
    plt.plot(temperature_range, preds, color='magenta', linewidth=2)
    plt.xlabel("Blast Temperature (°C)")
    plt.ylabel("Productivity")
    plt.title("Productivity vs Blast Temperature (Other variables constant)")
    plt.grid()
    plt.show()

elif var == "basicity":
    basicity_range = np.linspace(0.5, 2.5, 100)
    df_plot = pd.DataFrame({
        "sinter_pct": [sinter_pct_fixed] * len(basicity_range),
        "pellet_pct": [pellet_pct_fixed] * len(basicity_range),
        "o2_enrichment": [o2_enrichment_fixed] * len(basicity_range),
        "carbon_rate": [carbon_rate_fixed] * len(basicity_range),
        "wind_volume": [wind_volume_fixed] * len(basicity_range),
        "blast_humidity": [blast_humidity_fixed] * len(basicity_range),
        "blast_temperature": [blast_temperature_fixed] * len(basicity_range),
        "basicity": basicity_range,
        "sinter_pellet_ratio": [sinter_pellet_ratio_fixed] * len(basicity_range)
    })
    preds = rf_model.predict(df_plot)[:, 0]
    plt.plot(basicity_range, preds, color='brown', linewidth=2)
    plt.xlabel("Basicity")
    plt.ylabel("Productivity")
    plt.title("Productivity vs Basicity (Other variables constant)")
    plt.grid()
    plt.show()

elif var == "sinter_pellet_ratio":
    sinter_pellet_ratio_range = np.linspace(0.1, 0.4, 100)
    df_plot = pd.DataFrame({
        "sinter_pct": [sinter_pct_fixed] * len(sinter_pellet_ratio_range),
        "pellet_pct": [pellet_pct_fixed] * len(sinter_pellet_ratio_range),
        "o2_enrichment": [o2_enrichment_fixed] * len(sinter_pellet_ratio_range),
        "carbon_rate": [carbon_rate_fixed] * len(sinter_pellet_ratio_range),
        "wind_volume": [wind_volume_fixed] * len(sinter_pellet_ratio_range),
        "blast_humidity": [blast_humidity_fixed] * len(sinter_pellet_ratio_range),
        "blast_temperature": [blast_temperature_fixed] * len(sinter_pellet_ratio_range),
        "basicity": [basicity_fixed] * len(sinter_pellet_ratio_range),
        "sinter_pellet_ratio": sinter_pellet_ratio_range
    })
    preds = rf_model.predict(df_plot)[:, 0]
    plt.plot(sinter_pellet_ratio_range, preds, color='green', linewidth=2)
    plt.xlabel("Sinter-Pellet Ratio")
    plt.ylabel("Productivity")
    plt.title("Productivity vs Sinter-Pellet Ratio (Other variables constant)")
    plt.grid()
    plt.show()

else:
    print("Invalid variable. Please choose from the listed options.")   