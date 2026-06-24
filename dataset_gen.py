# from turtle import pd
# import joblib
# import numpy as np
# import pandas as pd

# n = 500

# model=joblib.load("models/blast_furnace_model.pkl")

# carbon_rate = np.random.uniform(300, 500, n)
# wind_volume = np.random.uniform(1000, 1500, n)
# sinter_grade = np.random.uniform(60, 70, n)
# pellet_grade = np.random.uniform(60, 70, n)
# o2_enrichment = np.random.uniform(0, 5, n)
# blast_humidity = np.random.uniform(0, 10, n)
# blast_temperature = np.random.uniform(800, 1200, n)

# input_data = pd.DataFrame({
#     "carbon_rate": carbon_rate,
#     "wind_Volume": wind_volume,
#     "sinter_grade": sinter_grade,
#     "pellet_grade": pellet_grade,
#     "o2_enrichment": o2_enrichment,
#     "blast_humidity": blast_humidity,
#     "blast_temperature": blast_temperature
# })

# productivity = model.predict(input_data)[0]
# slag = model.predict(input_data)[1]


# df = pd.DataFrame({
#     "carbon_rate": carbon_rate,
#     "wind_Volume": wind_volume,
#     "sinter_grade": sinter_grade,
#     "pellet_grade": pellet_grade,
#     "o2_enrichment": o2_enrichment,
#     "blast_humidity": blast_humidity,
#     "blast_temperature": blast_temperature,
#     "productivity": productivity,
#     "slag": slag
# })

# df.to_csv("dataset/blast_furnace_dataset.csv", index=False)


import pandas as pd
import numpy as np

# Load your real dataset
df = pd.read_csv("dataset/blast_furnace_real_data.csv")

n_new = 200

# Function to generate new data based on real distribution
def generate_column(col):
    return np.random.normal(df[col].mean(), df[col].std(), n_new)

# Generate new data
new_data = pd.DataFrame({
    "sinter_pct": generate_column("sinter_pct"),
    "pellet_pct": generate_column("pellet_pct"),
    "o2_enrichment": generate_column("o2_enrichment"),
    "carbon_rate": generate_column("carbon_rate"),
    "wind_volume": generate_column("wind_volume"),
    "blast_humidity": generate_column("blast_humidity"),
    "blast_temperature": generate_column("blast_temperature"),
    "slag": generate_column("slag"),
    "basicity": generate_column("basicity"),
    "sinter_pellet_ratio": generate_column("sinter_pellet_ratio"),
    "productivity": generate_column("productivity")
})

# -----------------------------
# OPTIONAL: CLIP TO REALISTIC LIMITS
# -----------------------------

new_data["sinter_pct"] = new_data["sinter_pct"].clip(50, 100)
new_data["pellet_pct"] = 100 - new_data["sinter_pct"]

new_data["carbon_rate"] = new_data["carbon_rate"].clip(300, 520)
new_data["wind_volume"] = new_data["wind_volume"].clip(50, 500)
new_data["blast_temperature"] = new_data["blast_temperature"].clip(900, 1250)
new_data["basicity"] = new_data["basicity"].clip(1.0, 3.5)
new_data["productivity"] = new_data["productivity"].clip(0.8, 3.5)

# -----------------------------
# MERGE WITH ORIGINAL DATA
# -----------------------------

df_extended = pd.concat([df, new_data], ignore_index=True)

# Save
df_extended.to_csv("datablast_furnace_extended.csv", index=False)

print("New dataset created!")
print(df_extended.shape)