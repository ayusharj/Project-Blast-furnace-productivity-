from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib

app = Flask(__name__)
CORS(app)

model = joblib.load("models/blast_furnace_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    coke = data["coke"]
    air = data["air"]
    ore_grade = data["ore_grade"]
    ore_mass = data["ore_mass"]

    input_df = pd.DataFrame({
        "Coke_rate": [coke],
        "Air_blast": [air],
        "Ore_grade": [ore_grade],
        "Ore_mass": [ore_mass]
    })

    productivity = model.predict(input_df)[0]

    # Slag & gas
    slag = ore_mass * (1 - ore_grade/100) + 0.1 * coke
    gas = 0.79 * air + 1.8 * coke

    return jsonify({
        "productivity": round(productivity, 6),
        "slag": round(slag, 2),
        "gas": round(gas, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)