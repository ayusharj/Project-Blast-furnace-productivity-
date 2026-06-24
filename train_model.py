import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load dataset
df = pd.read_csv("dataset/blast_furnace_extended.csv")

# Features and target
X = df[[
    "sinter_pct",
    "pellet_pct",
    "o2_enrichment",
    "carbon_rate",
    "wind_volume",
    "blast_humidity",
    "blast_temperature",
    "basicity",
    "sinter_pellet_ratio"
]]

y = df[["productivity", "slag"]]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Random Forest Models
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=6,
    random_state=42
)

# Train model
rf_model.fit(X_train, y_train)

# Predictions
y_pred = rf_model.predict(X_test)

# Evaluation
r2 = r2_score(y_test["productivity"], y_pred[:, 0])
rmse = np.sqrt(mean_squared_error(y_test["productivity"], y_pred[:, 0]))

print("RF R² score:", -r2)
print("RF RMSE:", rmse)

# Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(importance)

# Save model (NO SCALER NEEDED)
joblib.dump(rf_model, "models/blast_furnace_model.pkl")