import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

print("Loading Dataset...")

df = pd.read_csv("data/covtype.csv")

# Use first 10 numerical features
X = df.iloc[:, :10]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = IsolationForest(
    contamination=0.02,
    random_state=42
)

df["Anomaly"] = model.fit_predict(X_scaled)

joblib.dump(
    model,
    "models/isolation_forest.pkl"
)

df.to_csv(
    "models/anomaly_data.csv",
    index=False
)

print("Model Saved Successfully")