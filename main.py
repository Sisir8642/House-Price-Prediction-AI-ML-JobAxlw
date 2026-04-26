import joblib
import pandas as pd

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

data = pd.DataFrame([[
    3000, 3, 2, 2, 1,
    1, 0, 1, 0, 1,
    1, 2
]], columns=columns)

data_scaled = scaler.transform(data)
prediction = model.predict(data_scaled)

print("Predicted Price:", prediction)