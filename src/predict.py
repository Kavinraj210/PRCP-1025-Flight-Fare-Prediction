"""Score flights with the saved model.

Usage:
    python src/predict.py                      # runs a built-in example
    from src.predict import predict_fare       # use inside Python
Input uses the ORIGINAL raw column names/format of Flight_Fare.xlsx.
"""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "flight_fare_model.joblib"
STOPS_MAP = {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4}


def _to_minutes(s):
    h = re.search(r"(\d+)\s*h", s)
    m = re.search(r"(\d+)\s*m", s)
    return (int(h.group(1)) if h else 0) * 60 + (int(m.group(1)) if m else 0)


def engineer_features(d):
    """Same feature engineering as the notebook (kept identical to avoid train/serve skew)."""
    d = d.copy()
    d["Source"] = d["Source"].replace({"Banglore": "Bengaluru"})
    d["Destination"] = d["Destination"].replace({"Banglore": "Bengaluru", "New Delhi": "Delhi"})
    d["Additional_Info"] = d["Additional_Info"].astype(str).str.strip().replace({"No Info": "No info"})

    jd = pd.to_datetime(d["Date_of_Journey"], format="%d/%m/%Y")
    d["Journey_Day"], d["Journey_Month"] = jd.dt.day, jd.dt.month
    d["Journey_Weekday"], d["Journey_DayOfYear"] = jd.dt.dayofweek, jd.dt.dayofyear
    d["Is_Weekend"] = (jd.dt.dayofweek >= 5).astype(int)

    dep = d["Dep_Time"].astype(str).str.split().str[0]
    arr = d["Arrival_Time"].astype(str).str.split().str[0]
    d["Dep_Hour"], d["Dep_Min"] = dep.str[:2].astype(int), dep.str[3:5].astype(int)
    d["Arr_Hour"], d["Arr_Min"] = arr.str[:2].astype(int), arr.str[3:5].astype(int)
    bins, labels = [-1, 5, 11, 17, 23], ["Night", "Morning", "Afternoon", "Evening"]
    d["Dep_Period"] = pd.cut(d["Dep_Hour"], bins, labels=labels).astype(str)
    d["Arr_Period"] = pd.cut(d["Arr_Hour"], bins, labels=labels).astype(str)

    d["Duration_Min"] = d["Duration"].astype(str).apply(_to_minutes)
    d["Total_Stops"] = d["Total_Stops"].map(STOPS_MAP)
    return d


def predict_fare(flights, path=MODEL_PATH):
    """flights: dict or list of dicts -> numpy array of predicted fares (INR)."""
    art = joblib.load(path)
    d = pd.DataFrame([flights] if isinstance(flights, dict) else flights)
    return np.round(art["model"].predict(engineer_features(d)[art["features"]]), 0)


if __name__ == "__main__":
    example = {
        "Airline": "Jet Airways", "Date_of_Journey": "18/05/2019", "Source": "Delhi", "Destination": "Cochin",
        "Route": "DEL → BOM → COK", "Dep_Time": "09:25", "Arrival_Time": "04:25 19 May", "Duration": "19h",
        "Total_Stops": "1 stop", "Additional_Info": "In-flight meal not included",
    }
    print(f"Predicted fare: Rs {predict_fare(example)[0]:,.0f}")
