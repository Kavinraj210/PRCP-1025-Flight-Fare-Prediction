# ✈️ Flight Fare Prediction (PRCP-1025)

Predict Indian domestic flight ticket prices from airline, route, date, times, duration and stops — plus a full data-analysis report, model comparison and challenges report, all in one notebook.

## Results
| Model | CV R² | Test R² | Test MAE (₹) | Test MAPE |
|---|---|---|---|---|
| Linear Regression (baseline) | 0.760 | 0.732 | 1,439 | 16.6 % |
| Extra Trees | 0.899 | 0.908 | 575 | 6.4 % |
| XGBoost (tuned) | 0.905 | 0.903 | 767 | 8.5 % |
| **LightGBM (tuned) — selected** | **0.904** | **0.912** | **599** | **6.6 %** |

80 % of test predictions are within ±10 % of the true fare (94 % within ±20 %). Time-based validation (train on earlier dates, test on later): MAE ₹614.

## Repository structure
```
├── Flight_Fare_Prediction.ipynb   # Task 1 analysis, Task 2 model, comparison & challenges reports
├── data/Flight_Fare.xlsx          # dataset (10,683 rows)
├── models/flight_fare_model.joblib# trained pipeline (log-target + one-hot + LightGBM)
├── src/predict.py                 # standalone scoring script / function
├── reports/project_analysis.md    # project analysis / context summary
├── requirements.txt
└── .gitignore
```

## Quick start
```bash
git clone <your-repo-url> && cd flight-fare-prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Flight_Fare_Prediction.ipynb            # run all cells (first run takes a few minutes)
python src/predict.py                                    # score an example flight
```

## Predict from Python
```python
from src.predict import predict_fare

flight = {"Airline": "IndiGo", "Date_of_Journey": "18/05/2019", "Source": "Delhi", "Destination": "Cochin",
          "Route": "DEL → BOM → COK", "Dep_Time": "09:25", "Arrival_Time": "04:25 19 May",
          "Duration": "19h", "Total_Stops": "1 stop", "Additional_Info": "No info"}
print(predict_fare(flight))
```

## Method in brief
- **Cleaning:** 220 duplicates and 1 missing row removed *before* splitting; labels normalised; dates, times and durations parsed.
- **Features:** date parts, departure/arrival hour and period, duration in minutes, ordinal stops, route.
- **Modelling:** 12 models, identical 5-fold CV, log-price target, all preprocessing inside a `Pipeline` (no leakage); XGBoost/LightGBM tuned with randomised search; final model picked on CV only.
- **Checks:** error by price band and airline, permutation importance, feature-set ablation, time-based validation.

## Limitations
No booking-date information (cannot model price vs. days-to-departure); only 5 city pairs and Mar–Jun 2019; no holiday or seat-availability data. Not suitable for other routes or far-future dates without retraining.

See [`reports/project_analysis.md`](reports/project_analysis.md) for the project summary.
