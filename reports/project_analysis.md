# Project Analysis / Context

**Problem.** Airfares change from day to day and are hard for travellers to anticipate. Using 10,683 Indian domestic flight records (Mar–Jun 2019; airline, route, date, times, duration, stops, extras, price), this project (1) analyses what drives fares and (2) builds a model that predicts a ticket's price from flight details, so travellers can compare itineraries and plan journeys.

**Approach.** Data audit and cleaning (220 duplicates and 1 missing row removed, labels normalised, text dates/times/durations parsed), then feature engineering and EDA backed by non-parametric tests with effect sizes. Twelve models (linear, KNN, tree, bagging and boosting families) were compared with identical 5-fold cross-validation on a log-price target, inside leak-proof scikit-learn pipelines; XGBoost and LightGBM were tuned with randomised search. The production model was chosen on cross-validation only, using a rule fixed in advance, and then confirmed once on a held-out test set.

**Key findings.** Fares are driven mainly by the itinerary (route, stops, duration, airline) and secondarily by the calendar (April is about half the price of March; Sundays are dearest). Departure hour on its own has almost no effect. Non-stop flights cost under half of one-stop flights, and low-cost carriers are roughly 55–65% cheaper than Jet Airways at the median.

**Result.** The tuned LightGBM reaches R² = 0.912, MAE ≈ ₹599 and MAPE 6.6% on unseen flights; 80% of predictions are within ±10% of the true fare (linear regression: MAE ₹1,439). A time-based check (train on earlier dates, test on later ones) gives MAE ₹614, so the result holds on later journeys within the same window.

**Limitations.** The data has no booking date, so it cannot show how a fare moves as departure approaches; it covers only five city pairs and four months, so it should not be used for other routes or far-future dates; holidays and seat availability are not captured. Next steps: add days-before-departure, tune the bagging models, and return a price range using quantile regression.

**Deliverables.** `Flight_Fare_Prediction.ipynb` (data analysis report, model comparison report, report on challenges, saved model), `models/flight_fare_model.joblib`, `src/predict.py`.
