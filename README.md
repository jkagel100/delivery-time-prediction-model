[README.md](https://github.com/user-attachments/files/30621279/README.md)

# Delivery Time Prediction

Predicting parcel delivery time (Estimated Delivery Date) from e-commerce logistics data. The project cleans a messy shipments dataset, explores it for patterns and anomalies, engineers features, and compares several models, selecting the one that minimizes the operational cost of a wrong prediction rather than raw accuracy alone.

## Problem

Given a parcel's attributes at ship time (service level, carrier, origin/destination, package dimensions, ship date), predict how long delivery will take. A good estimate powers two decisions: what date to quote the customer, and which in-flight orders to flag as at risk of breaching their SLA. The key wrinkle is that a late delivery is far more costly than an early one, so the modeling weights under-prediction more heavily.

## Approach

The notebook (`Delivery_Time_Prediction_Model.ipynb`) runs end to end:

1. **Load and explore** the raw parcel data.  
2. **Clean** the data: recompute the delivery-time target directly from timestamps (the provided `delivery_days` column was unreliable), parse address JSON, standardize postal codes, drop a fully-null column, and impute missing package dimensions with a missingness flag.  
3. **Anomaly analysis** across service level, state, and carrier, including a root-cause dive into an overnight-delivery anomaly in Nevada.  
4. **Carrier performance**: reliability metrics per carrier (mean, median, std, breach rate).  
5. **Temporal patterns**: day-of-week and monthly seasonality.  
6. **Geographic analysis**: state-to-state routes and a haversine distance feature.  
7. **Feature engineering**: correlation and mutual-information analysis, geographic flags, and interaction terms.  
8. **Modeling**: leakage-safe feature selection, a time-ordered split, and a model comparison scored on both regression error and SLA-breach classification.

## Modeling details

- **Target:** delivery time in hours, recomputed from timestamps.  
- **Validation:** rolling-origin `TimeSeriesSplit` instead of random K-fold, since production only ever has the past to predict the future.  
- **Models compared:** Linear Regression baseline, XGBoost, LightGBM, plus quantile (q=0.75) versions of the two tree models.  
- **Cost-aware objective:** with late deliveries penalized 3x vs. early, the loss-minimizing prediction is the 0.75 quantile, so the quantile models target the optimal operating point for this cost structure.  
- **Evaluation:** MAE, RMSE, a mean asymmetric business cost, and SLA-breach classification metrics (accuracy, precision, recall, F1).

## Result

Plain XGBoost and LightGBM are most accurate on average (\~24 hour MAE), but the quantile versions win operationally: lower business cost, fewer late predictions, and \~97% of real SLA breaches caught. **LightGBM (q=0.75)** is the selected model, with the lowest asymmetric cost and highest breach recall/F1, trading roughly 1.5 hours of MAE to stop promising deliveries that arrive late.

Caveats: with a strict SLA and no grace period, \~75% of orders count as late, which flatters recall; and the quantile models catch more late orders at the cost of more false alarms.

## Running it

pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm

jupyter notebook Delivery\_Time\_Prediction\_Model.ipynb

Run the cells top to bottom.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, matplotlib, seaborn  
