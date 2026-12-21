# Daily Sales Forecasting

Synthetic daily sales with trend and seasonality. Use chronological holdout, lag features, shifted rolling statistics, seasonal naive baseline, Random Forest, MAE/RMSE, and forecast CSV/plot.

Run: python projects/04_sales_forecasting/train.py

No random split. Shifted rolling features prevent current target leakage. One-step results do not automatically represent multi-step production forecasts.
