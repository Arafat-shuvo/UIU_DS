"""Chronological sales forecasting with lag and shifted rolling features."""
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error
rng=np.random.default_rng(42); dates=pd.date_range("2023-01-01",periods=1080,freq="D"); t=np.arange(len(dates))
sales=200+.08*t+15*np.sin(2*np.pi*t/7)+25*np.sin(2*np.pi*t/365.25)+rng.normal(0,8,len(t))
df=pd.DataFrame({"sales":sales},index=dates)
for lag in [1,7,14,28]: df[f"lag_{lag}"]=df.sales.shift(lag)
df["roll7"]=df.sales.shift(1).rolling(7).mean(); df["weekday"]=df.index.dayofweek; df["month"]=df.index.month
data=df.dropna(); cut=int(len(data)*.8); train,test=data.iloc[:cut],data.iloc[cut:]
features=[c for c in data if c!="sales"]
m=RandomForestRegressor(n_estimators=300,min_samples_leaf=3,random_state=42,n_jobs=-1).fit(train[features],train.sales)
pred=m.predict(test[features]); print("Naive MAE",mean_absolute_error(test.sales,test.lag_7))
print("Model MAE",mean_absolute_error(test.sales,pred),"RMSE",np.sqrt(mean_squared_error(test.sales,pred)))
out=test[["sales"]].copy(); out["forecast"]=pred; out.to_csv("sales_forecast_results.csv")
