"""Time-ordered sales forecasting with lagged predictors."""
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error
rng=np.random.default_rng(7); dates=pd.date_range("2022-01-01",periods=1200,freq="D"); t=np.arange(len(dates))
sales=500+.12*t+45*np.sin(2*np.pi*t/7)+70*np.sin(2*np.pi*t/365.25)+rng.normal(0,25,len(t))
df=pd.DataFrame({"sales":sales},index=dates)
for lag in [1,7,14,28]: df[f"lag_{lag}"]=df.sales.shift(lag)
df["roll7"]=df.sales.shift(1).rolling(7).mean(); df["weekday"]=df.index.dayofweek; df["month"]=df.index.month
data=df.dropna(); cut=int(.8*len(data)); train,test=data.iloc[:cut],data.iloc[cut:]
features=[c for c in data if c!="sales"]
m=RandomForestRegressor(n_estimators=400,min_samples_leaf=4,random_state=42,n_jobs=-1).fit(train[features],train.sales)
pred=m.predict(test[features]); naive=test.lag_7.to_numpy()
print("Naive MAE",mean_absolute_error(test.sales,naive),"Model MAE",mean_absolute_error(test.sales,pred),
 "Model RMSE",np.sqrt(mean_squared_error(test.sales,pred)))
out=pd.DataFrame({"actual":test.sales,"forecast":pred},index=test.index); out.to_csv("sales_forecast.csv")
plt.plot(out.index,out.actual,label="Actual"); plt.plot(out.index,out.forecast,label="Forecast")
plt.legend(); plt.tight_layout(); plt.savefig("sales_forecast.png",dpi=160)
