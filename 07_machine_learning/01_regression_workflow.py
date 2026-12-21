"""Leakage-safe regression: baseline, cross-validation, metrics, model persistence."""
import numpy as np
from joblib import dump
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split,cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
X,y=load_diabetes(return_X_y=True,as_frame=True)
Xt,Xs,yt,ys=train_test_split(X,y,test_size=.2,random_state=42)
models={"dummy":DummyRegressor(),"linear":Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",LinearRegression())]),
"forest":Pipeline([("impute",SimpleImputer()),("model",RandomForestRegressor(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1))])}
for name,m in models.items():
 cv=cross_validate(m,Xt,yt,cv=5,scoring={"mae":"neg_mean_absolute_error","r2":"r2"})
 m.fit(Xt,yt); p=m.predict(Xs)
 print(name,"CV MAE",-cv["test_mae"].mean(),"MAE",mean_absolute_error(ys,p),
       "RMSE",np.sqrt(mean_squared_error(ys,p)),"R2",r2_score(ys,p))
dump(models["forest"].fit(Xt,yt),"diabetes_regression_pipeline.joblib")
