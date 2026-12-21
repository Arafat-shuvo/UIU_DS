"""End-to-end student performance regression using synthetic data."""
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split,cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from joblib import dump
rng=np.random.default_rng(42); n=1200
df=pd.DataFrame({"study_hours":rng.gamma(3,1.5,n).clip(0,15),"attendance":rng.uniform(.45,1,n),
"assignment_completion":rng.uniform(.3,1,n),"previous_score":rng.normal(68,12,n).clip(20,100),
"sleep_hours":rng.normal(7,1.2,n).clip(3,10),"department":rng.choice(["CSE","EEE","BBA","Economics"],n)})
effect=df.department.map({"CSE":2,"EEE":1,"BBA":0,"Economics":-1})
df["final_score"]=(15+1.6*df.study_hours+18*df.attendance+12*df.assignment_completion+.32*df.previous_score+1.1*df.sleep_hours+effect+rng.normal(0,6,n)).clip(0,100)
X,y=df.drop(columns="final_score"),df.final_score
num=X.select_dtypes(include="number").columns.tolist(); cat=X.select_dtypes(exclude="number").columns.tolist()
prep=ColumnTransformer([("num",Pipeline([("impute",SimpleImputer()),("scale",StandardScaler())]),num),
("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat)])
Xt,Xs,yt,ys=train_test_split(X,y,test_size=.2,random_state=42)
models={"baseline":DummyRegressor(),"ridge":Ridge(alpha=2),"forest":RandomForestRegressor(n_estimators=300,min_samples_leaf=3,random_state=42,n_jobs=-1)}
best=None; best_rmse=float("inf")
for name,est in models.items():
 pipe=Pipeline([("prep",prep),("model",est)])
 cv=cross_validate(pipe,Xt,yt,cv=5,scoring="neg_root_mean_squared_error",n_jobs=-1)
 pipe.fit(Xt,yt); pred=pipe.predict(Xs); rmse=np.sqrt(mean_squared_error(ys,pred))
 print(name,"CV RMSE",-cv["test_score"].mean(),"MAE",mean_absolute_error(ys,pred),"RMSE",rmse,"R2",r2_score(ys,pred))
 if name!="baseline" and rmse<best_rmse: best,best_rmse=pipe,rmse
dump(best,"student_performance_pipeline.joblib"); print("Example prediction",best.predict(Xs.iloc[[0]])[0])
