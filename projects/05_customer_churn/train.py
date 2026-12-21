"""Churn classification with mixed features and class-imbalance handling."""
import numpy as np,pandas as pd
from joblib import dump
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,roc_auc_score,average_precision_score,confusion_matrix
rng=np.random.default_rng(123); n=2500
df=pd.DataFrame({"tenure":rng.integers(1,73,n),"monthly_fee":rng.normal(45,15,n).clip(10,120),
"tickets":rng.poisson(1.3,n),"late_payments":rng.poisson(.7,n),
"contract":rng.choice(["monthly","annual","two_year"],n,p=[.55,.3,.15]),
"payment":rng.choice(["card","bank","wallet"],n),"internet":rng.choice(["fiber","dsl","mobile"],n)})
logit=-2.1-.025*df.tenure+.45*df.tickets+.55*df.late_payments+.018*df.monthly_fee+df.contract.map({"monthly":1.,"annual":-.4,"two_year":-.9})
df["churn"]=rng.binomial(1,1/(1+np.exp(-logit)))
X,y=df.drop(columns="churn"),df.churn; num=X.select_dtypes(include="number").columns.tolist(); cat=X.select_dtypes(exclude="number").columns.tolist()
prep=ColumnTransformer([("num",Pipeline([("impute",SimpleImputer()),("scale",StandardScaler())]),num),
("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat)])
Xt,Xs,yt,ys=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
models={"baseline":DummyClassifier(strategy="prior"),"logistic":LogisticRegression(max_iter=2000,class_weight="balanced"),
"forest":RandomForestClassifier(n_estimators=350,min_samples_leaf=3,class_weight="balanced",random_state=42,n_jobs=-1)}
cv=StratifiedKFold(5,shuffle=True,random_state=42); best=None; best_ap=-1
for name,est in models.items():
 p=Pipeline([("prep",prep),("model",est)])
 s=cross_validate(p,Xt,yt,cv=cv,scoring=["roc_auc","average_precision","f1"])
 p.fit(Xt,yt); prob=p.predict_proba(Xs)[:,1]; ap=average_precision_score(ys,prob)
 print(name,"CV AUC",s["test_roc_auc"].mean(),"CV AP",s["test_average_precision"].mean(),"test AP",ap)
 if name!="baseline" and ap>best_ap: best,best_ap=p,ap
pred=best.predict(Xs); print("ROC-AUC",roc_auc_score(ys,best.predict_proba(Xs)[:,1]),"AP",best_ap)
print(confusion_matrix(ys,pred)); print(classification_report(ys,pred,zero_division=0))
dump(best,"customer_churn_pipeline.joblib")
