"""Permutation importance on held-out data; not a causal explanation."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
X,y=load_breast_cancer(return_X_y=True,as_frame=True)
Xt,Xs,yt,ys=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
m=Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",LogisticRegression(max_iter=3000))]).fit(Xt,yt)
print("Test ROC-AUC",roc_auc_score(ys,m.predict_proba(Xs)[:,1]))
r=permutation_importance(m,Xs,ys,scoring="roc_auc",n_repeats=20,random_state=42,n_jobs=-1)
out=pd.DataFrame({"feature":X.columns,"importance_mean":r.importances_mean,"importance_std":r.importances_std}).sort_values("importance_mean",ascending=False)
print(out.head(15).to_string(index=False)); out.to_csv("permutation_importance.csv",index=False)
