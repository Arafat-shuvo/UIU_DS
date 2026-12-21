"""Educational benchmark only; not for clinical use."""
import numpy as np
from joblib import dump
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,confusion_matrix,roc_auc_score,average_precision_score
d=load_breast_cancer(as_frame=True); X,y=d.data,d.target
print("Target mapping:",dict(enumerate(d.target_names)))
Xt,Xs,yt,ys=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
cv=StratifiedKFold(5,shuffle=True,random_state=42)
models={"dummy":DummyClassifier(strategy="prior"),"logistic":LogisticRegression(max_iter=3000,class_weight="balanced"),
"forest":RandomForestClassifier(n_estimators=400,min_samples_leaf=2,class_weight="balanced",random_state=42,n_jobs=-1)}
best=None; best_auc=-np.inf
for name,est in models.items():
 p=Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",est)])
 s=cross_validate(p,Xt,yt,cv=cv,scoring=["roc_auc","average_precision","f1"])
 p.fit(Xt,yt); prob=p.predict_proba(Xs)[:,1]; auc=roc_auc_score(ys,prob)
 print(name,"CV AUC",s["test_roc_auc"].mean(),"test AUC",auc)
 if name!="dummy" and auc>best_auc: best,best_auc=p,auc
pred=best.predict(Xs); tn,fp,fn,tp=confusion_matrix(ys,pred).ravel()
print(classification_report(ys,pred,target_names=d.target_names))
print("Sensitivity",tp/(tp+fn),"Specificity",tn/(tn+fp),"ROC-AUC",best_auc)
print("Average precision",average_precision_score(ys,best.predict_proba(Xs)[:,1]))
dump(best,"medical_diagnosis_pipeline.joblib")
