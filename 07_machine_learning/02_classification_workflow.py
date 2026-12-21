"""Stratified classification, pipelines, cross-validation, and probability metrics."""
from joblib import dump
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report,confusion_matrix,roc_auc_score,average_precision_score
d=load_breast_cancer(as_frame=True); X,y=d.data,d.target
Xt,Xs,yt,ys=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
models={"dummy":DummyClassifier(strategy="prior"),"logistic":LogisticRegression(max_iter=3000,class_weight="balanced"),
"forest":RandomForestClassifier(n_estimators=400,class_weight="balanced",min_samples_leaf=2,random_state=42,n_jobs=-1)}
cv=StratifiedKFold(5,shuffle=True,random_state=42)
for name,est in models.items():
 p=Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",est)])
 s=cross_validate(p,Xt,yt,cv=cv,scoring=["accuracy","f1","roc_auc","average_precision"])
 print(name,{m:round(s["test_"+m].mean(),4) for m in ["accuracy","f1","roc_auc","average_precision"]})
model=Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",LogisticRegression(max_iter=3000,class_weight="balanced"))]).fit(Xt,yt)
pred,prob=model.predict(Xs),model.predict_proba(Xs)[:,1]
print("Target mapping:",dict(enumerate(d.target_names)))
print(confusion_matrix(ys,pred)); print(classification_report(ys,pred,target_names=d.target_names))
print("ROC-AUC",roc_auc_score(ys,prob),"Average precision",average_precision_score(ys,prob))
dump(model,"medical_classification_pipeline.joblib")
