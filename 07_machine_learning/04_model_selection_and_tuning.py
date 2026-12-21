"""Randomized search over a pipeline; transforms are fitted inside each fold."""
from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split,StratifiedKFold,RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
X,y=load_breast_cancer(return_X_y=True,as_frame=True)
Xt,Xs,yt,ys=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
pipe=Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),("model",LogisticRegression(max_iter=4000))])
search=RandomizedSearchCV(pipe,{"model__C":loguniform(1e-3,1e2),"model__class_weight":[None,"balanced"]},
 n_iter=30,scoring="roc_auc",cv=StratifiedKFold(5,shuffle=True,random_state=42),random_state=42,n_jobs=-1)
search.fit(Xt,yt)
print("Best params",search.best_params_,"CV ROC-AUC",search.best_score_,"Test ROC-AUC",search.score(Xs,ys))
