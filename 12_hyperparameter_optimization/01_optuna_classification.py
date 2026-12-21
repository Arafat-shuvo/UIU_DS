"""Optuna tuning with stratified CV; install optuna separately if needed."""
import optuna
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X,y=load_breast_cancer(return_X_y=True,as_frame=True)
cv=StratifiedKFold(5,shuffle=True,random_state=42)
def objective(trial):
    c=trial.suggest_float("C",1e-3,100,log=True)
    class_weight=trial.suggest_categorical("class_weight",[None,"balanced"])
    model=Pipeline([("impute",SimpleImputer()),("scale",StandardScaler()),
                    ("clf",LogisticRegression(C=c,class_weight=class_weight,max_iter=3000))])
    return cross_val_score(model,X,y,cv=cv,scoring="roc_auc",n_jobs=-1).mean()
study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective,n_trials=40)
print("Best CV ROC-AUC:",study.best_value)
print("Best hyperparameters:",study.best_params)
