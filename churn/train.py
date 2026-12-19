"""Train/validation/test separation, CV selection, threshold chosen only on validation."""
import argparse, hashlib, json, os, platform
from pathlib import Path
from datetime import datetime, timezone
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score, recall_score,
 f1_score, fbeta_score, confusion_matrix, brier_score_loss, accuracy_score)
from churn.data import load, DEFAULT
from churn.schema import NUMERIC, CATEGORICAL
from churn.drift import build_reference

def preprocessor():
    return ColumnTransformer([
        ("numeric",Pipeline([("missing",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUMERIC),
        ("categorical",Pipeline([("missing",SimpleImputer(strategy="most_frequent")),
         ("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),CATEGORICAL)
    ])

def pipeline(model):
    return Pipeline([("preprocess",preprocessor()),("classifier",model)])

def metrics(y,p,threshold):
    pred=(p>=threshold).astype(int)
    return {"roc_auc":float(roc_auc_score(y,p)), "average_precision":float(average_precision_score(y,p)),
      "precision":float(precision_score(y,pred,zero_division=0)), "recall":float(recall_score(y,pred,zero_division=0)),
      "f1":float(f1_score(y,pred,zero_division=0)), "f2":float(fbeta_score(y,pred,beta=2,zero_division=0)),
      "accuracy":float(accuracy_score(y,pred)), "brier":float(brier_score_loss(y,p)),
      "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def train(path,out,seed=42,trials=12,tracking_uri=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    X,y=load(path)
    xdev,xtest,ydev,ytest=train_test_split(X,y,test_size=.20,stratify=y,random_state=seed)
    xtrain,xval,ytrain,yval=train_test_split(xdev,ydev,test_size=.25,stratify=ydev,random_state=seed)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
    models={
      "logistic_regression":LogisticRegression(max_iter=1000,random_state=seed),
      "random_forest":RandomForestClassifier(n_estimators=200,min_samples_leaf=5,n_jobs=2,random_state=seed),
      "hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=150,random_state=seed)}
    def score(model):
        return float(cross_val_score(pipeline(model),xtrain,ytrain,cv=cv,scoring="average_precision",n_jobs=1).mean())
    scores={name:score(model) for name,model in models.items()}
    optimization={"status":"disabled" if not trials else "not_available"}
    if trials:
        try:
            import optuna
            from xgboost import XGBClassifier
        except ImportError:
            print("Optional XGBoost/Optuna unavailable; training sklearn candidates.")
        else:
            def objective(t):
                params=dict(n_estimators=t.suggest_int("n_estimators",80,300),max_depth=t.suggest_int("max_depth",2,6),
                    learning_rate=t.suggest_float("learning_rate",.015,.15,log=True),subsample=t.suggest_float("subsample",.7,1),
                    colsample_bytree=t.suggest_float("colsample_bytree",.65,1),reg_lambda=t.suggest_float("reg_lambda",.1,10,log=True))
                return score(XGBClassifier(**params,random_state=seed,n_jobs=2,eval_metric="logloss"))
            study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(objective,n_trials=trials)
            models["xgboost"]=XGBClassifier(**study.best_params,random_state=seed,n_jobs=2,eval_metric="logloss")
            scores["xgboost"]=float(study.best_value)
            optimization={"status":"completed","trials":trials,"best_parameters":study.best_params}
    best=max(scores,key=scores.get)
    model=pipeline(models[best]).fit(xtrain,ytrain)
    val_p=model.predict_proba(xval)[:,1]
    threshold=float(max(np.linspace(.05,.95,181),key=lambda t:fbeta_score(yval,val_p>=t,beta=2,zero_division=0)))
    test_p=model.predict_proba(xtest)[:,1]
    digest=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    version=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+digest[:8]
    report={"model_version":version,"selected_model":best,"threshold":threshold,"selection_metric":"mean five-fold PR-AUC",
      "threshold_objective":"validation F2","cv_average_precision":scores,"validation":metrics(yval,val_p,threshold),
      "test":metrics(ytest,test_p,threshold),"test_default_threshold":metrics(ytest,test_p,.5),
      "rows":{"train":len(xtrain),"validation":len(xval),"test":len(xtest)},"positive_rate":float(y.mean()),
      "dataset_sha256":digest,"seed":seed,"optimization":optimization,"python":platform.python_version(),"sklearn":sklearn.__version__}
    # Cohort diagnostics are descriptive; this is not a fairness certification.
    report["cohort_recall"]={}
    for feature in ["gender","SeniorCitizen","Contract"]:
        report["cohort_recall"][feature]={}
        for v in xtest[feature].unique():
            mask=(xtest[feature]==v).to_numpy()
            report["cohort_recall"][feature][str(v)]={"n":int(mask.sum()),"positive_n":int(ytest.to_numpy()[mask].sum()),
                 "recall":float(recall_score(ytest.to_numpy()[mask],test_p[mask]>=threshold,zero_division=0))}
    joblib.dump({"model":model,"threshold":threshold,"version":version},out/"model.joblib")
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    (out/"reference.json").write_text(json.dumps(build_reference(xtrain),indent=2))
    if tracking_uri:
        from churn.registry import publish
        publish(out,tracking_uri)
    print(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=DEFAULT);p.add_argument("--out",type=Path,default=Path("artifacts"))
    p.add_argument("--seed",type=int,default=42);p.add_argument("--trials",type=int,default=12)
    p.add_argument("--tracking-uri",default=os.getenv("MLFLOW_TRACKING_URI"))
    a=p.parse_args();train(a.data,a.out,a.seed,a.trials,a.tracking_uri)
