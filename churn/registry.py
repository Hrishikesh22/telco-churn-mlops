"""Publish a trusted trained bundle and its evaluation into MLflow model registry."""
import argparse,json
from pathlib import Path
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from churn.schema import EXAMPLE

def publish(directory,uri):
    directory=Path(directory)
    bundle=joblib.load(directory/"model.joblib")
    report=json.loads((directory/"metrics.json").read_text())
    if bundle["version"] != report["model_version"]:
        raise ValueError("Bundle/report mismatch")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("telco-churn")
    sample=pd.DataFrame([EXAMPLE])
    with mlflow.start_run(run_name=report["model_version"]) as run:
        mlflow.log_params({"model":report["selected_model"],"threshold":bundle["threshold"],
                           "seed":report["seed"],"dataset_sha256":report["dataset_sha256"]})
        mlflow.log_metrics({f"test_{k}":v for k,v in report["test"].items() if isinstance(v,(float,int))})
        mlflow.log_metrics({f"cv_{k}":v for k,v in report["cv_average_precision"].items()})
        for filename in ("model.joblib","metrics.json","reference.json"):
            mlflow.log_artifact(str(directory/filename),artifact_path="bundle")
        info=mlflow.sklearn.log_model(bundle["model"],name="model",serialization_format="cloudpickle",registered_model_name="telco-churn",
             signature=infer_signature(sample,bundle["model"].predict_proba(sample)),
             input_example=sample,pyfunc_predict_fn="predict_proba",
             pip_requirements=["scikit-learn=="+report["sklearn"],"pandas=="+pd.__version__,"xgboost=="+__import__("xgboost").__version__])
        result={"run_id":run.info.run_id,"registered_model":"telco-churn",
                "model_uri":info.model_uri,"registered_version":info.registered_model_version}
        print(json.dumps(result,indent=2))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--artifacts",default="artifacts");p.add_argument("--tracking-uri",required=True)
    a=p.parse_args();publish(a.artifacts,a.tracking_uri)
