import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from churn.api import create_app
from churn.schema import EXAMPLE,Customer
from churn.drift import build_reference,report

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.delenv("CHURN_API_KEY",raising=False)
    with TestClient(create_app(database_url="sqlite:///"+str(tmp_path/"events.db"))) as c:
        yield c

def test_health_and_ui(client):
    assert client.get("/health").json()["status"]=="ok"
    assert "Telco Churn Intelligence" in client.get("/").text
    assert client.get("/api/schema").json()["example"]==EXAMPLE
    assert client.get("/api/model").json()["rows"]["test"]==1409

def test_prediction_feedback_and_monitor(client):
    r=client.post("/api/predict",json=EXAMPLE)
    assert r.status_code==200,r.text
    result=r.json()
    assert 0<=result["churn_probability"]<=1
    assert result["prediction"]==int(result["churn_probability"]>=result["threshold"])
    assert client.put("/api/feedback/"+result["prediction_id"],json={"actual_churn":1}).status_code==200
    data=client.get("/api/monitor").json()
    assert data["sample_count"]==1 and data["labeled_count"]==1
    assert data["drift"]["status"]=="insufficient_data"
    assert data["feedback_metrics"] is None

def test_missing_total_charges(client):
    r=client.post("/api/predict",json={**EXAMPLE,"TotalCharges":None})
    assert r.status_code==200,r.text

@pytest.mark.parametrize("change",[{"tenure":-1},{"Contract":"unknown"},{"MonthlyCharges":-0.01},{"customerID":"private"}])
def test_bad_input(client,change):
    assert client.post("/api/predict",json={**EXAMPLE,**change}).status_code==422

def test_unknown_feedback(client):
    assert client.put("/api/feedback/00000000-0000-0000-0000-000000000000",json={"actual_churn":0}).status_code==404

def test_optional_api_key(tmp_path,monkeypatch):
    monkeypatch.setenv("CHURN_API_KEY","test-key")
    with TestClient(create_app(database_url="sqlite:///"+str(tmp_path/"events.db"))) as c:
        assert c.get("/api/model").status_code==401
        assert c.get("/api/model",headers={"X-API-Key":"test-key"}).status_code==200

def test_drift_signal():
    base=pd.DataFrame([{**EXAMPLE,"tenure":i,"MonthlyCharges":20+i} for i in range(100)])
    ref=build_reference(base)
    assert report(base,ref)["features"][0]["psi"]==0
    shifted=base.copy();shifted["tenure"]=999
    rows=report(shifted,ref)["features"]
    assert rows[0]["feature"]=="tenure" and rows[0]["level"]=="high"

def test_holdout_metrics_consistency():
    m=json.loads(Path("artifacts/metrics.json").read_text())
    tn,fp=m["test"]["confusion_matrix"][0];fn,tp=m["test"]["confusion_matrix"][1]
    assert tn+fp+fn+tp==m["rows"]["test"]
    assert np.isclose(tp/(tp+fn),m["test"]["recall"])
    assert sum(m["rows"].values())==7043

def test_liveness(client):
    assert client.get("/live").json()["status"]=="ok"

def test_public_demo_requires_postgres(tmp_path,monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO","1")
    with pytest.raises(RuntimeError,match="PostgreSQL"):
        with TestClient(create_app(database_url="sqlite:///"+str(tmp_path/"events.db"))):
            pass
