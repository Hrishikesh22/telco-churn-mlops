"""Local demo API. No real customer IDs or raw data are accepted."""
import json, os, time, uuid, secrets, threading
from collections import deque
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import joblib, pandas as pd, numpy as np
from fastapi import FastAPI, HTTPException, Request, Depends, Header
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict
from churn.schema import Customer, EXAMPLE
from churn.store import EventStore
from churn.drift import report
from churn.train import metrics

class Feedback(BaseModel):
    model_config=ConfigDict(extra="forbid")
    actual_churn: Literal[0,1]

def create_app(artifact_dir=None, database_url=None):
    directory=Path(artifact_dir or os.getenv("ARTIFACT_DIR","artifacts"))
    api_key=os.getenv("CHURN_API_KEY")
    public_demo=os.getenv("PUBLIC_DEMO","0")=="1"
    writes=deque()
    lock=threading.Lock()
    def throttle():
        # Single-worker best-effort limit; resets on process restart.
        if not public_demo: return
        now=time.monotonic()
        with lock:
            while writes and writes[0]<=now-60: writes.popleft()
            if len(writes)>=30:
                raise HTTPException(429,"Demo write limit reached. Try again in a minute.",headers={"Retry-After":"60"})
            writes.append(now)

    @asynccontextmanager
    async def lifespan(app):
        # Only load trusted local artifacts; joblib is not a safe untrusted file format.
        app.state.bundle=joblib.load(directory/"model.joblib")
        app.state.metrics=json.loads((directory/"metrics.json").read_text())
        app.state.reference=json.loads((directory/"reference.json").read_text())
        if app.state.bundle["version"] != app.state.metrics["model_version"]:
            raise RuntimeError("Artifact version mismatch")
        db=database_url or os.getenv("DATABASE_URL")
        if public_demo and (not db or not db.startswith(("postgresql://","postgres://"))):
            raise RuntimeError("PUBLIC_DEMO requires a PostgreSQL DATABASE_URL")
        app.state.store=EventStore(db)
        yield
    app=FastAPI(title="Telco Churn Intelligence",version="1.0",lifespan=lifespan)
    def authorize(x_api_key:str|None=Header(default=None)):
        if api_key and (not x_api_key or not secrets.compare_digest(x_api_key,api_key)):
            raise HTTPException(401,"Invalid API key")
    @app.get("/",include_in_schema=False)
    def dashboard():
        return FileResponse(Path(__file__).resolve().parents[1]/"web"/"index.html")
    @app.get("/live")
    def liveness(req:Request):
        # Avoid waking Neon for frequent platform health probes.
        return {"status":"ok","model_version":req.app.state.bundle["version"]}
    @app.get("/health")
    def health(req:Request):
        try:
            with req.app.state.store.connect() as c: c.execute("SELECT 1").fetchone()
        except Exception as exc:
            raise HTTPException(503,"Database unavailable") from exc
        return {"status":"ok","model_version":req.app.state.bundle["version"]}
    @app.get("/api/schema")
    def schema():
        return {"schema":Customer.model_json_schema(),"example":EXAMPLE,"authentication_required":bool(api_key)}
    @app.get("/api/model",dependencies=[Depends(authorize)])
    def model_report(req:Request):
        return req.app.state.metrics
    @app.post("/api/predict",dependencies=[Depends(authorize)])
    def predict(customer:Customer,req:Request):
        throttle()
        bundle=req.app.state.bundle; features=customer.model_dump()
        start=time.perf_counter()
        p=float(bundle["model"].predict_proba(pd.DataFrame([features]))[0,1])
        elapsed=(time.perf_counter()-start)*1000
        pred=int(p>=bundle["threshold"]); id=str(uuid.uuid4())
        req.app.state.store.add(id,bundle["version"],features,p,pred,elapsed)
        return {"prediction_id":id,"churn_probability":p,"prediction":pred,"threshold":bundle["threshold"],
                "model_version":bundle["version"],"inference_latency_ms":round(elapsed,3)}
    @app.put("/api/feedback/{prediction_id}",dependencies=[Depends(authorize)])
    def feedback(prediction_id:uuid.UUID,body:Feedback,req:Request):
        throttle()
        if not req.app.state.store.feedback(str(prediction_id),body.actual_churn):
            raise HTTPException(404,"Unknown prediction")
        return {"status":"recorded"}
    @app.get("/api/monitor",dependencies=[Depends(authorize)])
    def monitor(req:Request):
        bundle=req.app.state.bundle; rows=req.app.state.store.recent(bundle["version"])
        samples=len(rows); labeled=[r for r in rows if r["feedback"] is not None]
        probs=[r["probability"] for r in rows]
        lat=[r["latency_ms"] for r in rows]
        live=None
        if labeled and len({r["feedback"] for r in labeled})==2:
            live=metrics(np.asarray([r["feedback"] for r in labeled]),np.asarray([r["probability"] for r in labeled]),bundle["threshold"])
        drift=report(pd.DataFrame([json.loads(r["features"]) for r in rows]),req.app.state.reference)
        return {"window":"latest 1000 predictions for current model","sample_count":samples,
                "labeled_count":len(labeled),"mean_probability":float(np.mean(probs)) if probs else None,
                "p95_latency_ms":float(np.percentile(lat,95)) if lat else None,
                "predicted_churn_rate":float(np.mean([r["prediction"] for r in rows])) if rows else None,
                "drift":drift,"feedback_metrics":live,"feedback_note":"User-entered demo outcomes are unverified, not an independent evaluation."}
    return app

app=create_app()
