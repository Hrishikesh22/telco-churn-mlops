"""Generate explicitly simulated service traffic from public IBM rows."""
import argparse,json,time,urllib.request
import numpy as np
import pandas as pd
from churn.schema import FEATURES
from churn.data import DEFAULT,load

def replay(base_url,n,seed,api_key,data):
    X,y=load(data); rng=np.random.default_rng(seed)
    indices=rng.choice(len(X),size=n,replace=n>len(X))
    durations=[]
    headers={"Content-Type":"application/json"}
    if api_key:headers["X-API-Key"]=api_key
    def call(path,payload=None,method="GET"):
        req=urllib.request.Request(base_url.rstrip("/")+path,data=json.dumps(payload,allow_nan=False).encode() if payload is not None else None,headers=headers,method=method)
        with urllib.request.urlopen(req,timeout=30) as resp:return json.load(resp)
    for i in indices:
        row=X.iloc[i].astype(object).where(X.iloc[i].notna(),None).to_dict()
        start=time.perf_counter(); result=call("/api/predict",row,"POST");durations.append(1000*(time.perf_counter()-start))
        call("/api/feedback/"+result["prediction_id"],{"actual_churn":int(y.iloc[i])},"PUT")
    return {"traffic_type":"simulated replay of public IBM sample rows; may include training examples",
            "requests":n,"client_p95_ms":float(np.percentile(durations,95)),"monitor":call("/api/monitor")}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:8000");p.add_argument("--n",type=int,default=100)
    p.add_argument("--seed",type=int,default=7);p.add_argument("--api-key");p.add_argument("--data",default=DEFAULT)
    a=p.parse_args();print(json.dumps(replay(a.url,a.n,a.seed,a.api_key,a.data),indent=2))
