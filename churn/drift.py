"""Reference distributions fitted on training data; unlabeled input drift."""
import numpy as np
import pandas as pd
from churn.schema import NUMERIC, CATEGORICAL

def distribution(values, spec):
    if spec["kind"] == "numeric":
        v=pd.to_numeric(values,errors="coerce")
        edges=[-np.inf,*spec["edges"],np.inf]
        counts=np.histogram(v.dropna(),bins=edges)[0].tolist()
        counts.append(int(v.isna().sum()))
    else:
        v=values.fillna("__MISSING__").astype(str)
        counts=[int((v==k).sum()) for k in spec["levels"]]
        counts.append(int((~v.isin(spec["levels"])).sum()))
    counts=np.asarray(counts,dtype=float)
    return (counts+0.5)/(counts.sum()+0.5*len(counts))

def build_reference(frame):
    result={}
    for col in NUMERIC+CATEGORICAL:
        if col in NUMERIC:
            edges=np.unique(frame[col].dropna().quantile([.1,.2,.3,.4,.5,.6,.7,.8,.9]).to_numpy()).tolist()
            spec={"kind":"numeric","edges":edges}
        else:
            spec={"kind":"categorical","levels":sorted(frame[col].dropna().astype(str).unique().tolist())}
        spec["probabilities"]=distribution(frame[col],spec).tolist()
        result[col]=spec
    return result

def report(frame,reference,min_samples=50):
    if len(frame)<min_samples:
        return {"status":"insufficient_data","sample_count":len(frame),"min_samples":min_samples,"features":[]}
    rows=[]
    for col,spec in reference.items():
        p=np.array(spec["probabilities"]); q=distribution(frame[col],spec)
        psi=float(np.sum((q-p)*np.log(q/p)))
        rows.append({"feature":col,"psi":round(psi,4),"level":"high" if psi>=.25 else "moderate" if psi>=.1 else "low"})
    return {"status":"ok","sample_count":len(frame),"features":sorted(rows,key=lambda x:x["psi"],reverse=True)}
