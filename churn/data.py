"""Fetch the original public IBM sample; never silently synthesize data."""
import argparse, hashlib, urllib.request
from pathlib import Path
import pandas as pd
from churn.schema import FEATURES, NUMERIC

SOURCE = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
EXPECTED_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
DEFAULT = Path("data/Telco-Customer-Churn.csv")

def download(path=DEFAULT):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SOURCE, timeout=60) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != EXPECTED_SHA256:
        raise ValueError("IBM source checksum changed; inspect the file before training.")
    path.write_bytes(payload)
    return path

def load(path):
    frame = pd.read_csv(path)
    required = set(FEATURES + ["Churn","customerID"])
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns: {required-set(frame.columns)}")
    if frame.customerID.duplicated().any():
        raise ValueError("Duplicate customer IDs; resolve before splitting.")
    if not frame.Churn.isin(["Yes","No"]).all():
        raise ValueError("Invalid target labels")
    for col in NUMERIC:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame[FEATURES].copy(), frame.Churn.eq("Yes").astype(int)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=DEFAULT)
    args=p.parse_args()
    print(download(args.out))
