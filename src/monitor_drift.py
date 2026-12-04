import argparse, os, json, time
from pathlib import Path
import numpy as np, pandas as pd, requests
from scipy.stats import ks_2samp
import joblib

NUMERIC=["age","balance","day","duration","campaign","pdays","previous"]
CATEGORICAL=["job","marital","education","default","housing","loan","contact","month","poutcome"]
ALL=NUMERIC+CATEGORICAL

def log_inference(payload, model_path="models/model.pkl", log_path="data/monitoring/inference_logs.csv"):
    model=joblib.load(model_path)
    row={k:payload[k] for k in ALL}
    frame=pd.DataFrame([row]); proba=model.predict_proba(frame)[0]
    classes=list(model.classes_)
    record={**row,"prediction":str(model.predict(frame)[0]),
            "prob_no":float(proba[classes.index("no")]),"prob_yes":float(proba[classes.index("yes")]),
            "timestamp":pd.Timestamp.utcnow().isoformat()}
    path=Path(log_path); path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([record]).to_csv(path,mode="a",header=not path.exists(),index=False)
    return record

def generate_sample_data(simulate_drift=False, n=500):
    rng=np.random.default_rng(42); train=pd.read_csv("data/processed/train.csv")
    sample=train.sample(n=n,replace=True,random_state=42).copy()
    if simulate_drift:
        sample["age"]=(sample["age"]+25).clip(18,95)
        sample["balance"]=sample["balance"]+rng.normal(1200,500,n)
        sample["duration"]=sample["duration"]+rng.normal(150,40,n)
    # If a trained model exists, use actual probability outputs; otherwise log feature payloads only.
    path=Path("data/monitoring/inference_logs.csv"); path.parent.mkdir(parents=True,exist_ok=True)
    if Path("models/model.pkl").exists():
        model=joblib.load("models/model.pkl"); X=sample[ALL]; probs=model.predict_proba(X); cls=list(model.classes_)
        sample["prediction"]=model.predict(X)
        sample["prob_no"]=probs[:,cls.index("no")]; sample["prob_yes"]=probs[:,cls.index("yes")]
    else:
        sample["prediction"]="unknown"; sample["prob_no"]=np.nan; sample["prob_yes"]=np.nan
    sample["timestamp"]=pd.Timestamp.utcnow().isoformat()
    sample.to_csv(path,index=False)
    return sample

def monitor():
    train=pd.read_csv("data/processed/train.csv"); logs_path=Path("data/monitoring/inference_logs.csv")
    if not logs_path.exists(): raise FileNotFoundError("No inference logs. Run with --generate-sample-data first.")
    live=pd.read_csv(logs_path); rows=[]
    for col in NUMERIC:
        ref=pd.to_numeric(train[col],errors="coerce").dropna()
        cur=pd.to_numeric(live[col],errors="coerce").dropna()
        if len(cur)==0: continue
        stat,p=ks_2samp(ref,cur)
        rows.append({"feature":col,"ks_statistic":float(stat),"p_value":float(p),"drift":bool(p<.05)})
    report={"created_at":pd.Timestamp.utcnow().isoformat(),"reference_rows":len(train),
            "inference_rows":len(live),"tests":rows,"drift_detected":any(x["drift"] for x in rows)}
    Path("reports").mkdir(exist_ok=True)
    json.dump(report,open("reports/drift_report.json","w"),indent=2)
    table=pd.DataFrame(rows)
    html="<h1>Bank Marketing Drift Report</h1>"+table.to_html(index=False)
    Path("reports/drift_report.html").write_text(html,encoding="utf-8")
    alert="# Data drift alert\n\n"
    alert+=("**Drift detected.** Review affected features.\n\n" if report["drift_detected"] else "No statistically significant numeric drift detected.\n\n")
    alert+=table.to_markdown(index=False)
    Path("reports/drift_alert.md").write_text(alert,encoding="utf-8")
    webhook=os.getenv("ALERT_WEBHOOK_URL")
    if webhook and report["drift_detected"]:
        try: requests.post(webhook,json={"text":alert},timeout=10).raise_for_status()
        except Exception as exc: print("Webhook alert failed:",exc)
    print(json.dumps(report,indent=2)); return report

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--generate-sample-data",action="store_true")
    p.add_argument("--simulate-drift",action="store_true"); a=p.parse_args()
    if a.generate_sample_data:
        if not Path("data/processed/train.csv").exists():
            raise FileNotFoundError("Run dvc repro (after adding the raw dataset) before generating monitoring data.")
        generate_sample_data(a.simulate_drift)
    monitor()
