from pathlib import Path
import json, joblib, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from src.monitor_drift import ALL, NUMERIC, log_inference

st.set_page_config(page_title="Bank Marketing MLOps",page_icon="🏦",layout="wide")
st.title("🏦 Bank Marketing Campaign Prediction")
model_path=Path("models/model.pkl")
if not model_path.exists():
    st.warning("Champion model is not available yet. Add the raw dataset and run `dvc repro`.")
    st.stop()
model=joblib.load(model_path)
selection=json.load(open("reports/model_selection.json")) if Path("reports/model_selection.json").exists() else {}
metrics=json.load(open("reports/metrics.json")) if Path("reports/metrics.json").exists() else {}
with st.sidebar:
    st.header("Champion lineage")
    st.metric("Champion",selection.get("champion","model.pkl"))
    st.metric("Test accuracy",f"{metrics.get('accuracy',0):.3f}")
    st.metric("Accuracy gap",f"{metrics.get('accuracy_gap_pct',0):.2f} pp")
tabs=st.tabs(["Live Campaign Prediction","Model Lineage & Benchmark","Data Drift Monitoring"])
with tabs[0]:
    st.subheader("Predict whether a customer subscribes to a term deposit")
    with st.form("prediction"):
        c1,c2,c3=st.columns(3)
        payload={}
        with c1:
            payload["age"]=st.number_input("Age",18,100,35)
            payload["job"]=st.selectbox("Job",["admin.","blue-collar","entrepreneur","housemaid","management","retired","self-employed","services","student","technician","unemployed","unknown"])
            payload["marital"]=st.selectbox("Marital status",["married","single","divorced"])
            payload["education"]=st.selectbox("Education",["primary","secondary","tertiary","unknown"])
            payload["default"]=st.selectbox("Credit in default",["no","yes"])
            payload["balance"]=st.number_input("Average yearly balance",value=1000)
        with c2:
            payload["housing"]=st.selectbox("Housing loan",["no","yes"])
            payload["loan"]=st.selectbox("Personal loan",["no","yes"])
            payload["contact"]=st.selectbox("Contact type",["cellular","telephone","unknown"])
            payload["day"]=st.number_input("Last contact day",1,31,15)
            payload["month"]=st.selectbox("Last contact month",["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"])
            payload["duration"]=st.number_input("Last contact duration (seconds)",min_value=0,value=180)
        with c3:
            payload["campaign"]=st.number_input("Contacts this campaign",min_value=1,value=1)
            payload["pdays"]=st.number_input("Days since previous contact (-1 = not previously contacted)",value=-1)
            payload["previous"]=st.number_input("Previous contacts",min_value=0,value=0)
            payload["poutcome"]=st.selectbox("Previous campaign outcome",["unknown","failure","other","success"])
        submitted=st.form_submit_button("Predict")
    if submitted:
        row=pd.DataFrame([{k:payload[k] for k in ALL}])
        probs=model.predict_proba(row)[0]; classes=list(model.classes_)
        pred=model.predict(row)[0]
        st.success(f"Prediction: {pred.upper()}")
        st.bar_chart(pd.DataFrame({"Probability":probs},index=classes))
        try: record=log_inference(payload)
        except Exception as e: st.error(f"Prediction succeeded, but inference logging failed: {e}")
        else: st.caption(f"Inference logged at {record['timestamp']}")
with tabs[1]:
    st.subheader("Model benchmark")
    p=Path("reports/model_comparison.csv")
    if p.exists(): st.dataframe(pd.read_csv(p),use_container_width=True)
    else: st.info("Model comparison report not found.")
    if metrics: st.json(metrics)
with tabs[2]:
    st.subheader("Kolmogorov–Smirnov numeric feature drift")
    p=Path("reports/drift_report.json")
    if p.exists():
        report=json.load(open(p)); st.metric("Drift detected",str(report.get("drift_detected")))
        st.dataframe(pd.DataFrame(report.get("tests",[])),use_container_width=True)
    else: st.info("Run `python src/monitor_drift.py --generate-sample-data` after training.")
    p=Path("data/monitoring/inference_logs.csv")
    if p.exists(): st.subheader("Recent inference logs"); st.dataframe(pd.read_csv(p).tail(30),use_container_width=True)
