from pathlib import Path
import json, time
import joblib, pandas as pd, numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def evaluate():
    X=pd.read_csv("data/processed/X_test.csv"); y=pd.read_csv("data/processed/y_test.csv").iloc[:,0]
    results={}
    paths=[Path("models/model.pkl")]+sorted(Path("models").glob("*.pkl"))
    seen=set()
    for path in paths:
        if not path.exists() or path.name in seen: continue
        seen.add(path.name); model=joblib.load(path)
        pred=model.predict(X); prob=model.predict_proba(X)
        classes=list(model.classes_); yes_idx=classes.index("yes") if "yes" in classes else 1
        metrics={"accuracy":accuracy_score(y,pred),
          "precision_macro":precision_score(y,pred,average="macro",zero_division=0),
          "recall_macro":recall_score(y,pred,average="macro",zero_division=0),
          "f1_macro":f1_score(y,pred,average="macro",zero_division=0),
          "f1_yes":f1_score(y,pred,pos_label="yes",zero_division=0),
          "roc_auc":roc_auc_score((y=="yes").astype(int),prob[:,yes_idx])}
        results[path.stem]=metrics
    champion=joblib.load("models/model.pkl")
    train_y=pd.read_csv("data/processed/y_train.csv").iloc[:,0]
    train_pred=champion.predict(pd.read_csv("data/processed/X_train.csv"))
    train_acc=accuracy_score(train_y,train_pred)
    m=results["model"]; m["train_accuracy"]=train_acc
    m["accuracy_gap_pct"]=(train_acc-m["accuracy"])*100
    Path("reports").mkdir(exist_ok=True)
    json.dump(m,open("reports/metrics.json","w"),indent=2)
    json.dump(results,open("reports/evaluation_details.json","w"),indent=2)
    return m
if __name__=="__main__": print(evaluate())
