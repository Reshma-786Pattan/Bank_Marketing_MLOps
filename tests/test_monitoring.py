import pandas as pd
from scipy.stats import ks_2samp
from src.monitor_drift import NUMERIC

def test_ks_detects_shift():
    a=pd.Series([1,2,3,4,5]*30); b=pd.Series([100,101,102,103,104]*30)
    assert ks_2samp(a,b).pvalue < .05

def test_alert_markdown_generation(tmp_path,monkeypatch):
    from src import monitor_drift as md
    import json
    train=pd.DataFrame({c:list(range(100)) for c in NUMERIC})
    live=pd.DataFrame({c:list(range(100,200)) for c in NUMERIC})
    (tmp_path/"data/processed").mkdir(parents=True)
    (tmp_path/"data/monitoring").mkdir(parents=True)
    (tmp_path/"reports").mkdir()
    train.to_csv(tmp_path/"data/processed/train.csv",index=False)
    live.to_csv(tmp_path/"data/monitoring/inference_logs.csv",index=False)
    monkeypatch.chdir(tmp_path)
    result=md.monitor()
    assert (tmp_path/"reports/drift_alert.md").exists()
    assert "Data drift alert" in (tmp_path/"reports/drift_alert.md").read_text()
    assert result["drift_detected"]
