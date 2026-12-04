from pathlib import Path
import argparse
import pandas as pd

NUMERIC = ["age","balance","day","duration","campaign","pdays","previous"]
CATEGORICAL = ["job","marital","education","default","housing","loan","contact","month","poutcome"]
REQUIRED = NUMERIC + CATEGORICAL + ["y"]

def ingest(source="data/raw/Bank_Marketing_Campaign_Prediction.csv",
           destination="data/ingested/bank_marketing.csv"):
    source, destination = Path(source), Path(destination)
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}. Add the original 45,211-row CSV first.")
    # UCI bank-full.csv is semicolon-delimited; comma-delimited exports are also accepted.
    df = pd.read_csv(source, sep=None, engine="python")
    df.columns = df.columns.astype(str).str.strip().str.replace('"', '', regex=False)
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}; found {list(df.columns)}")
    df = df[REQUIRED].copy()
    df["y"] = df["y"].astype(str).str.strip().str.lower().str.replace('"', '', regex=False)
    invalid = sorted(set(df["y"].dropna()) - {"yes","no"})
    if invalid:
        raise ValueError(f"Unexpected target labels: {invalid}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination, index=False)
    print(f"Ingested {len(df):,} rows -> {destination}")
    return df

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/Bank_Marketing_Campaign_Prediction.csv")
    p.add_argument("--output", default="data/ingested/bank_marketing.csv")
    a=p.parse_args(); ingest(a.input,a.output)
