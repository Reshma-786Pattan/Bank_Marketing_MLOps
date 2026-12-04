from pathlib import Path
import argparse
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

def preprocess(input_path="data/ingested/bank_marketing.csv", train_path="data/processed/train.csv",
               test_path="data/processed/test.csv", test_size=0.2, random_state=42):
    df=pd.read_csv(input_path)
    df=df.drop_duplicates().copy()
    df["y"]=df["y"].astype(str).str.strip().str.lower()
    if not set(df["y"].dropna()).issubset({"yes","no"}):
        raise ValueError("Target y must contain only 'yes' and 'no'.")
    df=df.dropna(subset=["y"])
    train,test=train_test_split(df,test_size=test_size,random_state=random_state,stratify=df["y"])
    Path(train_path).parent.mkdir(parents=True,exist_ok=True)
    train.to_csv(train_path,index=False); test.to_csv(test_path,index=False)
    print(f"Train={len(train)}, test={len(test)} after deduplication")
    return train,test

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",default="data/ingested/bank_marketing.csv")
    p.add_argument("--train",default="data/processed/train.csv"); p.add_argument("--test",default="data/processed/test.csv")
    p.add_argument("--test-size",type=float,default=.2); p.add_argument("--random-state",type=int,default=42)
    a=p.parse_args(); preprocess(a.input,a.train,a.test,a.test_size,a.random_state)
