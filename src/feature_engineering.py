from pathlib import Path
import argparse
import pandas as pd
import yaml

def split_features(train_path="data/processed/train.csv", test_path="data/processed/test.csv",
                   output_dir="data/processed", target="y"):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    for split,path in [("train",train_path),("test",test_path)]:
        df=pd.read_csv(path)
        if target not in df: raise ValueError(f"Missing target {target}")
        df.drop(columns=[target]).to_csv(out/f"X_{split}.csv",index=False)
        df[[target]].to_csv(out/f"y_{split}.csv",index=False)
    print("Feature and target files written. Transformations remain inside the sklearn Pipeline.")

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--train",default="data/processed/train.csv")
    p.add_argument("--test",default="data/processed/test.csv"); p.add_argument("--output-dir",default="data/processed")
    a=p.parse_args(); split_features(a.train,a.test,a.output_dir)
