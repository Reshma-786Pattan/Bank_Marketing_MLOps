import pandas as pd
from src.data_ingestion import REQUIRED
from src.data_preprocessing import preprocess
from src.feature_engineering import split_features

def test_schema_and_split(tmp_path):
    from src.data_ingestion import NUMERIC,CATEGORICAL
    assert len(REQUIRED)==17 and len(NUMERIC)==7 and len(CATEGORICAL)==9
    rows=[]
    for i in range(100):
        r={c: (20+i%40 if c=="age" else (i if c=="balance" else i%10)) for c in NUMERIC}
        r.update({c:"unknown" for c in CATEGORICAL})
        r["y"]="yes" if i%4==0 else "no"; rows.append(r)
    raw=tmp_path/"raw.csv"; pd.DataFrame(rows).to_csv(raw,index=False)
    trainp=tmp_path/"train.csv"; testp=tmp_path/"test.csv"
    preprocess(raw,trainp,testp)
    tr,te=pd.read_csv(trainp),pd.read_csv(testp)
    assert len(tr)+len(te)==100
    assert set(tr.y)=={"yes","no"}
    split_features(trainp,testp,tmp_path)
    assert (tmp_path/"X_train.csv").exists()
