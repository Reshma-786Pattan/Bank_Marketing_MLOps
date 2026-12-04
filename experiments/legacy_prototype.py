"""Historical baseline prototype retained for reproducibility; use src/model_building.py."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

def baseline(path="data/ingested/bank_marketing.csv"):
    df=pd.read_csv(path)
    X=pd.get_dummies(df.drop(columns="y")); y=df.y.map({"no":0,"yes":1})
    Xtr,Xte,ytr,yte=train_test_split(X,y,stratify=y,random_state=42)
    model=DecisionTreeClassifier(max_depth=5,random_state=42).fit(Xtr,ytr)
    return model,accuracy_score(yte,model.predict(Xte))
