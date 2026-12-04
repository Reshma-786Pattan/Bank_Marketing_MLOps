import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from src.model_building import make_pipeline

def test_pipeline_and_deterministic_probabilities():
    X=pd.DataFrame({"age":[20,40,30,50,25,45],"job":["admin","tech","admin","blue","tech","blue"],
                    "balance":[100,200,150,300,120,250]})
    y=["no","yes","no","yes","no","yes"]
    pipe=make_pipeline(LogisticRegression(random_state=42),["age","balance"],["job"])
    pipe.fit(X,y)
    p1=pipe.predict_proba(X); p2=pipe.predict_proba(X)
    assert pipe.named_steps["Preprocessor"] is not None
    assert pipe.named_steps["Model"] is not None
    assert np.allclose(p1,p2)
    assert np.allclose(p1.sum(axis=1),1.0)
