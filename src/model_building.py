
from pathlib import Path
import json, time, argparse, warnings
import numpy as np, pandas as pd, yaml, joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.base import clone
import optuna


def make_pipeline(model, numeric, categorical, scaler="standard"):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler() if scaler == "standard" else MinMaxScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    prep = ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical)
    ], remainder="drop")

    return Pipeline([
        ("Preprocessor", prep),
        ("Model", model)
    ])


def model_specs(seed):
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
            {
                "Model__C": optuna.distributions.FloatDistribution(.01, 10, log=True),
                "Model__solver": optuna.distributions.CategoricalDistribution(["liblinear", "lbfgs"])
            }
        ),

        "KNN": (
            KNeighborsClassifier(),
            {
                "Model__n_neighbors": optuna.distributions.IntDistribution(3, 25),
                "Model__weights": optuna.distributions.CategoricalDistribution(["uniform", "distance"])
            }
        ),

        "DecisionTree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=seed),
            {
                "Model__max_depth": optuna.distributions.IntDistribution(2, 24),
                "Model__min_samples_split": optuna.distributions.IntDistribution(2, 30),
                "Model__min_samples_leaf": optuna.distributions.IntDistribution(1, 15)
            }
        ),

        "SVM": (
            SVC(probability=True, class_weight="balanced", random_state=seed),
            {
                "Model__C": optuna.distributions.FloatDistribution(.1, 10, log=True),
                "Model__kernel": optuna.distributions.CategoricalDistribution(["rbf", "linear"])
            }
        ),

        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed),
            {
                "Model__n_estimators": optuna.distributions.IntDistribution(100, 350),
                "Model__max_depth": optuna.distributions.IntDistribution(4, 24),
                "Model__min_samples_leaf": optuna.distributions.IntDistribution(1, 10)
            }
        ),

        "GradientBoosting": (
            GradientBoostingClassifier(random_state=seed),
            {
                "Model__n_estimators": optuna.distributions.IntDistribution(80, 250),
                "Model__learning_rate": optuna.distributions.FloatDistribution(.02, .2, log=True),
                "Model__max_depth": optuna.distributions.IntDistribution(1, 4)
            }
        )
    }


def train_all():
    import optuna
    import mlflow

    cfg = yaml.safe_load(open("params.yaml"))
    p = cfg["features"]
    t = cfg["training"]

    X = pd.read_csv("data/processed/X_train.csv")
    y = pd.read_csv("data/processed/y_train.csv").iloc[:, 0]

    # Added: load test data for additional evaluation metrics.
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_test = pd.read_csv("data/processed/y_test.csv").iloc[:, 0]

    # Fast, reproducible CV subset; final estimators are refit on all training rows.
    if len(X) > t["max_train_samples"]:
        Xcv = X.sample(t["max_train_samples"], random_state=t["random_state"]).index
        Xsmall = X.loc[Xcv]
        ysmall = y.loc[Xcv]
    else:
        Xsmall, ysmall = X, y

    cv = StratifiedKFold(
        n_splits=t["cv_folds"],
        shuffle=True,
        random_state=t["random_state"]
    )

    specs = model_specs(t["random_state"])
    rows = []

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    for name, (estimator, space) in specs.items():

        # Each model gets its own experiment on the main MLflow Experiments page.
        mlflow.set_experiment(name)

        def objective(trial):
            params = {k: trial._suggest(k, v) for k, v in space.items()}

            pipe = make_pipeline(
                clone(estimator),
                p["numeric"],
                p["categorical"]
            )

            pipe.set_params(**params)

            scores = cross_val_score(
                pipe,
                Xsmall,
                ysmall,
                cv=cv,
                scoring="accuracy",
                n_jobs=-1
            )

            return float(scores.mean())

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=t["random_state"])
        )

        with mlflow.start_run(run_name=name, nested=False) as run:

            study.optimize(
                objective,
                n_trials=t["optuna_trials"],
                show_progress_bar=False
            )

            best = make_pipeline(
                clone(estimator),
                p["numeric"],
                p["categorical"]
            )

            best.set_params(**study.best_params)

            # Existing training time calculation
            start = time.perf_counter()
            best.fit(X, y)
            train_sec = time.perf_counter() - start

            # Existing training prediction and timing
            start = time.perf_counter()
            pred = best.predict(X)
            pred_ms = (time.perf_counter() - start) * 1000 / max(len(X), 1)

            train_acc = accuracy_score(y, pred)
            cv_acc = float(study.best_value)

            path = f"models/{name}.pkl"
            joblib.dump(best, path)

            size = Path(path).stat().st_size / (1024**2)

            # Added: test predictions and test time
            start = time.perf_counter()
            test_pred = best.predict(X_test)
            test_sec = time.perf_counter() - start

            # Added: test accuracy
            test_acc = accuracy_score(y_test, test_pred)

            # Added: precision, recall and F1-score.
            # The target labels are 'no' and 'yes'.
            precision = precision_score(
                y_test,
                test_pred,
                pos_label="yes",
                zero_division=0
            )

            recall = recall_score(
                y_test,
                test_pred,
                pos_label="yes",
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                test_pred,
                pos_label="yes",
                zero_division=0
            )

            # Added: ROC-AUC for the positive class 'yes'
            yes_index = list(best.classes_).index("yes")
            test_prob = best.predict_proba(X_test)[:, yes_index]

            roc_auc = roc_auc_score(
                (y_test == "yes").astype(int),
                test_prob
            )

            # Existing parameters and metrics + requested metrics
            mlflow.log_params(study.best_params)

            mlflow.log_metrics({
                "cv_accuracy": cv_acc,
                "train_accuracy": train_acc,
                "train_seconds": train_sec,

                "model_size_mb": size,
                "test_accuracy": test_acc,
                "f1_score": f1,
                "test_time_seconds": test_sec,
                "precision": precision,
                "recall": recall,
                "roc_auc": roc_auc
            })

            mlflow.log_artifact(path)

            # Existing report columns + added metric columns
            rows.append({
                "model": name,
                "val_acc": cv_acc,
                "train_acc": train_acc,
                "accuracy_gap_pct": (train_acc - cv_acc) * 100,
                "model_size_mb": size,
                "training_time_seconds": train_sec,
                "prediction_time_ms": pred_ms,
                "best_params": json.dumps(study.best_params),

                "test_accuracy": test_acc,
                "f1_score": f1,
                "test_time_seconds": test_sec,
                "precision": precision,
                "recall": recall,
                "roc_auc": roc_auc
            })

    df = pd.DataFrame(rows)

    eligible = df[df.accuracy_gap_pct < t["overfit_gap_max_pp"]]

    if eligible.empty:
        eligible = df

    top = eligible.val_acc.max()

    finalists = eligible[
        eligible.val_acc >= top - t["finalist_accuracy_tolerance_pp"] / 100
    ].copy()

    # Normalize each cost dimension among finalists to avoid unit dominance.
    cols = [
        "model_size_mb",
        "training_time_seconds",
        "prediction_time_ms"
    ]

    for c in cols:
        lo, hi = finalists[c].min(), finalists[c].max()
        finalists[c + "_norm"] = (
            (finalists[c] - lo) / (hi - lo) if hi > lo else 0.0
        )

    w = t["cost_weights"]

    finalists["normalized_cost"] = (
        w["model_size_mb"] * finalists["model_size_mb_norm"]
        + w["training_time_seconds"] * finalists["training_time_seconds_norm"]
        + w["prediction_time_ms"] * finalists["prediction_time_ms_norm"]
    )

    winner = finalists.sort_values(
        ["normalized_cost", "val_acc"],
        ascending=[True, False]
    ).iloc[0]

    winner_name = winner["model"]
    shutil_copy = Path(f"models/{winner_name}.pkl")

    import shutil
    shutil.copy2(shutil_copy, "models/model.pkl")

    df = df.sort_values("val_acc", ascending=False)

    df.to_csv("reports/model_comparison.csv", index=False)
    df.to_markdown("reports/model_comparison.md", index=False)

    selection = {
        "champion": winner_name,
        "selection_rule": "overfit-gap filter, 1pp validation window, normalized weighted cost",
        "champion_validation_accuracy": float(winner.val_acc),
        "champion_accuracy_gap_pct": float(winner.accuracy_gap_pct),
        "candidate_count": len(df)
    }

    json.dump(
        selection,
        open("reports/model_selection.json", "w"),
        indent=2
    )

    print("Champion:", winner_name)


if __name__ == "__main__":
    train_all()
