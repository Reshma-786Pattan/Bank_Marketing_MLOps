# Bank Marketing MLOps Project

End-to-end binary classification project for the UCI Bank Marketing campaign dataset. The target `y` is `yes`/`no`; the expected schema has 7 numeric predictors, 9 categorical predictors, and the target (17 columns).

> **Dataset prerequisite:** The requested CSV was not present in the conversation uploads or accessible file library, and this runtime could not reach the UCI download host. The project archive therefore includes the full pipeline and tests but does **not** fabricate or substitute a dataset. Put the original 45,211-row file at `data/raw/Bank_Marketing_Campaign_Prediction.csv` before running DVC. The original UCI `bank-full.csv` is semicolon-delimited; ingestion auto-detects the delimiter.

## Architecture

1. **Ingestion** validates the 17-column contract and normalizes target labels.
2. **Preprocessing** removes duplicate rows and performs a stratified 80/20 split (seed 42).
3. **Feature engineering** exports X/y files. Imputation, scaling, and one-hot encoding remain inside the fitted sklearn pipeline to prevent leakage.
4. **Training** compares Logistic Regression, KNN, Decision Tree, SVM, Random Forest, and Gradient Boosting. Optuna TPE search uses stratified CV on at most 8,000 training examples; the selected configuration is refit on all training data. MLflow records experiment runs.
5. **Selection** first filters overfit gap, keeps candidates within 1 percentage point of best CV accuracy, then minimizes normalized weighted size/training/inference cost.
6. **Evaluation** reports test accuracy, macro precision/recall/F1, positive-class F1 and ROC AUC.
7. **Monitoring** logs predictions and probabilities, runs two-sample KS tests on numeric features, writes JSON/HTML/Markdown reports, and can notify a Slack/Discord-compatible webhook.

## Local setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-dvc.txt

# Place the source CSV in data/raw/Bank_Marketing_Campaign_Prediction.csv
git init
dvc init
dvc repro

pytest tests/ -v
python src/monitor_drift.py --generate-sample-data
streamlit run app.py
```

The Streamlit portal is available at http://localhost:8501. The app includes live prediction, benchmark/lineage, and drift-monitoring tabs.

## DVC and MLflow

DVC stages are defined in `dvc.yaml`; parameters live in `params.yaml`. Configure a remote before sharing data artifacts:

```bash
dvc remote add -d storage s3://YOUR-BUCKET/bank-marketing-dvc
# Configure AWS credentials using an IAM role or environment variables.
dvc push
```

MLflow runs are stored locally in `mlruns/`. To inspect them, run `mlflow ui`.

## Docker

```bash
docker build -t bank-marketing-mlops:latest .
docker run --rm -p 8501:8501 bank-marketing-mlops:latest
```

The image uses Python 3.11 slim, runs as a non-root user, exposes port 8501, and has a Streamlit healthcheck. Mount or bake trained model artifacts into the image for deployment; raw customer data should not be copied into production images.

## Docker Hub

```bash
docker login
docker tag bank-marketing-mlops:latest YOUR_DOCKERHUB_USER/bank-marketing-mlops:latest
docker push YOUR_DOCKERHUB_USER/bank-marketing-mlops:latest
```

Set repository secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` for the GitHub Actions publishing step.

## AWS EC2 deployment outline

1. Launch a supported Ubuntu EC2 instance; restrict inbound access to SSH from your IP and TCP 8501 from trusted networks (prefer a reverse proxy with TLS for public use).
2. Attach an IAM role with least-privilege ECR/S3 permissions as needed.
3. Install Docker, authenticate to the registry, and pull the image.
4. Transfer or retrieve versioned model artifacts from your approved artifact store.
5. Run the container with restart policy and required environment variables. Put HTTPS, authentication, and network controls in front of Streamlit before exposing it publicly.
6. Configure CloudWatch/container logging, backups, health monitoring, and a rollback tag.

## Notes and limitations

- This is a practical reference implementation, not a compliance-certified banking decision system. Validate fairness, privacy, explainability, calibration, and business approval before real customer use.
- `duration` is known only after a call completes. It can be a strong predictor but is unavailable for pre-call targeting; exclude it for a true pre-contact decision workflow.
- KS tests detect distribution changes, not causal degradation. Monitor categorical drift and outcome/label performance as a next production hardening step.
- CI quality gates are intentionally strict and may fail if the actual trained model does not meet the configured thresholds. Do not lower thresholds without documented model-risk approval.
