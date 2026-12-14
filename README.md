# Autonomous ML Drift & Remediation Agent
Educational credit-default monitoring prototype, not a lending decision system. Original four ML scripts are preserved. Do not use for actual credit decisions; demographic features and fairness, privacy, calibration and regulatory requirements need independent review.

## Setup (Python 3.11)
From repository root:
```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
# Windows: Copy-Item .env.example .env
```
Set a random ADMIN_API_KEY. For PostgreSQL run `docker compose up -d`. For a no-Docker demo set DATABASE_URL=sqlite:///audit.db. Optional OpenAI key enables LLM diagnosis; otherwise deterministic diagnosis runs. Enable LANGSMITH_TRACING=true and set LANGSMITH_API_KEY for remote traces (only use demo data).

Download the Default of Credit Card Clients dataset from https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients and place the XLS at `data/raw/default of credit card clients.xls`.
```sh
python preprocess_data.py
python generate_data.py
python train_model.py
uvicorn api:app --host 127.0.0.1 --port 8000
```
In separate activated terminals:
```sh
streamlit run dashboard.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open dashboard at localhost:8501, API docs at localhost:8000/docs, MLflow at localhost:5000. Enter the admin key in Streamlit. Scan drift, start investigation, approve or reject. Training uses the original 20-iteration five-fold search for both models and can take substantial time.

## API
POST /predict accepts all 23 raw numeric features (see OpenAPI). GET /drift, POST /runs, GET /runs/{id}, POST /runs/{id}/decision (JSON approve boolean), GET /audit require X-API-Key. Prediction logs contain output only, not raw personal data. Drift uses offline simulated production CSV, not live API logs. LangGraph checkpoints are durable local SQLite; run one API worker. Admin key is demo authentication, not individual reviewer identity.

## Remediation
PSI thresholds 0.10 and 0.25 are heuristic. Jensen-Shannon divergence uses base 2; chi-square is a two-sample contingency test with unadjusted p-values (small counts and multiple tests limit interpretation). Missingness is a separate bin. Root causes are hypotheses. The LLM cannot authorize retraining. The original simulated labels are intentionally not accepted for retraining. For a real candidate experiment supply `data/verified_labels.csv` with the same raw columns and independently verified binary outcomes from a separate population, with no overlap with original training data. Approval without this file returns blocked. Candidate and champion are compared on a shared held-out split; candidate artifacts and metrics are saved, never automatically promoted. Additional independent temporal validation, fairness and operational checks are needed before promotion. No production deployment or automatic scheduling is included.

## Checks
`python -m compileall -q .` and `pytest -q`. Integration checks: run API and dashboard, confirm scan, pending approval, rejection, restart and resume, missing-label block, and candidate evaluation with independent labeled data. No real dataset or credentials are bundled.
