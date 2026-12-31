# Predictive Maintenance System

[![ci](https://github.com/sky-981/predictive-maintenance-system/actions/workflows/ci.yml/badge.svg)](https://github.com/sky-981/predictive-maintenance-system/actions/workflows/ci.yml)

Unplanned equipment breakdowns cause costly downtime, while fixed maintenance schedules either waste healthy operating life or miss early degradation. This project solves that gap with an end-to-end predictive maintenance platform built on NASA's simulated turbofan telemetry (FD001).

## What this system does

Instead of stopping at a training notebook, the platform connects modeling, serving, explanations, and monitoring in one local workflow:

- **Predicts failure horizon and risk:** Estimates remaining useful life (RUL) with LightGBM, scores 30-cycle failure risk with a separate classifier, and flags unusual sensor behavior with Isolation Forest.
- **Turns predictions into maintenance workflow:** An estimate of 20 cycles is only useful if an operator knows why and what to do next. The FastAPI service enforces six contiguous cycles of history, explains top sensor contributions with SHAP, opens deduplicated low-RUL alerts, and records operator verdicts (`real_issue` or `false_alarm`).
- **Monitors input drift:** Compares incoming sensor windows against the FD001 training baseline using Evidently and stores drift reports in SQLite.
- **Honest scope:** Trained and evaluated locally on public simulated C-MAPSS (`FD001`) data; there is no hosted deployment yet.

## Why this project

Instead of stopping at a training notebook, the system connects modeling, serving, explanations, and monitoring in one workflow: 
An estimate of 20 cycles is useful only if someone knows what to do with it. A late warning can mean a breakdown, but too many unnecessary warnings get ignored. That's why the demo saves predictions, opens alerts for low RUL estimates, explains top sensor contributions with SHAP, and lets an operator record what they found.

## Results
- **Predicts failure horizon and risk:** Estimates remaining useful life (RUL) with LightGBM, scores 30-cycle failure risk with a separate classifier, and flags unusual sensor behavior with Isolation Forest.
- **Turns numbers into operator workflow:** A raw estimate of 20 cycles is only useful if an operator knows why and what to do next. The FastAPI service enforces contiguous cycle history, explains top sensor contributions with SHAP, opens deduplicated alerts for low-RUL predictions, stores operator verdicts (`real_issue` or `false_alarm`), and monitors input sensor drift with Evidently.
- **Honest scope:** Trained and evaluated locally on public simulated C-MAPSS (`FD001`) data; there is no hosted deployment yet.

On the official **FD001 test set**, the tuned LightGBM model reduced RMSE from **20.10 to 19.05 cycles** (5.2%). Both models were frozen before the comparison, and each of the 100 test engines contributed one prediction at its last observed cycle.

| Metric (lower is better) | Raw LightGBM baseline | Tuned LightGBM |
|---|---:|---:|
| RMSE (cycles) | 20.10 | **19.05** |
| MAE (cycles) | 15.19 | **14.25** |
| C-MAPSS penalty | 765.44 | **736.96** |

The number I wouldn't skip: engine 41 had **18 cycles** left and the model predicted **71.06**. That's why the table includes the C-MAPSS score, which penalizes giving an engine too much time more than giving it too little. These results are for FD001 only.

Validation checks on the supporting signals (20 held-out engines):

- **30-cycle failure classifier:** `0.9576` PR-AUC and `90.8%` recall at the `0.50` cutoff (evaluated with PR-AUC and recall rather than accuracy due to class imbalance).
- **Isolation Forest anomaly detector:** fit on the first 30 cycles of training engines; on `20/20` held-out engines, the late-life (`rul_raw <= 20`) median anomaly score was higher than early-life (`cycle <= 30`).

## How it works

```mermaid
flowchart LR
    Data["FD001 sensor readings"] --> Split["Split by unit_id"]
    Split --> Train["LightGBM RUL + Classifier + Isolation Forest"]
    Train --> MLflow["MLflow: runs & pinned models"]
    MLflow --> API["FastAPI: /api/predict + SHAP"]
    API --> DB["SQLite: readings, predictions, alerts"]
    DB --> Feedback["Operator feedback: real_issue / false_alarm"]
    DB --> Drift["Evidently sensor drift check"]
```

- **Split by engine, not by row.** Cycles 50 and 51 from the same engine are likely to look alike. Putting one in training and the other in validation would make the model look better than it is on a new engine. The split is 80 training engines and 20 different validation engines.
- **More features didn't clearly help.** The first baseline predicts the training average. The next two use LightGBM: one gets the current cycle and readings; the other also gets rolling averages, lags and slopes. The raw inputs won the tuning search across grouped folds within the 80 training engines, so that's what the tuned model uses.
- **Anomaly and failure scores are supporting signals.** Neither the Isolation Forest score nor the classifier output is a calibrated probability of failure.

## What the API does

| Endpoint | What happens |
|---|---|
| `GET /api/health` | Shows whether the configured models are ready. |
| `POST /api/predict` | Saves a reading and scores it using that engine's history. The default setup needs six consecutive cycles, including the current one. If a cycle is missing, the API returns `insufficient_data` and skips prediction. |
| `POST /api/predict/batch` | Scores the latest stored reading for each active engine using the same rules. |
| `POST /api/alerts/{id}/feedback` | Saves `real_issue` or `false_alarm` with an optional note and acknowledges the alert. A repeat submission doesn't overwrite the first verdict. |

A completed prediction includes the RUL estimate, a 30-cycle failure score, an anomaly score, and the top SHAP contributions. SQLite stores the result and the model version. SHAP explains what moved the estimate, not which physical part failed.

Alerts use predicted RUL, not the classifier score: under 10 cycles is critical, 10 to under 30 is a warning, and 30 or more creates no alert. Replaying the same engine and cycle doesn't create another ticket. These cutoffs are for the demo.

## Run locally

Git and Python 3.11 are enough for this PowerShell setup. No Docker, GPU or API key needed.

```powershell
git clone https://github.com/sky-981/predictive-maintenance-system.git
cd predictive-maintenance-system
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

From the [NASA PCoE dataset repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/), download **6. Turbofan Engine Degradation Simulation**. Extract `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` directly into `data/raw/cmapss/`. The training commands only need `train_FD001.txt`; the other two files are for the frozen test comparison. Data and trained models are not bundled with the repository.

### Train and track experiments

Use SQLite directly to log MLflow runs without a background service:

```powershell
$env:MLFLOW_TRACKING_URI = 'sqlite:///./mlflow.db'
.\.venv\Scripts\python.exe -m predictive_maintenance.models.train_rul --baselines
.\.venv\Scripts\python.exe -m predictive_maintenance.models.tune_rul
```

Keep the printed run IDs for `raw-lightgbm` and `frozen-tuned`. To reproduce the final comparison, set `$baselineRun` and `$tunedRun` to those IDs and run:

```powershell
.\.venv\Scripts\python.exe -m predictive_maintenance.models.tune_rul --compare-test $baselineRun $tunedRun
```

Run that comparison after choosing a configuration, not as part of tuning. MLflow records model parameters, metrics and artifacts locally.

To inspect the runs in a browser, start MLflow from the repository root and open `http://127.0.0.1:5000`. Stop it with Ctrl+C when finished:

```powershell
$artifactRoot = ([uri]::new((Join-Path (Get-Location) 'mlartifacts'))).AbsoluteUri
.\.venv\Scripts\python.exe -m mlflow server --backend-store-uri sqlite:///./mlflow.db --default-artifact-root $artifactRoot --host 127.0.0.1 --port 5000 --workers 1
```

### Start the API

From the repo root, with `MLFLOW_TRACKING_URI` set to the local SQLite database, build the feature pipeline and anomaly detector, then train the classifier:

```powershell
$env:MLFLOW_TRACKING_URI = 'sqlite:///./mlflow.db'
.\.venv\Scripts\python.exe -c "from pathlib import Path; from predictive_maintenance.features.pipeline import build_pipeline; build_pipeline(Path('data/raw/cmapss'), Path('models/feature_pipeline.pkl'))"
.\.venv\Scripts\python.exe -c "from pathlib import Path; from predictive_maintenance.models.anomaly import build_anomaly_detector; build_anomaly_detector(Path('data/raw/cmapss'), Path('models/anomaly_detector.pkl'))"
.\.venv\Scripts\python.exe -m predictive_maintenance.models.train_failure_classifier
```

Replace the two run ID placeholders with IDs from your own MLflow database. The RUL example uses the tuned run so a fresh clone doesn't need a registry alias. Without an override, the app looks for `models:/fd001-rul@production`.

```powershell
$env:MLFLOW_TRACKING_URI = 'sqlite:///./mlflow.db'
$env:RUL_MODEL_URI = 'runs:/<tuned-run-id>/model'
$env:FAILURE_MODEL_URI = 'runs:/<classifier-run-id>/model'
$env:DATABASE_URL = 'sqlite:///./predictive_maintenance.db'
.\.venv\Scripts\python.exe -m uvicorn predictive_maintenance.serving.main:app --host 127.0.0.1 --port 8000
```

Open [the local API docs](http://127.0.0.1:8000/docs) and check `/api/health` first. To try online scoring, POST six consecutive readings from one engine with `unit_id`, `cycle`, three `op_settings`, and 21 `sensors` in dataset column order. The first five requests build history; the sixth can return a prediction. Then try batch scoring against your stored readings. The app database is separate from MLflow's database.

### Check sensor drift

Compare recent sensor readings against the FD001 training split using Evidently (stores results in `drift_reports`):

```powershell
$env:DATABASE_URL = 'sqlite:///./drift-demo.db'
.\.venv\Scripts\python.exe -m predictive_maintenance.monitoring.drift --simulate
```

## Where to start in the code

- [Exploratory notebook](notebooks/00_eda.ipynb): sensor trends and engine lifetimes.
- [Data split](src/predictive_maintenance/data/split.py) and [feature pipeline](src/predictive_maintenance/features/pipeline.py): how readings become model inputs.
- [Tuning](src/predictive_maintenance/models/tune_rul.py) and [error analysis](src/predictive_maintenance/evaluation/error_analysis.py): how models are compared and where they miss.
- [Anomaly detector](src/predictive_maintenance/models/anomaly.py): the separate early-life reference model.
- [Prediction routes](src/predictive_maintenance/serving/prediction.py) and [operator feedback](src/predictive_maintenance/serving/feedback.py): how scores and verdicts reach SQLite.
- [Drift monitor](src/predictive_maintenance/monitoring/drift.py): Evidently sensor drift comparison against training readings.

## Limitations

- Trained and evaluated only on the public NASA C-MAPSS `FD001` simulated dataset.
- RUL predictions are point estimates without confidence intervals.
- The local persistence store currently requires SQLite and has no operator authentication.

## Start the local stack together

Once the model artifacts and run IDs from **Start the API** are ready, stop any manually started services. Keep `RUL_MODEL_URI` and `FAILURE_MODEL_URI` set, then run from the repo root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run-local.ps1
```

The script starts [MLflow](http://127.0.0.1:5000), [FastAPI](http://127.0.0.1:8000/docs), and the [operator dashboard](http://127.0.0.1:8501) on localhost. Ctrl+C stops the stack. Add `-SmokeTest` to check startup and stop immediately. If a service fails to start, check its log in `.local-run/`. The demo stays local; don't expose it to the network without authentication.

## What's next

- Prediction drift is still unmeasured. The dashboard shows sensor drift and a review recommendation, not an automatic retrain.
- Verify package builds in CI and record a complete operator walkthrough. There is no hosted deployment yet.
