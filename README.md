# Predictive Maintenance System

This project uses NASA's simulated turbofan readings to estimate how many cycles an engine has left before failure. LightGBM predicts that number, called remaining useful life (RUL), and a separate Isolation Forest flags unusual sensor behavior. The FastAPI app runs locally; there's no hosted deployment yet.

## Why this project

An estimate of 20 cycles is useful only if someone knows what to do with it. A late warning can mean a breakdown, but too many unnecessary warnings get ignored. That's why the demo saves predictions, opens alerts for low RUL estimates, and lets an operator record what they found.

## Results

On the official **FD001 test set**, the tuned LightGBM model reduced RMSE from **20.10 to 19.05 cycles** (5.2%). Both models were frozen before the comparison, and each of the 100 test engines contributed one prediction at its last observed cycle.

| Metric (lower is better) | Raw LightGBM baseline | Tuned LightGBM |
|---|---:|---:|
| RMSE (cycles) | 20.10 | **19.05** |
| MAE (cycles) | 15.19 | **14.25** |
| C-MAPSS penalty | 765.44 | **736.96** |

The number I wouldn't skip: engine 41 had **18 cycles** left and the model predicted **71.06**. That's why the table includes the C-MAPSS score, which penalizes giving an engine too much time more than giving it too little. These results are for FD001 only.

## How it works

```mermaid
flowchart LR
    Data["FD001 sensor readings"] --> Split["Split by engine"]
    Split --> RUL["LightGBM: cycles left"]
    Split --> Anomaly["Isolation Forest: unusual readings"]
    RUL --> MLflow["MLflow: runs and models"]
```

- **Split by engine, not by row.** Cycles 50 and 51 from the same engine are likely to look alike. Putting one in training and the other in validation would make the model look better than it is on a new engine. The split is 80 training engines and 20 different validation engines.
- **More features didn't clearly help.** The first baseline predicts the training average. The next two use LightGBM: one gets the current cycle and readings; the other also gets rolling averages, lags and slopes. The raw inputs won the tuning search across grouped folds within the 80 training engines, so that's what the tuned model uses.
- **Anomaly score is a separate signal.** The forest fits on the first 30 cycles of the training engines. On all 20 held-out engines, the median score was higher near failure than early on. That was a sanity check, not a calibrated alert or probability of failure.

## What the API does

| Endpoint | What happens |
|---|---|
| `GET /api/health` | Shows whether the configured models are ready. |
| `POST /api/predict` | Saves a reading and scores it using that engine's history. The default setup needs six consecutive cycles, including the current one. If a cycle is missing, the API returns `insufficient_data` and skips prediction. |
| `POST /api/predict/batch` | Scores the latest stored reading for each active engine using the same rules. |
| `POST /api/alerts/{id}/feedback` | Saves `real_issue` or `false_alarm` with an optional note and acknowledges the alert. A repeat submission doesn't overwrite the first verdict. |

A completed prediction includes the RUL estimate, a 30-cycle failure score, an anomaly score, and the top SHAP contributions. SQLite stores the result and the model version. The failure score is not a calibrated probability, and SHAP explains what moved the estimate, not which part failed.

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

From the repo root, with `MLFLOW_TRACKING_URI` still set to the local SQLite database, build the feature pipeline and anomaly detector, then train the classifier:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from predictive_maintenance.features.pipeline import build_pipeline; build_pipeline(Path('data/raw/cmapss'), Path('models/feature_pipeline.pkl'))"
.\.venv\Scripts\python.exe -c "from pathlib import Path; from predictive_maintenance.models.anomaly import build_anomaly_detector; build_anomaly_detector(Path('data/raw/cmapss'), Path('models/anomaly_detector.pkl'))"
.\.venv\Scripts\python.exe -m predictive_maintenance.models.train_failure_classifier
```

Replace the two run ID placeholders with IDs from your own MLflow database. The RUL example uses the tuned run so a fresh clone doesn't need a registry alias. Without an override, the app looks for `models:/fd001-rul@production`.

```powershell
$env:RUL_MODEL_URI = 'runs:/<tuned-run-id>/model'
$env:FAILURE_MODEL_URI = 'runs:/<classifier-run-id>/model'
$env:DATABASE_URL = 'sqlite:///./predictive_maintenance.db'
.\.venv\Scripts\python.exe -m uvicorn predictive_maintenance.serving.main:app --host 127.0.0.1 --port 8000
```

Open [the local API docs](http://127.0.0.1:8000/docs) and check `/api/health` first. To try online scoring, POST six consecutive readings from one engine with `unit_id`, `cycle`, three `op_settings`, and 21 `sensors` in dataset column order. The first five requests build history; the sixth can return a prediction. Then try batch scoring against your stored readings. The app database is separate from MLflow's database.

## Where to start in the code

- [Exploratory notebook](notebooks/00_eda.ipynb): sensor trends and engine lifetimes.
- [Data split](src/predictive_maintenance/data/split.py) and [feature pipeline](src/predictive_maintenance/features/pipeline.py): how readings become model inputs.
- [Tuning](src/predictive_maintenance/models/tune_rul.py) and [error analysis](src/predictive_maintenance/evaluation/error_analysis.py): how models are compared and where they miss.
- [Anomaly detector](src/predictive_maintenance/models/anomaly.py): the separate early-life reference model.
- [Prediction routes](src/predictive_maintenance/serving/prediction.py) and [operator feedback](src/predictive_maintenance/serving/feedback.py): how scores and verdicts reach SQLite.

## What's next

- Add Evidently drift checks and a small Streamlit dashboard for predictions, alerts, and operator feedback. Drift should prompt a review, not automatically replace the model.
- Harden and deploy the demo. The current API is meant for local use and does not authenticate operators.

