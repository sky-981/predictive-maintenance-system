import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from predictive_maintenance.data.load import OP_SETTING_COLUMNS, SENSOR_COLUMNS, load_train_data
from predictive_maintenance.data.split import apply_unit_split, assert_no_unit_overlap, split_units
from predictive_maintenance.db.readings import DriftReport, active_histories, open_reading_store

MIN_ROWS = 50
REVIEW_THRESHOLD = 0.30


def retrain_recommended(drift_share: float) -> bool:
    return drift_share > REVIEW_THRESHOLD


def record_drift(
    engine: Engine, reference: pd.DataFrame, current: pd.DataFrame, source: str,
) -> tuple[int, float]:
    if min(len(reference), len(current)) < MIN_ROWS:
        raise ValueError(f"drift comparisons need at least {MIN_ROWS} rows in each window")
    reference = reference.loc[:, SENSOR_COLUMNS]
    current = current.loc[:, SENSOR_COLUMNS]
    if not all(np.isfinite(frame.to_numpy(dtype=float)).all() for frame in (reference, current)):
        raise ValueError("drift windows must contain finite sensor readings")

    snapshot = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    report = json.loads(snapshot.json())
    summary = next(
        metric["value"] for metric in report["metrics"]
        if metric["metric_name"].startswith("DriftedColumnsCount(")
    )
    share = float(summary["share"])
    with Session(engine) as session, session.begin():
        entry = DriftReport(
            data_drift_score=share,
            prediction_drift_score=None,
            details={
                "source": source,
                "reference_rows": len(reference),
                "current_rows": len(current),
                "retrain_recommended": retrain_recommended(share),
                "review_threshold": REVIEW_THRESHOLD,
                "report": report,
            },
        )
        session.add(entry)
        session.flush()
        return entry.id, share


def run_drift(
    engine: Engine, data_dir: Path, lookback: int, *, simulate: bool,
) -> tuple[int, float]:
    if lookback < 1:
        raise ValueError("window cycles must be positive")
    data = load_train_data(data_dir, subset="FD001")
    split = split_units(data)
    assert_no_unit_overlap(split)
    train, validation = apply_unit_split(data, split)
    if simulate:
        current = validation.sort_values("cycle").groupby("unit_id").tail(lookback)
        source = "fd001_validation_replay"
    else:
        current = pd.DataFrame(
            [values[len(OP_SETTING_COLUMNS):]
             for _, _, history in active_histories(engine, lookback - 1)
             for _, values in history],
            columns=SENSOR_COLUMNS,
        )
        source = "stored_active_readings"
    return record_drift(engine, train, current, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare FD001 sensors with a recent window")
    parser.add_argument("--window-cycles", type=int, default=30)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    engine = open_reading_store(os.environ.get("DATABASE_URL", "sqlite:///./predictive_maintenance.db"))
    try:
        report_id, score = run_drift(
            engine, Path("data/raw/cmapss"), args.window_cycles, simulate=args.simulate,
        )
        print(f"Saved drift report {report_id}: {score:.1%} of sensor columns flagged")
        if retrain_recommended(score):
            print("Review recommended: check the data window before deciding whether to retrain.")
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    finally:
        engine.dispose()
