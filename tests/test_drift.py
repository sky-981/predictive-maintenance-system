import pandas as pd
import pytest
from sqlalchemy.orm import Session

from predictive_maintenance.data.load import SENSOR_COLUMNS
from predictive_maintenance.db.readings import DriftReport, open_reading_store
from predictive_maintenance.monitoring.drift import record_drift


def test_evidently_results_are_saved_with_window_provenance(tmp_path):
    engine = open_reading_store(f"sqlite:///{(tmp_path / 'drift.db').as_posix()}")
    try:
        reference = pd.DataFrame({column: range(100) for column in SENSOR_COLUMNS})
        current = reference.assign(sensor_1=reference["sensor_1"] + 1000)
        report_id, score = record_drift(engine, reference, current, "fixture")
        assert score == pytest.approx(1 / len(SENSOR_COLUMNS))
        with Session(engine) as session:
            report = session.get(DriftReport, report_id)
            assert report.data_drift_score == score
            assert report.prediction_drift_score is None
            assert report.details["source"] == "fixture"
            assert report.details["current_rows"] == 100
        with pytest.raises(ValueError, match="at least 50 rows"):
            record_drift(engine, reference, current.head(4), "fixture")
    finally:
        engine.dispose()
