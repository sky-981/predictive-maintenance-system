from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest

from predictive_maintenance.db.readings import (
    DriftReport,
    StoredPrediction,
    open_reading_store,
    save_and_read_history,
    save_predictions,
)
from predictive_maintenance.monitoring import dashboard_data
from predictive_maintenance.serving.feedback import router


def test_dashboard_reviews_alerts_and_keeps_the_latest_cycle(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'dashboard.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    engine = open_reading_store(url)
    try:
        save_and_read_history(engine, 1, 6, [0.0] * 24, 5)
        save_predictions(engine, [
            StoredPrediction(
                unit_id=1, cycle=cycle, predicted_rul=rul, model_version="models:/demo/1",
                failure_prob=0.2, anomaly_score=0.4,
                shap_top=[{"feature": "sensor_1", "shap_value": -2.0}],
            )
            for cycle, rul in [(6, 18.0), (5, 40.0)]
        ])
        with Session(engine) as session, session.begin():
            session.add(DriftReport(data_drift_score=0.45, details={
                "source": "fixture", "retrain_recommended": True,
            }))
        api = FastAPI()
        api.state.database = engine
        api.include_router(router)
        with TestClient(api) as client:
            def post_feedback(_base_url, alert_id, verdict, note):
                response = client.post(f"/api/alerts/{alert_id}/feedback", json={
                    "verdict": verdict, "note": note or None,
                })
                assert response.status_code == 201

            monkeypatch.setattr(dashboard_data, "send_feedback", post_feedback)
            app_path = Path(__file__).resolve().parents[1] / "ui" / "app.py"
            app = AppTest.from_file(str(app_path), default_timeout=20).run()
            assert not app.exception
            assert app.dataframe[0].value.iloc[0]["Cycle"] == 6
            assert app.dataframe[0].value.iloc[0]["RUL estimate"] == 18.0
            assert app.metric[0].value == "45.0%"
            assert "Review recommended" in app.warning[0].value
            app.selectbox[2].set_value("false_alarm")
            app.text_area[0].set_value("No issue found")
            app.button[1].click().run()
            assert not app.exception
            assert any(item.value == "No open alerts." for item in app.info)
            assert any(item.value == "1/1" for item in app.metric)
    finally:
        engine.dispose()
