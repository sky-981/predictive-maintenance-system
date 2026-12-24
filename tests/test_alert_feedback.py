import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from predictive_maintenance.db.readings import (
    Alert,
    Feedback,
    StoredPrediction,
    open_reading_store,
    save_and_read_history,
    save_predictions,
)
from predictive_maintenance.serving.feedback import router


@pytest.mark.parametrize("verdict,note", [("real_issue", "seal wear found"), ("false_alarm", None)])
def test_feedback_acknowledges_an_alert_once(tmp_path, verdict, note):
    engine = open_reading_store(f"sqlite:///{(tmp_path / 'feedback.db').as_posix()}")
    try:
        save_and_read_history(engine, 1, 6, [0.0] * 24, 5)
        save_predictions(engine, [StoredPrediction(
            unit_id=1, cycle=6, model_version="models:/demo/1", predicted_rul=15.0,
            failure_prob=0.2, anomaly_score=0.4, shap_top=[],
        )])
        with Session(engine) as session:
            alert_id = session.scalars(select(Alert.id)).one()
        app = FastAPI()
        app.state.database = engine
        app.include_router(router)
        with TestClient(app) as client:
            path = f"/api/alerts/{alert_id}/feedback"
            assert client.post(path, json={"verdict": "unknown"}).status_code == 422
            missing = client.post("/api/alerts/999/feedback", json={"verdict": verdict})
            assert missing.status_code == 404
            response = client.post(path, json={"verdict": verdict, "note": note})
            assert response.status_code == 201
            assert response.json() == {
                "alert_id": alert_id, "status": "acknowledged", "verdict": verdict, "note": note,
            }
            assert client.post(path, json={"verdict": verdict}).status_code == 409
            app.state.database = None
            assert client.post(path, json={"verdict": verdict}).status_code == 503
        with Session(engine) as session:
            stored = session.scalars(select(Feedback)).one()
            assert (stored.alert_id, stored.verdict, stored.note) == (alert_id, verdict, note)
            assert session.scalars(select(Alert)).one().status == "acknowledged"
    finally:
        engine.dispose()
