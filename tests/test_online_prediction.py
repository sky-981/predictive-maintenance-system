from unittest.mock import Mock

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from predictive_maintenance.db.readings import (
    Alert,
    Equipment,
    StoredPrediction,
    open_reading_store,
    save_and_read_history,
)
from predictive_maintenance.features.engineer import FeatureConfig
from predictive_maintenance.features.pipeline import FeaturePipeline
from predictive_maintenance.serving.prediction import router


def test_prediction_waits_for_contiguous_history_from_the_same_engine(tmp_path):
    app = FastAPI()
    app.include_router(router)
    engine = open_reading_store(f"sqlite:///{(tmp_path / 'readings.db').as_posix()}")
    pipeline = FeaturePipeline()
    pipeline.config = FeatureConfig()
    rul = Mock()
    rul.predict.return_value = [42.0]
    classifier = Mock(feature_name_=["sensor_1_lag_5"])
    classifier.predict_proba.return_value = [[0.7, 0.3]]
    anomaly = Mock()
    anomaly.score.return_value = pd.Series([0.6], index=pd.MultiIndex.from_tuples([(1, 6)]))
    explainer = Mock(feature_names=["cycle", "sensor_1"])
    explainer.explain.return_value = [
        {"feature": "cycle", "direction": "decreases_rul", "shap_value": -1.0},
    ]
    online = (engine, pipeline, rul, classifier, anomaly, explainer, "models:/demo/1")
    app.state.online = online
    client = TestClient(app)

    def post(cycle, unit=1):
        return client.post("/api/predict", json={
            "unit_id": unit, "cycle": cycle, "op_settings": [0] * 3, "sensors": [cycle] * 21,
        })

    for cycle in (1, 2, 3, 5, 6, 7):
        assert post(cycle).json()["insufficient_data"]
    assert post(4, unit=2).json()["insufficient_data"]
    rul.predict.assert_not_called()
    assert post(4).json()["insufficient_data"]
    response = post(6)
    assert response.status_code == 200
    assert response.json() == {
        "unit_id": 1, "cycle": 6, "insufficient_data": False, "predicted_rul": 42.0,
        "failure_prob": 0.3, "anomaly_score": 0.6, "model_version": "models:/demo/1",
        "shap_top": [{"feature": "cycle", "direction": "decreases_rul", "shap_value": -1.0}],
    }
    assert classifier.predict_proba.call_args.args[0].iloc[0, 0] == 1
    assert client.post("/api/predict", json={"unit_id": 0}).status_code == 422

    for unit, cycles in [(2, range(1, 7)), (3, range(1, 7)), (4, range(1, 2))]:
        for cycle in cycles:
            save_and_read_history(engine, unit, cycle, [0.0] * 24, 5)
    with Session(engine) as session, session.begin():
        inactive = session.get(Equipment, 3)
        inactive.active = False
    anomaly.score.return_value = pd.Series(
        [0.6, 0.7], index=pd.MultiIndex.from_tuples([(1, 7), (2, 6)]),
    )
    rul.predict.side_effect = [[9.0], [19.0], [9.0], [19.0], [9.0], [5.0]]
    batch = client.post("/api/predict/batch")
    assert batch.status_code == 200
    assert [(row["unit_id"], row["cycle"], row["insufficient_data"]) for row in batch.json()] == [
        (1, 7, False), (2, 6, False), (4, 1, True),
    ]
    with Session(engine) as session:
        saved = session.scalars(select(StoredPrediction).order_by(StoredPrediction.id)).all()
        assert [(row.unit_id, row.cycle) for row in saved] == [(1, 6), (1, 7), (2, 6)]
        assert all(row.model_version == "models:/demo/1" for row in saved)
        assert saved[-1].shap_top[0]["feature"] == "cycle"
        alerts = session.scalars(select(Alert).order_by(Alert.unit_id)).all()
        assert [(row.unit_id, row.severity, row.status) for row in alerts] == [
            (1, "critical", "open"), (2, "warning", "open"),
        ]
        assert [row.prediction_id for row in alerts] == [saved[1].id, saved[2].id]
    assert client.post("/api/predict/batch").status_code == 200
    with Session(engine) as session:
        assert len(session.scalars(select(Alert)).all()) == 2
    assert client.post("/api/predict/batch").status_code == 200
    with Session(engine) as session:
        alerts = session.scalars(select(Alert).order_by(Alert.unit_id)).all()
        assert [row.severity for row in alerts] == ["critical", "critical"]
    app.state.online = None
    assert post(8).status_code == 503
    assert client.post("/api/predict/batch").status_code == 503
    engine.dispose()
