from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from predictive_maintenance.features.engineer import FeatureConfig
from predictive_maintenance.features.pipeline import FeaturePipeline
from predictive_maintenance.serving import main


@pytest.mark.parametrize("model_available,pipeline_available", [(True, True), (False, True),
                                                               (True, False)])
def test_health_reports_startup_artifacts(monkeypatch, model_available, pipeline_available):
    pipeline = FeaturePipeline()
    pipeline.config = FeatureConfig()
    model_loader = Mock(
        return_value=object(), side_effect=None if model_available else RuntimeError("no model")
    )
    pipeline_loader = Mock(return_value=pipeline if pipeline_available else FeaturePipeline())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///test.db")
    monkeypatch.setenv("RUL_MODEL_URI", "models:/test@production")
    monkeypatch.setenv("FEATURE_PIPELINE_PATH", "test.pkl")
    monkeypatch.delenv("FAILURE_MODEL_URI", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    tracking = Mock()
    monkeypatch.setattr(main.mlflow, "set_tracking_uri", tracking)
    monkeypatch.setattr(main, "load_model", model_loader)
    monkeypatch.setattr(main.joblib, "load", pipeline_loader)

    with TestClient(main.app) as client:
        response = client.get("/api/health")
        ready = model_available and pipeline_available
        assert response.status_code == (200 if ready else 503)
        assert response.json() == {
            "status": "ok" if ready else "degraded",
            "model": "loaded" if model_available else "unavailable",
            "feature_pipeline": "loaded" if pipeline_available else "unavailable",
        }
    tracking.assert_called_once_with("sqlite:///test.db")
    model_loader.assert_called_once_with("models:/test@production")
    pipeline_loader.assert_called_once_with("test.pkl")
