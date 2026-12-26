from fastapi.testclient import TestClient

from predictive_maintenance.serving import prediction
from predictive_maintenance.serving.main import app


def test_nonfinite_sensor_returns_safe_validation_error():
    body = '{"unit_id":1,"cycle":1,"op_settings":[0,0,0],"sensors":[' + "0," * 20 + "1e999]}"
    client = TestClient(app)
    response = client.post(
        "/api/predict", content=body, headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"] == ["body", "sensors", 20]
    assert "input" not in error


def test_unexpected_prediction_error_has_no_internal_details(monkeypatch):
    def broken_prediction(_request):
        raise RuntimeError("private artifact path")

    monkeypatch.setattr(prediction, "get_online", broken_prediction)
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/api/predict/batch")
    assert response.status_code == 500
    assert response.json() == {"detail": "internal server error"}
