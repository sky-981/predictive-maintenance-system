import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import joblib
import mlflow
from fastapi import FastAPI, Response, status
from mlflow.lightgbm import load_model as load_lightgbm_model
from mlflow.pyfunc import load_model

from predictive_maintenance.core.errors import register_error_handlers
from predictive_maintenance.db.readings import open_reading_store
from predictive_maintenance.explain.shap_explainer import RULExplainer
from predictive_maintenance.features.pipeline import FeaturePipeline
from predictive_maintenance.models.anomaly import AnomalyDetector
from predictive_maintenance.serving.feedback import router as feedback_router
from predictive_maintenance.serving.prediction import router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = None
    app.state.feature_pipeline = None
    app.state.online = None
    app.state.database = None
    engine = None
    model_uri = os.environ.get("RUL_MODEL_URI", "models:/fd001-rul@production")

    try:
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
        app.state.model = load_model(model_uri)
    except Exception:
        logger.exception("could not load the RUL model")

    try:
        path = os.environ.get("FEATURE_PIPELINE_PATH", "models/feature_pipeline.pkl")
        pipeline = joblib.load(path)
        if not isinstance(pipeline, FeaturePipeline) or pipeline.config is None:
            raise ValueError("expected a fitted feature pipeline artifact")
        app.state.feature_pipeline = pipeline
    except Exception:
        logger.exception("could not load the feature pipeline")

    classifier_uri = os.environ.get("FAILURE_MODEL_URI")
    app.state.online_requested = bool(classifier_uri)
    database_url = os.environ.get("DATABASE_URL")
    if database_url or classifier_uri:
        try:
            engine = open_reading_store(database_url or "sqlite:///./predictive_maintenance.db")
            app.state.database = engine
        except Exception:
            logger.exception("could not initialize the alert and prediction database")

    if (
        classifier_uri and engine is not None
        and app.state.model is not None and app.state.feature_pipeline is not None
    ):
        try:
            pinned_uri = model_uri
            if model_uri.startswith("models:/") and "@" in model_uri:
                name, alias = model_uri.removeprefix("models:/").rsplit("@", 1)
                version = mlflow.MlflowClient().get_model_version_by_alias(name, alias).version
                pinned_uri = f"models:/{name}/{version}"
            rul = load_lightgbm_model(pinned_uri)
            classifier = load_lightgbm_model(classifier_uri)
            anomaly_path = os.environ.get("ANOMALY_MODEL_PATH", "models/anomaly_detector.pkl")
            anomaly = joblib.load(anomaly_path)
            if not isinstance(anomaly, AnomalyDetector) or not hasattr(classifier, "predict_proba"):
                raise ValueError("expected fitted anomaly detector and failure classifier")
            explainer = RULExplainer(rul)
            app.state.online = (engine, app.state.feature_pipeline, rul, classifier, anomaly,
                                explainer, pinned_uri)
        except Exception:
            logger.exception("could not initialize online prediction")

    try:
        yield
    finally:
        if engine is not None:
            engine.dispose()


app = FastAPI(title="Predictive Maintenance", lifespan=lifespan)
register_error_handlers(app)
app.include_router(router)
app.include_router(feedback_router)


@app.get("/api/health", responses={503: {"description": "Serving artifacts unavailable"}})
def health(response: Response) -> dict[str, str]:
    model_ready = app.state.model is not None
    pipeline_ready = app.state.feature_pipeline is not None
    online_ready = not app.state.online_requested or app.state.online is not None
    ready = model_ready and pipeline_ready and online_ready
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    body = {
        "status": "ok" if ready else "degraded",
        "model": "loaded" if model_ready else "unavailable",
        "feature_pipeline": "loaded" if pipeline_ready else "unavailable",
    }
    if app.state.online_requested:
        body["online_prediction"] = "loaded" if online_ready else "unavailable"
    return body
