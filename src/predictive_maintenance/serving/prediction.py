from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveInt

from predictive_maintenance.data.load import CMAPSS_COLUMNS, OP_SETTING_COLUMNS, SENSOR_COLUMNS
from predictive_maintenance.db.readings import (
    StoredPrediction,
    active_histories,
    save_and_read_history,
    save_predictions,
)

router = APIRouter()


class SensorReading(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unit_id: PositiveInt
    cycle: PositiveInt
    op_settings: Annotated[
        list[FiniteFloat], Field(min_length=len(OP_SETTING_COLUMNS),
                                 max_length=len(OP_SETTING_COLUMNS))
    ]
    sensors: Annotated[
        list[FiniteFloat], Field(min_length=len(SENSOR_COLUMNS), max_length=len(SENSOR_COLUMNS))
    ]


class ShapFeature(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["increases_rul", "decreases_rul", "neutral"]


class Prediction(BaseModel):
    unit_id: int
    cycle: int
    insufficient_data: bool
    predicted_rul: float | None = None
    failure_prob: float | None = None
    anomaly_score: float | None = None
    shap_top: list[ShapFeature] | None = None
    model_version: str | None = None


def get_online(request: Request):
    online = request.app.state.online
    if online is None:
        raise HTTPException(status_code=503, detail="online prediction artifacts unavailable")
    return online


def history_lookback(pipeline) -> int:
    config = pipeline.config
    return max(*config.lags, config.slope_window - 1, max(config.rolling_windows) - 1, 4)


def score_history(
    online, unit_id: int, cycle: int, history: list[tuple[int, list[float]]], lookback: int,
) -> Prediction:
    _, pipeline, rul, classifier, anomaly, explainer, model_version = online
    if [number for number, _ in history] != list(range(cycle - lookback, cycle + 1)):
        return Prediction(unit_id=unit_id, cycle=cycle, insufficient_data=True)

    rows = pd.DataFrame(
        [[unit_id, number, *values] for number, values in history], columns=CMAPSS_COLUMNS,
    )
    features = pipeline.transform(rows).tail(1)
    rul_input = features.loc[:, explainer.feature_names]
    classifier_input = features.loc[:, classifier.feature_name_]
    return Prediction(
        unit_id=unit_id, cycle=cycle, insufficient_data=False, model_version=model_version,
        predicted_rul=float(rul.predict(rul_input, num_threads=2)[0]),
        failure_prob=float(np.asarray(classifier.predict_proba(
            classifier_input, validate_features=True, num_threads=2,
        ))[0, 1]),
        anomaly_score=float(anomaly.score(rows).loc[(unit_id, cycle)]),
        shap_top=[ShapFeature(**item) for item in explainer.explain(rul_input)],
    )


def store_results(online, predictions: list[Prediction]) -> None:
    save_predictions(online[0], [
        StoredPrediction(**prediction.model_dump(exclude={"insufficient_data"}))
        for prediction in predictions if not prediction.insufficient_data
    ])


@router.post("/api/predict", response_model_exclude_none=True)
def predict(reading: SensorReading, request: Request) -> Prediction:
    online = get_online(request)
    lookback = history_lookback(online[1])
    history = save_and_read_history(
        online[0], reading.unit_id, reading.cycle, reading.op_settings + reading.sensors, lookback,
    )
    result = score_history(online, reading.unit_id, reading.cycle, history, lookback)
    store_results(online, [result])
    return result


@router.post("/api/predict/batch", response_model_exclude_none=True)
def predict_batch(request: Request) -> list[Prediction]:
    online = get_online(request)
    lookback = history_lookback(online[1])
    results = [
        score_history(online, unit_id, cycle, history, lookback)
        for unit_id, cycle, history in active_histories(online[0], lookback)
    ]
    store_results(online, results)
    return results
