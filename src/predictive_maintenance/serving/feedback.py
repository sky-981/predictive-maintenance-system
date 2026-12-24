from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from sqlalchemy import update
from sqlalchemy.orm import Session

from predictive_maintenance.db.readings import Alert, Feedback

router = APIRouter()


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["real_issue", "false_alarm"]
    note: Annotated[str, Field(max_length=1000)] | None = None


class FeedbackResult(FeedbackInput):
    alert_id: int
    status: Literal["acknowledged"] = "acknowledged"


@router.post("/api/alerts/{alert_id}/feedback", status_code=201)
def submit_feedback(alert_id: PositiveInt, body: FeedbackInput, request: Request) -> FeedbackResult:
    engine = request.app.state.database
    if engine is None:
        raise HTTPException(status_code=503, detail="alert database unavailable")

    with Session(engine) as session, session.begin():
        # claim the open alert before writing feedback so retries cannot overwrite a verdict
        acknowledged = session.scalar(
            update(Alert).where(Alert.id == alert_id, Alert.status == "open")
            .values(status="acknowledged").returning(Alert.id)
        )
        if acknowledged is None:
            if session.get(Alert, alert_id) is None:
                raise HTTPException(status_code=404, detail="alert not found")
            raise HTTPException(status_code=409, detail="alert is no longer open")
        session.add(Feedback(alert_id=alert_id, verdict=body.verdict, note=body.note))

    return FeedbackResult(alert_id=alert_id, verdict=body.verdict, note=body.note)
