import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from predictive_maintenance.db.readings import (
    Alert,
    DriftReport,
    Equipment,
    Feedback,
    StoredPrediction,
)


def load_dashboard(database_url: str):
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite" or not url.database or not Path(url.database).is_file():
        raise ValueError("Set DATABASE_URL to an existing application SQLite file.")
    engine = create_engine(url)
    try:
        with Session(engine) as session:
            equipment = session.scalars(select(Equipment).order_by(Equipment.unit_id)).all()
            history: dict[int, dict[int, StoredPrediction]] = {}
            # keep the newest score per cycle; an old-cycle replay must not replace current RUL
            for row in session.scalars(select(StoredPrediction).order_by(StoredPrediction.id)):
                history.setdefault(row.unit_id, {})[row.cycle] = row
            alerts = session.scalars(
                select(Alert).where(Alert.status == "open").order_by(Alert.id.desc())
            ).all()
            feedback = session.scalars(select(Feedback).order_by(Feedback.created_at.desc())).all()
            drift = session.scalar(select(DriftReport).order_by(DriftReport.id.desc()).limit(1))
            return equipment, history, alerts, feedback, drift
    finally:
        engine.dispose()


def send_feedback(base_url: str, alert_id: int, verdict: str, note: str) -> None:
    request = Request(
        f"{base_url.rstrip('/')}/api/alerts/{alert_id}/feedback",
        data=json.dumps({"verdict": verdict, "note": note or None}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=5) as response:
            if response.status != 201:
                raise ValueError(f"Unexpected feedback response: HTTP {response.status}.")
    except HTTPError as exc:
        if exc.code == 409:
            raise ValueError("This alert was already acknowledged. Refresh the queue.") from exc
        raise ValueError(f"Feedback could not be saved (HTTP {exc.code}).") from exc
    except (TimeoutError, ConnectionError, URLError) as exc:
        message = "Could not confirm feedback. Refresh the alert queue before retrying."
        raise ValueError(message) from exc
