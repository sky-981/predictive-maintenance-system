from typing import Literal

Severity = Literal["critical", "warning"]


def alert_for_rul(predicted_rul: float) -> tuple[Severity, str] | None:
    if predicted_rul < 10:
        return "critical", "Request an operator inspection before the next operating cycle."
    if predicted_rul < 30:
        return "warning", "Schedule a maintenance inspection within the next 10 cycles."
    return None
