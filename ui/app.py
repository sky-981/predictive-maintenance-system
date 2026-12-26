import os

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from predictive_maintenance.alerting.rules import alert_for_rul
from predictive_maintenance.monitoring.dashboard_data import load_dashboard, send_feedback

st.title("Maintenance dashboard")
st.caption("Local FD001 demo. Model estimates are not maintenance instructions.")
st.button("Refresh")
if st.session_state.pop("feedback_saved", False):
    st.success("Feedback saved. Alert acknowledged.")

try:
    equipment, history, alerts, feedback, drift = load_dashboard(
        os.environ.get("DATABASE_URL", "sqlite:///./predictive_maintenance.db")
    )
except (ValueError, SQLAlchemyError):
    st.error("Could not read the application database. Check DATABASE_URL and start the API.")
    st.stop()

st.header("Fleet health")
fleet = []
for item in equipment:
    scores = history.get(item.unit_id, {})
    latest = scores[max(scores)] if scores else None
    if not item.active:
        status = "⚪ Inactive"
    elif latest is None:
        status = "⚪ No prediction"
    else:
        decision = alert_for_rul(latest.predicted_rul)
        status = {"critical": "🔴 Critical", "warning": "🟠 Warning"}.get(
            decision[0] if decision else "", "🟢 Healthy"
        )
    fleet.append({
        "Engine": item.unit_id, "Cycle": latest.cycle if latest else None,
        "RUL estimate": round(latest.predicted_rul, 2) if latest else None, "Status": status,
    })
if fleet:
    st.dataframe(fleet, hide_index=True)
else:
    st.info("No equipment yet. Send readings through the prediction API to start.")

st.header("Engine history")
if history:
    unit = st.selectbox("Engine", sorted(history))
    scores = history[unit]
    timeline = sorted(scores.values(), key=lambda row: row.cycle)
    st.line_chart(
        pd.DataFrame({"Cycle": [row.cycle for row in timeline],
                      "Estimated RUL": [row.predicted_rul for row in timeline]}),
        x="Cycle", y="Estimated RUL",
    )
    latest = timeline[-1]
    st.caption(f"Latest cycle: {latest.cycle}. RUL model: {latest.model_version}")
    if latest.shap_top:
        st.bar_chart(pd.DataFrame(latest.shap_top), x="feature", y="shap_value")
        st.caption("Signed SHAP contributions in cycles. This explains the model, not a fault.")
else:
    st.info("No completed predictions yet.")

st.header("Open alerts")
if alerts:
    st.dataframe([
        {"Alert": row.id, "Engine": row.unit_id, "Cycle": row.cycle,
         "Severity": row.severity, "Suggested inspection": row.recommended_action}
        for row in alerts
    ], hide_index=True)
    alert_id = st.selectbox("Alert to acknowledge", [row.id for row in alerts])
    with st.form("alert_feedback"):
        verdict = st.selectbox("Verdict", ["real_issue", "false_alarm"])
        note = st.text_area("Optional note", max_chars=1000)
        submitted = st.form_submit_button("Save feedback and acknowledge")
    if submitted:
        try:
            send_feedback(os.environ.get("API_BASE_URL", "http://127.0.0.1:8000"),
                          alert_id, verdict, note.strip())
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state["feedback_saved"] = True
            st.rerun()
else:
    st.info("No open alerts.")

st.header("Operator feedback")
if feedback:
    false_alarms = sum(row.verdict == "false_alarm" for row in feedback)
    st.metric("False alarms among reviewed alerts", f"{false_alarms}/{len(feedback)}")
    st.dataframe([
        {"Alert": row.alert_id, "Verdict": row.verdict, "Note": row.note}
        for row in feedback
    ], hide_index=True)
else:
    st.info("No verdicts recorded yet.")

st.header("Sensor drift")
if drift is None:
    st.info("No drift report has been saved yet.")
else:
    st.metric("Sensor columns flagged", f"{drift.data_drift_score:.1%}")
    st.caption(f"Source: {drift.details.get('source', 'unknown')} · Report {drift.id}")
    review = drift.details.get("retrain_recommended")
    if review is True:
        st.warning("Review recommended. No automatic retraining.")
    elif review is False:
        st.info("The review threshold was not crossed.")
    else:
        st.info("This report predates the review flag.")
