import pytest

from predictive_maintenance.alerting.rules import alert_for_rul


@pytest.mark.parametrize(("rul", "severity"), [
    (-1, "critical"), (9.9, "critical"), (10, "warning"),
    (29.9, "warning"), (30, None), (42, None),
])
def test_rul_alert_boundaries(rul, severity):
    decision = alert_for_rul(rul)
    assert (decision[0] if decision else None) == severity
    if decision:
        assert "inspection" in decision[1]
