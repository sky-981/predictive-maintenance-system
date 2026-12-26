from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest

from predictive_maintenance.monitoring import dashboard_data


@pytest.mark.parametrize("error,message", [
    (TimeoutError(), "Refresh the alert queue before retrying"),
    (ConnectionResetError(), "Refresh the alert queue before retrying"),
    (URLError("connection refused"), "Refresh the alert queue before retrying"),
    (HTTPError("http://localhost", 409, "Conflict", {}, None), "already acknowledged"),
    (HTTPError("http://localhost", 503, "Unavailable", {}, None), "HTTP 503"),
])
def test_feedback_transport_errors_have_readable_messages(monkeypatch, error, message):
    transport = Mock(side_effect=error)
    monkeypatch.setattr(dashboard_data, "urlopen", transport)
    with pytest.raises(ValueError, match=message):
        dashboard_data.send_feedback("http://localhost:8000", 1, "false_alarm", "")
    transport.assert_called_once()
