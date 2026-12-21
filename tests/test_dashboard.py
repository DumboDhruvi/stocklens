"""Smoke tests for the StockLens Streamlit dashboard (app.py)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_stocklens_dashboard_loads_without_errors() -> None:
    """Dashboard should render offline synthetic data, charts, and forecast cleanly."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()

    assert not at.exception, f"Dashboard raised an exception: {at.exception}"
    assert len(at.title) == 1
    assert "StockLens" in at.title[0].value
    assert len(at.tabs) == 4

    metric_labels = [m.label for m in at.metric]
    assert "RSI (14)" in metric_labels
    assert "Next-Day Forecast" in metric_labels
