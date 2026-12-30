"""Headless Streamlit AppTest smoke test for the unified AtmoGuard-AI dashboard."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_unified_dashboard_renders_cleanly() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception, f"AtmoGuard-AI dashboard raised exceptions: {at.exception}"
    assert len(at.title) == 1
    assert "AtmoGuard-AI" in at.title[0].value
    assert len(at.metric) >= 4
