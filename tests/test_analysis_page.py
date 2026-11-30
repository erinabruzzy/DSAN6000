"""The Analysis page's fail-safe for a missing source table (runs the page headlessly)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parents[1] / "pages" / "2_Analysis.py")


def test_missing_table_stops_with_instructions(tmp_path, monkeypatch):
    missing = str(tmp_path / "no_such_table")
    monkeypatch.setenv("DHS_DAILY_PATH", missing)
    app = AppTest.from_file(PAGE, default_timeout=300)
    app.run()
    assert not app.exception
    message = app.error[0].value
    assert "DHS daily census table is missing" in message and missing in message
    assert "dhs_daily_ingest.py" in message
    assert not app.subheader or "3. Technique" not in [s.value for s in app.subheader]
