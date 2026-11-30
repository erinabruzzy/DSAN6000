import urllib.error

import pandas as pd
import pytest

from etl import open_data


def test_fetch_dataset_retries_connection_reset(monkeypatch):
    calls = []
    delays = []

    def read_csv(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise urllib.error.URLError(ConnectionResetError(104, "Connection reset"))
        return pd.DataFrame({"date": ["2026-11-30"]})

    monkeypatch.setattr(open_data.pd, "read_csv", read_csv)
    monkeypatch.setattr(open_data.time, "sleep", delays.append)

    rows = open_data.fetch_dataset("https://example.test/data.csv", "date", ["date"])

    assert rows["date"].tolist() == ["2026-11-30"]
    assert len(calls) == 2
    assert delays == [open_data.RETRY_DELAY_SECONDS]


def test_fetch_dataset_retries_server_error(monkeypatch):
    calls = []

    def read_csv(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(url, 503, "Unavailable", hdrs=None, fp=None)
        return pd.DataFrame({"date": ["2026-11-30"]})

    monkeypatch.setattr(open_data.pd, "read_csv", read_csv)
    monkeypatch.setattr(open_data.time, "sleep", lambda _: None)

    rows = open_data.fetch_dataset("https://example.test/data.csv", "date", ["date"])

    assert rows["date"].tolist() == ["2026-11-30"]
    assert len(calls) == 2


def test_fetch_dataset_does_not_retry_not_found(monkeypatch):
    calls = []

    def read_csv(url, **kwargs):
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)

    monkeypatch.setattr(open_data.pd, "read_csv", read_csv)

    with pytest.raises(urllib.error.HTTPError, match="404"):
        open_data.fetch_dataset("https://example.test/missing.csv", "date", ["date"])

    assert len(calls) == 1
