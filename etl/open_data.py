"""Download a whole NYC Open Data (Socrata) dataset as strings."""

import sys
import time
import urllib.error
from urllib.parse import urlencode

import pandas as pd

PAGE_SIZE = 50_000
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 1


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code == 429 or 500 <= error.code < 600
    if isinstance(error, urllib.error.URLError):
        return isinstance(error.reason, (TimeoutError, ConnectionError))
    return isinstance(error, (TimeoutError, ConnectionError))


def _read_page(url: str) -> pd.DataFrame:
    for attempt in range(MAX_RETRIES + 1):
        try:
            return pd.read_csv(url, dtype=str, keep_default_na=False)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == MAX_RETRIES or not _is_retryable(error):
                raise
            delay = RETRY_DELAY_SECONDS * (2**attempt)
            print(
                f"NYC Open Data request failed ({type(error).__name__}: {error}); "
                f"retrying in {delay}s ({attempt + 1}/{MAX_RETRIES}).",
                file=sys.stderr,
            )
            time.sleep(delay)
    raise RuntimeError("NYC Open Data request ended without a response.")


def fetch_dataset(api_url: str, order: str, expected_fields) -> pd.DataFrame:
    """Fetch every row as strings, retrying transient failures and paging large datasets."""
    pages = []
    offset = 0
    while True:
        query = urlencode({"$order": order, "$limit": PAGE_SIZE, "$offset": offset})
        page = _read_page(f"{api_url}?{query}")
        pages.append(page)
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
    rows = pd.concat(pages, ignore_index=True)

    missing = sorted(set(expected_fields) - set(rows.columns))
    if missing:
        raise SystemExit(f"The API response is missing expected fields: {missing}")
    if rows.empty:
        raise SystemExit("The API returned no rows; leaving S3 unchanged.")
    return rows
