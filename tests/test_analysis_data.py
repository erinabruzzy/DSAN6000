"""Tests for analysis_data.py's Spark aggregations on a few synthetic rows."""

import os
import sys
from datetime import date

import pandas as pd
import pytest
from pyspark.sql import SparkSession

from analysis import DateRange, range_label
from analysis_data import intake_daily_counts, intake_series, record_counts

ROWS = [
    # intake_id, synthetic_data, intake_date, household_type, age, presenting_reason
    ("1", True, date(2026, 9, 1), "Single adult", 30, "Eviction"),
    ("2", True, date(2026, 9, 1), "Family with children", 40, "Overcrowding"),
    ("3", True, date(2026, 9, 3), "Single adult", 30, None),
    ("4", True, date(2026, 10, 5), "Single adult", None, "Eviction"),
    ("5", False, date(2026, 9, 1), "Single adult", 99, "Eviction"),  # never counted
]
COLUMNS = ["intake_id", "synthetic_data", "intake_date", "household_type", "age", "presenting_reason"]
SEPT = DateRange(date(2026, 9, 1), date(2026, 9, 30))
FALL = DateRange(date(2026, 9, 1), date(2026, 10, 31))


@pytest.fixture(scope="module")
def records():
    # createDataFrame runs Python workers, which must match the driver's version.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master("local[1]")
        .appName("analysis-data-test")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield spark.createDataFrame(ROWS, COLUMNS)
    spark.stop()


def as_dict(table: pd.DataFrame) -> dict:
    return {(row.group, None if pd.isna(row.value) else row.value): row.count for row in table.itertuples()}


def test_daily_counts_fill_quiet_days_with_zero(records):
    counts = intake_daily_counts(records)
    assert counts["count"].sum() == 4  # the non-synthetic row is left out
    every = intake_series(counts)
    assert every.index.min() == pd.Timestamp("2026-09-01") and every.index.max() == pd.Timestamp("2026-10-05")
    assert every[pd.Timestamp("2026-09-01")] == 2 and every[pd.Timestamp("2026-09-02")] == 0
    families = intake_series(counts, "Family with children")
    assert families.sum() == 1 and len(families) == len(every)


def test_counts_by_overlapping_ranges(records):
    table = record_counts(records, "age", [SEPT, FALL])
    sept, fall = range_label(0, SEPT), range_label(1, FALL)
    assert as_dict(table) == {(sept, 30): 2, (sept, 40): 1, (fall, 30): 2, (fall, 40): 1, (fall, None): 1}


def test_counts_by_another_field_and_household(records):
    table = record_counts(records, "presenting_reason", [FALL], compare_by="household_type")
    assert as_dict(table) == {
        ("Single adult", "Eviction"): 2,
        ("Single adult", None): 1,
        ("Family with children", "Overcrowding"): 1,
    }
    singles = record_counts(records, "age", [FALL], household="Single adult")
    assert singles["count"].sum() == 3


def test_partitioned_table_gives_the_same_counts(records):
    """With intake_month present (as in curated/intakes), the month filter prunes but agrees."""
    from pyspark.sql import functions as F

    partitioned = records.withColumn("intake_month", F.date_format("intake_date", "yyyy-MM"))
    for compare_by in (None, "household_type"):
        plain = record_counts(records, "age", [SEPT, FALL], compare_by)
        pruned = record_counts(partitioned, "age", [SEPT, FALL], compare_by)
        assert as_dict(plain) == as_dict(pruned)
