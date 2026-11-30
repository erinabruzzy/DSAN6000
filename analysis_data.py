"""Spark aggregations behind the Analysis page.

Each function returns a small pandas table: counts per day, or counts per
(group, value). Individual intake records never leave Spark.
"""

from __future__ import annotations

from functools import reduce
from operator import or_

import pandas as pd
from pyspark.sql import Column, DataFrame, functions as F

from analysis import DateRange, range_label


def _synthetic(records: DataFrame, household: str | None) -> DataFrame:
    # Keep the guard from the ETL: non-synthetic rows never reach an analysis.
    records = records.filter(F.col("synthetic_data") == F.lit(True))
    if household is not None:
        records = records.filter(F.col("household_type") == F.lit(household))
    return records


def _in_range(date_range: DateRange, partitioned: bool) -> Column:
    condition = F.col("intake_date").between(F.lit(date_range.start), F.lit(date_range.end))
    if partitioned:
        # curated/intakes is partitioned by intake_month, so this lets Spark
        # skip every month folder outside the range.
        months = (f"{date_range.start:%Y-%m}", f"{date_range.end:%Y-%m}")
        condition = F.col("intake_month").between(*months) & condition
    return condition


def intake_daily_counts(records: DataFrame) -> pd.DataFrame:
    """Synthetic intake records per day and household type."""
    counts = (
        _synthetic(records, None)
        .groupBy("intake_date", "household_type")
        .agg(F.count(F.lit(1)).alias("count"))
        .toPandas()
    )
    counts["intake_date"] = pd.to_datetime(counts["intake_date"])
    return counts


def intake_series(counts: pd.DataFrame, household: str | None = None) -> pd.Series:
    """Intakes per day from intake_daily_counts, with 0 on days without records.

    Days between the first and last intake date with no records count as 0;
    days outside that span have no data.
    """
    if counts.empty:
        return pd.Series(dtype=float)
    days = pd.date_range(counts["intake_date"].min(), counts["intake_date"].max(), freq="D")
    rows = counts if household is None else counts.loc[counts["household_type"] == household]
    return rows.groupby("intake_date")["count"].sum().reindex(days, fill_value=0).astype(float)


def record_counts(
    records: DataFrame,
    field: str,
    ranges: list[DateRange],
    compare_by: str | None = None,
    household: str | None = None,
) -> pd.DataFrame:
    """Synthetic records per (group, value of `field`) as group, value, count.

    Groups are the date ranges, labeled as analysis.range_label does (a record
    in two overlapping ranges counts in both), or with `compare_by`, that
    field's values among records in any of the ranges.
    """
    base = _synthetic(records, household)
    partitioned = "intake_month" in records.columns
    if compare_by is None:
        parts = [
            base.filter(_in_range(date_range, partitioned))
            .groupBy(F.col(field).alias("value"))
            .agg(F.count(F.lit(1)).alias("count"))
            .withColumn("group", F.lit(range_label(index, date_range)))
            for index, date_range in enumerate(ranges)
        ]
        grouped = reduce(DataFrame.unionByName, parts)
    else:
        grouped = (
            base.filter(reduce(or_, [_in_range(r, partitioned) for r in ranges]))
            .groupBy(F.col(compare_by).cast("string").alias("group"), F.col(field).alias("value"))
            .agg(F.count(F.lit(1)).alias("count"))
        )
    table = grouped.select("group", "value", "count").toPandas()
    table["count"] = table["count"].astype(int)
    return table
