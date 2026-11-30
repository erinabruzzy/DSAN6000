"""Tests for analysis.py: the fail-safe checks, the numbers, and the summaries."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.oneway import anova_oneway

from analysis import (
    CATEGORICAL,
    DAILY,
    MEASURES,
    METHOD_LIST,
    METHODS,
    NUMERIC,
    DateRange,
    check,
    daily_data,
    parse_ranges,
    range_label,
    record_data,
    run,
    to_markdown,
)

CENSUS = MEASURES["individuals"]
INTAKES = MEASURES["intakes_per_day"]
AGE = MEASURES["age"]
REASON = MEASURES["presenting_reason"]

A = DateRange(date(2026, 9, 1), date(2026, 10, 30))
B = DateRange(date(2026, 7, 1), date(2026, 8, 29))
C = DateRange(date(2026, 5, 1), date(2026, 6, 29))
OVERLAPS_A = DateRange(date(2026, 10, 1), date(2026, 11, 15))


def series(start="2026-01-01", end="2026-11-26", seed=0, slope=0.0, weekly=None, level=1000.0, walk=False):
    """Daily values; `walk` makes each day build on the last, like the real census."""
    days = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 10, len(days))
    values = level + slope * np.arange(len(days)) + (np.cumsum(noise) if walk else noise)
    if weekly is not None:
        values = values + np.array([weekly[d.dayofweek] for d in days])
    return pd.Series(values, index=days)


def problems_text(problems):
    return " ".join(p.text for p in problems)


def numeric_table(groups: dict[str, dict[float, int]]) -> pd.DataFrame:
    rows = [
        {"group": group, "value": value, "count": count}
        for group, counts in groups.items()
        for value, count in counts.items()
    ]
    return pd.DataFrame(rows)


# --- Selection ---------------------------------------------------------------


def test_parse_ranges_catches_incomplete_and_reversed_ranges():
    ranges, problems = parse_ranges([(A.start, A.end), (date(2026, 1, 1),), (B.end, B.start)])
    assert ranges == [A]
    text = problems_text(problems)
    assert "Range B has no end date" in text and "Range C starts after it ends" in text
    assert parse_ranges([])[1]  # no ranges
    assert parse_ranges([(A.start, A.end)] * 7)[1]  # too many


def test_every_technique_is_described():
    assert len(METHOD_LIST) == 10 and len({m.name for m in METHOD_LIST}) == 10
    for method in METHOD_LIST:
        text = method.description()
        assert method.question in text
        assert all(part in text for part in ["**Needs:**", "**Assumes:**", "**How to read it:**"])


def test_measures_cover_both_sources_and_every_kind():
    kinds = {(m.source, m.kind) for m in MEASURES.values()}
    assert kinds == {("census", DAILY), ("intakes", DAILY), ("intakes", NUMERIC), ("intakes", CATEGORICAL)}
    assert len([m for m in MEASURES.values() if m.source == "census"]) == 10


# --- The fail-safe -----------------------------------------------------------


def test_technique_must_fit_the_measure_type():
    ages = record_data(AGE, numeric_table({range_label(0, A): {30: 10, 40: 10}}), [A], (B.start, A.end))
    assert "needs a daily count" in problems_text(check("trend", ages))
    census = daily_data(CENSUS, series(), [A, B])
    assert "categorical field" in problems_text(check("chi_square", census))
    reasons = record_data(REASON, pd.DataFrame({"group": [range_label(0, A)], "value": ["Eviction"], "count": [5]}), [A], None)
    assert "Category breakdown" in check("welch_t", reasons)[0].fix


def test_group_counts_and_overlap():
    three = daily_data(CENSUS, series(), [A, B, C])
    assert "exactly two groups" in problems_text(check("welch_t", three))
    one = daily_data(CENSUS, series(), [A])
    assert "at least two groups" in problems_text(check("kruskal", one))
    overlapping = daily_data(CENSUS, series(), [A, OVERLAPS_A])
    assert "Ranges A and B overlap" in problems_text(check("welch_t", overlapping))
    assert check("describe", overlapping) == []  # describing overlapping ranges is fine


def test_empty_and_small_groups():
    outside = DateRange(date(2020, 1, 1), date(2020, 3, 1))
    data = daily_data(CENSUS, series(), [A, outside])
    problems = check("welch_t", data)
    assert "Range B (Jan 1, 2020 – Mar 1, 2020) has no data" in problems_text(problems)
    assert "The data cover Jan 1, 2026 – Nov 26, 2026" in problems[0].fix
    short = DateRange(date(2026, 11, 1), date(2026, 11, 3))
    assert "has only 3 days" in problems_text(check("welch_t", daily_data(CENSUS, series(), [short, B])))
    assert "needs at least 14" in problems_text(check("trend", daily_data(CENSUS, series(), [short])))


def test_no_variation():
    flat = pd.Series(500.0, index=pd.date_range("2026-01-01", "2026-11-26"))
    data = daily_data(CENSUS, flat, [A, B])
    assert "no variation" in problems_text(check("welch_t", data))
    assert "no differences to rank" in problems_text(check("mann_whitney", data))
    assert "can't weigh it" in problems_text(check("welch_anova", data))
    assert "no trend to fit" in problems_text(check("trend", data))
    assert "never moves away" in problems_text(check("weekday", data))


def test_chi_square_needs_enough_records_and_two_categories():
    sparse = pd.DataFrame(
        {
            "group": [range_label(0, A)] * 3 + [range_label(1, B)] * 3,
            "value": ["Eviction", "Overcrowding", "Domestic violence"] * 2,
            "count": [3, 1, 1, 2, 1, 0],
        }
    )
    assert "expected counts are below 5" in problems_text(check("chi_square", record_data(REASON, sparse, [A, B], None)))
    single = pd.DataFrame({"group": [range_label(0, A), range_label(1, B)], "value": ["Emergency Shelter"] * 2, "count": [50, 60]})
    program = record_data(MEASURES["program_type"], single, [A, B], None)
    assert "Only one category" in problems_text(check("chi_square", program))


def test_correlation_checks():
    census = daily_data(CENSUS, series(), [A])
    assert "needs a second measure" in problems_text(check("correlation", census))
    assert check("correlation", census, check_second=False) == []
    assert "Both measures" in problems_text(check("correlation", census, daily_data(CENSUS, series(), [A])))
    few = daily_data(INTAKES, series("2026-10-25", "2026-10-30"), [A])
    assert "only 6 days" in problems_text(check("correlation", census, few))


def test_weekday_needs_each_weekday_twice():
    data = daily_data(CENSUS, series(), [DateRange(date(2026, 9, 1), date(2026, 9, 14))])
    assert "fewer than 2 days" in problems_text(check("weekday", data))


def test_compare_by_checks():
    table = pd.DataFrame(
        {"group": [f"type {i}" for i in range(9)], "value": [30.0] * 9, "count": [10] * 9}
    )
    many = record_data(AGE, table, [A], None, compare_key="household_type")
    assert "comparisons are limited to 8" in problems_text(check("kruskal", many))
    same = record_data(REASON, pd.DataFrame({"group": ["Eviction"], "value": ["Eviction"], "count": [5]}), [A], None, compare_key="presenting_reason")
    assert "its own categories" in problems_text(check("distribution", same))


def test_every_runnable_combination_runs():
    """If check() passes, run() must succeed (the page never shows a traceback)."""
    census = daily_data(CENSUS, series(), [A, B])
    intakes = daily_data(INTAKES, series(seed=1, level=40), [A, B])
    rng = np.random.default_rng(2)
    ages = record_data(
        AGE,
        numeric_table(
            {
                range_label(0, A): dict(zip(range(18, 70), rng.integers(1, 30, 52))),
                range_label(1, B): dict(zip(range(18, 70), rng.integers(1, 30, 52))),
            }
        ),
        [A, B],
        (B.start, A.end),
    )
    reasons = record_data(
        REASON,
        pd.DataFrame(
            {
                "group": [range_label(0, A)] * 3 + [range_label(1, B)] * 3,
                "value": ["Eviction", "Overcrowding", None] * 2,
                "count": [120, 80, 10, 90, 110, 12],
            }
        ),
        [A, B],
        (B.start, A.end),
    )
    ran = set()
    for data in [census, intakes, ages, reasons]:
        for key in METHODS:
            second = intakes if key == "correlation" else None
            if not check(key, data, second):
                result = run(key, data, second)
                assert result.overview and result.tables
                ran.add(key)
    assert ran == set(METHODS)


# --- Numbers and summaries ---------------------------------------------------


def test_welch_t_matches_scipy_and_names_the_selection():
    data = daily_data(CENSUS, series(seed=3, slope=0.5, walk=True), [A, B])
    a = data.daily.loc[data.daily["group"] == data.groups[0], "value"]
    b = data.daily.loc[data.daily["group"] == data.groups[1], "value"]
    result = run("welch_t", data)
    expected = stats.ttest_ind(a, b, equal_var=False)
    assert result.stats["t"] == pytest.approx(expected.statistic)
    assert result.stats["p"] == pytest.approx(expected.pvalue)
    text = " ".join(result.overview)
    assert "range A (Sep 1, 2026 – Oct 30, 2026)" in text and "range B (Jul 1, 2026 – Aug 29, 2026)" in text
    assert "higher" in text and "statistically significant" in text
    # Daily census values are strongly autocorrelated; the summary says so.
    assert any("autocorrelation" in caveat for caveat in result.caveats)


def test_rank_tests_and_anova_match_libraries():
    data = daily_data(CENSUS, series(seed=4, slope=0.3), [A, B, C])
    arrays = [data.daily.loc[data.daily["group"] == g, "value"].to_numpy() for g in data.groups]
    kruskal = run("kruskal", data)
    assert kruskal.stats["h"] == pytest.approx(stats.kruskal(*arrays).statistic)
    anova = run("welch_anova", data)
    assert anova.stats["f"] == pytest.approx(anova_oneway(arrays, use_var="unequal").statistic)
    assert "pairwise comparisons" in " ".join(anova.overview)  # three groups: Holm pairwise
    two = daily_data(CENSUS, series(seed=4, slope=0.3), [A, B])
    u = stats.mannwhitneyu(arrays[0], arrays[1], alternative="two-sided")
    assert run("mann_whitney", two).stats["u"] == pytest.approx(u.statistic)
    # Welch's ANOVA with two groups is Welch's t-test.
    assert run("welch_anova", two).stats["p"] == pytest.approx(run("welch_t", two).stats["p"])


def test_record_counts_expand_to_the_same_answer_as_raw_values():
    ages_a = [20] * 30 + [30] * 20 + [40] * 10
    ages_b = [25] * 10 + [35] * 30 + [45] * 25
    table = numeric_table({range_label(0, A): {20: 30, 30: 20, 40: 10}, range_label(1, B): {25: 10, 35: 30, 45: 25}})
    table = pd.concat([table, pd.DataFrame([{"group": range_label(0, A), "value": None, "count": 4}])])
    data = record_data(AGE, table, [A, B], (B.start, A.end))
    assert data.missing == 4
    result = run("welch_t", data)
    assert result.stats["t"] == pytest.approx(stats.ttest_ind(ages_a, ages_b, equal_var=False).statistic)
    assert "4 records with no age were left out." in result.caveats
    assert "synthetic" in result.caveats[0]


def test_trend_recovers_the_slope():
    data = daily_data(CENSUS, series(seed=5, slope=2.0), [A])
    result = run("trend", data)
    per30 = result.stats["trends"].at[0, "per30"]
    assert per30 == pytest.approx(60, rel=0.1)
    assert "rose by about" in result.overview[0] and "statistically significant" in result.overview[0]


def test_weekday_finds_the_busy_day():
    weekly = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 80, 6: -40}
    data = daily_data(INTAKES, series(seed=6, weekly=weekly), [DateRange(date(2026, 6, 1), date(2026, 10, 31))])
    result = run("weekday", data)
    assert "highest on Saturdays" in result.overview[0] and "lowest on Sundays" in result.overview[0]
    assert result.stats["p"] < 0.001


def test_correlation_separates_shared_trends_from_daily_links():
    trend_one = series(seed=7, slope=1.0)
    trend_two = series(seed=8, slope=1.0)
    data = daily_data(CENSUS, trend_one, [A])
    other = daily_data(INTAKES, trend_two, [A])
    result = run("correlation", data, other)
    paired = pd.concat([trend_one, trend_two], axis=1).loc["2026-09-01":"2026-10-30"]
    assert result.stats["rho"] == pytest.approx(stats.spearmanr(paired[0], paired[1]).statistic)
    assert "share a longer-term trend" in " ".join(result.overview)


def test_chi_square_matches_scipy_and_points_to_the_cells():
    observed = {range_label(0, A): {"Eviction": 300, "Overcrowding": 100}, range_label(1, B): {"Eviction": 150, "Overcrowding": 250}}
    table = pd.DataFrame(
        [{"group": g, "value": c, "count": n} for g, counts in observed.items() for c, n in counts.items()]
    )
    result = run("chi_square", record_data(REASON, table, [A, B], (B.start, A.end)))
    chi2 = stats.chi2_contingency([[300, 100], [150, 250]], correction=False)[0]
    assert result.stats["chi2"] == pytest.approx(chi2)
    text = " ".join(result.overview)
    assert "differs" in text and "“Eviction” was more common in range A" in text


def test_chi_square_flags_significant_but_negligible_differences():
    observed = {range_label(0, A): {"Yes": 50_500, "No": 49_500}, range_label(1, B): {"Yes": 49_500, "No": 50_500}}
    table = pd.DataFrame(
        [{"group": g, "value": c, "count": n} for g, counts in observed.items() for c, n in counts.items()]
    )
    result = run("chi_square", record_data(MEASURES["housing_eligibility_verified"], table, [A, B], None))
    assert result.stats["p"] < 0.05 and any("negligible in size" in c for c in result.caveats)


def test_distribution_by_compare_field():
    table = pd.DataFrame(
        {
            "group": ["Single adult", "Single adult", "Family with children", "Family with children", None],
            "value": ["Eviction", "Overcrowding", "Eviction", "Overcrowding", "Eviction"],
            "count": [100, 40, 30, 70, 5],
        }
    )
    data = record_data(REASON, table, [A], None, compare_key="household_type")
    assert data.groups == ["Single adult", "Family with children", "Not recorded"]
    result = run("distribution", data)
    shares = result.stats["shares"]
    assert shares.groupby("group")["share"].sum().tolist() == pytest.approx([1, 1, 1])
    assert "household type “Single adult”" in " ".join(result.overview)
    assert any("pools the records from range A" in c for c in result.caveats)


def test_partial_coverage_is_stated():
    data = daily_data(CENSUS, series(end="2026-10-15"), [A])
    result = run("describe", data)
    assert any("runs past the data" in c and "only 45 of its 60 days" in c for c in result.caveats)


def test_markdown_download():
    data = daily_data(CENSUS, series(walk=True), [A, B])
    result = run("welch_t", data)
    text = to_markdown(result, ["Measure: Total individuals", "Range A: Sep 1, 2026 – Oct 30, 2026"])
    assert text.startswith("# Difference in average total individuals")
    assert "## Selection" in text and "## Summary" in text and "## Keep in mind" in text
    assert "| Statistic | Value |" in text
