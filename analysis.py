"""Statistical analyses for the dashboard's Analysis page (no Streamlit, so testable).

The page builds an `AnalysisData` for one measure over the chosen date ranges,
asks `check` whether a technique can run on it (the fail-safe), and only calls
`run` when `check` finds no problems. `run` returns the numbers and a
plain-language summary written from them.

Per-record intake measures arrive as counts per (group, value), aggregated in
Spark by analysis_data.py, so individual records are never collected.
"""

from __future__ import annotations

import math
import string
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from records import escape_markdown

ALPHA = 0.05
MAX_RANGES = 6
MAX_GROUPS = 8
NOT_RECORDED = "Not recorded"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

CENSUS, INTAKES = "census", "intakes"
DAILY, NUMERIC, CATEGORICAL = "daily", "numeric", "categorical"
KIND_TEXT = {
    DAILY: "a daily count",
    NUMERIC: "a numeric field of each intake record",
    CATEGORICAL: "a categorical field of each intake record",
}


# --- Measures --------------------------------------------------------------


@dataclass(frozen=True)
class Measure:
    key: str  # curated column, or "intakes_per_day"
    label: str
    source: str  # CENSUS or INTAKES
    kind: str  # DAILY, NUMERIC, or CATEGORICAL
    unit: str = ""


CENSUS_MEASURES = [
    Measure(column, label, CENSUS, DAILY, "individuals")
    for column, label in {
        "individuals": "Total individuals",
        "adults": "Adults",
        "children": "Children",
        "single_adults": "Single adults",
        "single_adult_men": "Single adult men",
        "single_adult_women": "Single adult women",
        "family_individuals": "Individuals in families with children",
        "family_adults": "Adults in families with children",
        "family_children": "Children in families with children",
        "adult_family_individuals": "Individuals in adult families",
    }.items()
]
INTAKES_PER_DAY = Measure("intakes_per_day", "Intakes per day", INTAKES, DAILY, "intakes")
NUMERIC_FIELDS = {
    "age": ("Age", "years"),
    "children_count": ("Children per intake", "children"),
    "reported_housing_instability_days": ("Reported housing instability", "days"),
    "follow_up_days": ("Days until follow-up", "days"),
    "note_word_count": ("Intake note length", "words"),
}
CATEGORICAL_FIELDS = {
    "household_type": "Household type",
    "program_type": "Program type",
    "contact_type": "Contact type",
    "presenting_reason": "Presenting reason",
    "prior_living_situation_reported": "Prior living situation",
    "employment_status_reported": "Employment status",
    "income_status_reported": "Income status",
    "primary_barrier": "Primary barrier",
    "immediate_needs": "Immediate needs",
    "potential_referral": "Potential referral",
    "referral_status": "Referral status",
    "staff_role": "Staff role",
    "housing_eligibility_verified": "Housing eligibility verified",
}
INTAKE_MEASURES = [
    INTAKES_PER_DAY,
    *(Measure(k, label, INTAKES, NUMERIC, unit) for k, (label, unit) in NUMERIC_FIELDS.items()),
    *(Measure(k, label, INTAKES, CATEGORICAL) for k, label in CATEGORICAL_FIELDS.items()),
]
MEASURES = {measure.key: measure for measure in CENSUS_MEASURES + INTAKE_MEASURES}
DAILY_MEASURES = [measure for measure in MEASURES.values() if measure.kind == DAILY]


# --- Date ranges and the data for one analysis ------------------------------


@dataclass(frozen=True)
class DateRange:
    start: date
    end: date

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    def text(self) -> str:
        return f"{format_date(self.start)} – {format_date(self.end)}"


@dataclass(frozen=True)
class Problem:
    """A reason the selected analysis can't run, and what to change."""

    text: str
    fix: str


def format_date(day: date) -> str:
    return f"{day:%b} {day.day}, {day.year}"


def range_label(index: int, date_range: DateRange) -> str:
    return f"{string.ascii_uppercase[index]}: {date_range.text()}"


def parse_ranges(raw: list[tuple]) -> tuple[list[DateRange], list[Problem]]:
    """Date ranges from the page's date pickers, or the problems with them."""
    ranges, problems = [], []
    if not 1 <= len(raw) <= MAX_RANGES:
        problems.append(
            Problem(f"Choose between 1 and {MAX_RANGES} date ranges.", "Change the number of ranges.")
        )
    for index, value in enumerate(raw[:MAX_RANGES]):
        letter = string.ascii_uppercase[index]
        value = tuple(value or ())
        if len(value) < 2 or value[0] is None or value[1] is None:
            problems.append(
                Problem(f"Range {letter} has no end date.", "Pick both its start and its end.")
            )
        elif value[0] > value[1]:
            problems.append(Problem(f"Range {letter} starts after it ends.", "Swap its dates."))
        else:
            ranges.append(DateRange(value[0], value[1]))
    return ranges, problems


def overlapping(ranges: list[DateRange]) -> list[tuple[int, int]]:
    return [
        (i, j)
        for i in range(len(ranges))
        for j in range(i + 1, len(ranges))
        if ranges[i].start <= ranges[j].end and ranges[j].start <= ranges[i].end
    ]


@dataclass
class AnalysisData:
    """One measure, split into the groups being compared.

    `values` has group, value, count for numeric and daily measures (count is
    1 per day for daily ones) and group, category, count for categorical ones.
    `daily` has group, date, value for daily measures. Groups are the date
    ranges, or with `compare_key`, the categories of that intake field.
    """

    measure: Measure
    ranges: list[DateRange]
    groups: list[str]
    values: pd.DataFrame
    daily: pd.DataFrame | None = None
    compare_key: str | None = None
    coverage: tuple[date, date] | None = None
    missing: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def by_range(self) -> bool:
        return self.compare_key is None

    @property
    def unit_word(self) -> str:
        return "days" if self.measure.kind == DAILY else "records"

    def sizes(self) -> pd.Series:
        return self.values.groupby("group")["count"].sum().reindex(self.groups, fill_value=0)

    def arrays(self) -> dict[str, np.ndarray]:
        """Every value in each group (per-record counts expanded back to values)."""
        out = {}
        for group in self.groups:
            rows = self.values.loc[self.values["group"] == group]
            out[group] = np.repeat(rows["value"].to_numpy(float), rows["count"].to_numpy(int))
        return out


def _coverage_notes(ranges: list[DateRange], coverage: tuple[date, date] | None, what: str) -> list[str]:
    if coverage is None:
        return []
    notes = []
    for index, date_range in enumerate(ranges):
        inside = (min(date_range.end, coverage[1]) - max(date_range.start, coverage[0])).days + 1
        if 0 < inside < date_range.days:
            notes.append(
                f"Range {string.ascii_uppercase[index]} runs past the {what}, which cover "
                f"{format_date(coverage[0])} – {format_date(coverage[1])}: only {inside:,} of "
                f"its {date_range.days:,} days can have data."
            )
    return notes


def daily_data(
    measure: Measure, series: pd.Series, ranges: list[DateRange], what: str = "data"
) -> AnalysisData:
    """A daily series (indexed by date) split into the date ranges."""
    series = series.dropna().sort_index()
    series.index = pd.to_datetime(series.index)
    parts, groups = [], []
    for index, date_range in enumerate(ranges):
        label = range_label(index, date_range)
        groups.append(label)
        part = series.loc[pd.Timestamp(date_range.start) : pd.Timestamp(date_range.end)]
        parts.append(pd.DataFrame({"group": label, "date": part.index, "value": part.to_numpy(float)}))
    # Skip empty ranges when stacking (their frames have no rows to add).
    daily = pd.concat([part for part in parts if len(part)] or parts[:1], ignore_index=True)
    coverage = (series.index.min().date(), series.index.max().date()) if len(series) else None
    notes = _coverage_notes(ranges, coverage, what)
    for index, date_range in enumerate(ranges):
        days = int((daily["group"] == groups[index]).sum())
        inside = len(pd.date_range(max(date_range.start, coverage[0]), min(date_range.end, coverage[1]))) if coverage else 0
        if 0 < days < inside:
            notes.append(
                f"Range {string.ascii_uppercase[index]} is missing {inside - days:,} of its "
                f"{inside:,} days inside the {what}."
            )
    return AnalysisData(
        measure=measure,
        ranges=ranges,
        groups=groups,
        values=daily.assign(count=1)[["group", "value", "count"]],
        daily=daily,
        coverage=coverage,
        notes=notes,
    )


def category_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return NOT_RECORDED
    text = str(value)
    return {"true": "Yes", "false": "No"}.get(text.lower(), text)


def record_data(
    measure: Measure,
    table: pd.DataFrame,
    ranges: list[DateRange],
    coverage: tuple[date, date] | None,
    compare_key: str | None = None,
) -> AnalysisData:
    """Per-record counts (group, value, count) from analysis_data.record_counts."""
    table = table.copy()
    if compare_key is None:
        groups = [range_label(i, r) for i, r in enumerate(ranges)]
    else:
        table["group"] = table["group"].map(category_text)
        groups = list(table.groupby("group")["count"].sum().sort_values(ascending=False).index)
    missing = 0
    if measure.kind == NUMERIC:
        absent = table["value"].isna()
        missing = int(table.loc[absent, "count"].sum())
        table = table.loc[~absent].assign(value=lambda t: t["value"].astype(float))
        values = table[["group", "value", "count"]]
    else:
        table["category"] = table["value"].map(category_text)
        values = table.groupby(["group", "category"], as_index=False)["count"].sum()
    notes = _coverage_notes(ranges, coverage, "intake records")
    if compare_key is not None:
        notes.insert(
            0,
            f"Each {CATEGORICAL_FIELDS[compare_key].lower()} group pools the records from "
            + _join([f"range {string.ascii_uppercase[i]} ({r.text()})" for i, r in enumerate(ranges)])
            + (" (a record in overlapping ranges counts once)." if len(ranges) > 1 else "."),
        )
    return AnalysisData(
        measure=measure,
        ranges=ranges,
        groups=groups,
        values=values.reset_index(drop=True),
        compare_key=compare_key,
        coverage=coverage,
        missing=missing,
        notes=notes,
    )


# --- Techniques ---------------------------------------------------------------


@dataclass(frozen=True)
class Method:
    key: str
    name: str
    question: str
    kinds: tuple[str, ...]
    groups: str  # "one+", "two", or "two+"
    min_n: int
    between_groups: bool  # tests groups against each other (so they can't share days)
    needs: str
    assumes: str
    reading: str

    def description(self) -> str:
        return (
            f"**{self.question}**\n\n"
            f"- **Needs:** {self.needs}\n"
            f"- **Assumes:** {self.assumes}\n"
            f"- **How to read it:** {self.reading}"
        )


NUMERIC_KINDS = (DAILY, NUMERIC)
METHOD_LIST = [
    Method(
        "describe",
        "Descriptive summary",
        "What do the values look like in each group?",
        NUMERIC_KINDS,
        "one+",
        1,
        False,
        "A numeric measure (a census series, intakes per day, or a numeric intake field) "
        "and at least one value in every group.",
        "Nothing; it only describes. Ranges may overlap.",
        "Compare means and medians across groups. The 95% interval around each mean "
        "shows how precisely it is known.",
    ),
    Method(
        "welch_t",
        "Difference in means (Welch's t-test)",
        "Is the average different between two groups?",
        NUMERIC_KINDS,
        "two",
        5,
        True,
        "A numeric measure, exactly two groups (two date ranges that don't overlap, or a "
        "compare-by field with two categories), at least 5 values in each, and some variation.",
        "Independent values. The groups may have different spreads, and with many values "
        "the mean is close to normal even when the values are not.",
        "The difference between the means comes with a 95% confidence interval; if the "
        "interval excludes 0 (p < 0.05), the averages differ. Cohen's d gives the size in "
        "standard deviations (0.2 small, 0.5 medium, 0.8 large).",
    ),
    Method(
        "mann_whitney",
        "Difference in typical values (Mann–Whitney U test)",
        "Does one group tend to have larger values than the other?",
        NUMERIC_KINDS,
        "two",
        5,
        True,
        "A numeric measure, exactly two groups (date ranges that don't overlap, or two "
        "categories), at least 5 values in each, and values that are not all identical.",
        "Independent values. It compares ranks, so it makes no assumption about the shape "
        "of the distribution and outliers matter less than for the t-test.",
        "The probability of superiority is the chance that a value from the first group is "
        "larger than one from the second (50% means neither tends to be larger). p < 0.05 "
        "means one group tends to be larger.",
    ),
    Method(
        "welch_anova",
        "Means across groups (Welch's ANOVA)",
        "Do the averages differ across two or more groups?",
        NUMERIC_KINDS,
        "two+",
        5,
        True,
        "A numeric measure, at least 2 groups (best for 3 or more; date ranges must not "
        "overlap), at least 5 values in each, and variation within every group.",
        "Independent values. The groups may have different spreads.",
        "p < 0.05 means at least one group's average differs. Pairwise Welch's t-tests, "
        "adjusted for multiple testing (Holm), show which. Eta-squared is the share of the "
        "variation explained by the groups (0.01 small, 0.06 medium, 0.14 large).",
    ),
    Method(
        "kruskal",
        "Typical values across groups (Kruskal–Wallis test)",
        "Do two or more groups differ in their typical values, whatever the distribution?",
        NUMERIC_KINDS,
        "two+",
        5,
        True,
        "A numeric measure, at least 2 groups (date ranges must not overlap), at least 5 "
        "values in each, and values that are not all identical.",
        "Independent values. It compares ranks, so it suits skewed measures and outliers.",
        "p < 0.05 means at least one group tends to have larger values. Pairwise "
        "Mann–Whitney tests (Holm-adjusted) show which. Epsilon-squared is the effect size "
        "(0.01 small, 0.08 medium, 0.26 large).",
    ),
    Method(
        "trend",
        "Trend over time (linear regression)",
        "Is the measure rising or falling within each date range?",
        (DAILY,),
        "one+",
        14,
        False,
        "A daily measure (a census series or intakes per day) and at least 14 days with "
        "data in each date range.",
        "A straight-line trend within each range. Newey–West standard errors allow for "
        "correlation between nearby days.",
        "The slope is the average change per 30 days, also as a share of the range's "
        "average. If its 95% interval excludes 0 (p < 0.05), the trend is distinguishable "
        "from a flat line.",
    ),
    Method(
        "weekday",
        "Day-of-week pattern",
        "Are some weekdays consistently higher or lower than others?",
        (DAILY,),
        "one+",
        14,
        False,
        "A daily measure and enough days that every weekday appears at least twice once "
        "each day is compared with its centered 7-day average (about 3 weeks in all).",
        "Comparing each day with the 7-day average centered on it removes slower trends, "
        "leaving the weekly pattern.",
        "Each bar is how far that weekday runs above or below its week's average. A "
        "Kruskal–Wallis p < 0.05 means the weekdays differ.",
    ),
    Method(
        "correlation",
        "Correlation with another measure (Spearman)",
        "Do two daily measures move together?",
        (DAILY,),
        "one+",
        10,
        False,
        "Two different daily measures (census series or intakes per day) with at least 10 "
        "days where both have data in the selected ranges.",
        "A consistently rising or falling (monotonic) relationship. Spearman uses ranks, so "
        "outliers don't dominate.",
        "ρ runs from −1 to 1, and 0 means no relationship. Two series can both trend "
        "without being related, so ρ is also computed on day-to-day changes; a correlation "
        "that holds for changes is stronger evidence of a link.",
    ),
    Method(
        "distribution",
        "Category breakdown",
        "How are the records split across categories in each group?",
        (CATEGORICAL,),
        "one+",
        1,
        False,
        "A categorical intake field (such as household type) and at least one record in "
        "every group.",
        "Nothing; it only describes. Ranges may overlap.",
        "Shares add up to 100% within each group. The largest differences between groups "
        "are listed first.",
    ),
    Method(
        "chi_square",
        "Category differences (chi-square test)",
        "Is the mix of categories different between groups?",
        (CATEGORICAL,),
        "two+",
        1,
        True,
        "A categorical intake field, at least 2 groups (date ranges must not overlap) and 2 "
        "categories, and enough records that every expected count is at least 1 and no "
        "more than 20% are below 5.",
        "Each record is counted once and independently of the others.",
        "p < 0.05 means the category mix differs between groups. Cramér's V measures how "
        "much (0.1 small, 0.3 medium, 0.5 large). The cells furthest from an equal mix are "
        "listed.",
    ),
]
METHODS = {method.key: method for method in METHOD_LIST}


# --- The fail-safe -----------------------------------------------------------


def _kind_fix(method: Method, measure: Measure) -> str:
    if CATEGORICAL in method.kinds:
        return (
            f"Choose a categorical intake field (such as household type), or use "
            f"{METHODS['describe'].name} or a test of means for {measure.label.lower()}."
        )
    if measure.kind == CATEGORICAL:
        return (
            f"Use {METHODS['distribution'].name} or {METHODS['chi_square'].name} for "
            f"{measure.label.lower()}, or choose a numeric measure."
        )
    return (
        f"Choose {INTAKES_PER_DAY.label.lower()} or a census series, or use "
        f"{METHODS['describe'].name} or a test of means for {measure.label.lower()}."
    )


def _groups_word(data: AnalysisData) -> str:
    return "date ranges" if data.by_range else f"categories of {CATEGORICAL_FIELDS[data.compare_key].lower()}"


def check(
    key: str,
    data: AnalysisData,
    second: AnalysisData | None = None,
    check_second: bool = True,
) -> list[Problem]:
    """Every reason technique `key` can't run on `data`; empty when it can.

    `second` is the other measure for the correlation. Set `check_second` to
    False to check everything else before a second measure is chosen.
    """
    method = METHODS[key]
    measure = data.measure
    if measure.kind not in method.kinds:
        return [
            Problem(
                f"{method.name} needs {' or '.join(KIND_TEXT[k] for k in method.kinds)}, but "
                f"{measure.label.lower()} is {KIND_TEXT[measure.kind]}.",
                _kind_fix(method, measure),
            )
        ]

    problems = []
    if data.compare_key is not None and data.compare_key == measure.key:
        problems.append(
            Problem(
                f"{measure.label} can't be compared across its own categories.",
                "Compare date ranges, or choose another field to compare by.",
            )
        )
    k = len(data.groups)
    if k > MAX_GROUPS:
        problems.append(
            Problem(
                f"There are {k} {_groups_word(data)}; comparisons are limited to {MAX_GROUPS}.",
                "Choose a field with fewer categories, or limit the records to one household type.",
            )
        )
    if method.groups == "two" and k != 2:
        problems.append(
            Problem(
                f"{method.name} compares exactly two groups, and this selection has {k} "
                f"{_groups_word(data)}.",
                "Use exactly two date ranges, or choose "
                f"{METHODS['welch_anova' if key == 'welch_t' else 'kruskal'].name} for more groups."
                if data.by_range
                else "Choose a field with two categories, or compare date ranges.",
            )
        )
    if method.groups == "two+" and k < 2:
        problems.append(
            Problem(
                f"{method.name} compares at least two groups, and this selection has one.",
                "Add a second date range"
                + (", or compare by an intake field." if measure.source == INTAKES and measure.kind != DAILY else "."),
            )
        )
    if method.between_groups and data.by_range:
        for i, j in overlapping(data.ranges):
            a, b = string.ascii_uppercase[i], string.ascii_uppercase[j]
            problems.append(
                Problem(
                    f"Ranges {a} and {b} overlap, so the same days would count in both groups.",
                    "Move them apart, or use "
                    + (METHODS["distribution"].name if measure.kind == CATEGORICAL else METHODS["describe"].name)
                    + ", which allows overlap.",
                )
            )

    sizes = data.sizes()
    where = ""
    if data.coverage is not None:
        where = f" The data cover {format_date(data.coverage[0])} – {format_date(data.coverage[1])}."
    for group, size in sizes.items():
        if size == 0:
            problems.append(
                Problem(
                    f"{_group_name(data, group, capital=True)} has no data.",
                    ("Move the range inside the data." if data.by_range else "Widen the date ranges.") + where,
                )
            )
        elif size < method.min_n and key not in ("weekday", "correlation", "chi_square"):
            problems.append(
                Problem(
                    f"{_group_name(data, group, capital=True)} has only {size:,} "
                    f"{data.unit_word}; {method.name} needs at least {method.min_n}.",
                    "Widen the range." if data.by_range else "Widen the date ranges.",
                )
            )
    if problems:
        return problems

    arrays = data.arrays() if measure.kind != CATEGORICAL else {}
    if key == "welch_t" and all(np.ptp(values) == 0 for values in arrays.values()):
        problems.append(
            Problem(
                f"{measure.label} has the same value throughout each group, so there is no "
                "variation to test.",
                "Widen the ranges or choose another measure.",
            )
        )
    if key == "welch_anova":
        for group, values in arrays.items():
            if np.ptp(values) == 0:
                problems.append(
                    Problem(
                        f"{_group_name(data, group, capital=True)} has the same value "
                        f"({_number(values[0])}) every time, so Welch's ANOVA can't weigh it.",
                        f"Widen it, or use {METHODS['kruskal'].name}.",
                    )
                )
    if key in ("mann_whitney", "kruskal"):
        pooled = np.concatenate(list(arrays.values()))
        if np.ptp(pooled) == 0:
            problems.append(
                Problem(
                    f"Every value of {measure.label.lower()} is {_number(pooled[0])}, so there "
                    "are no differences to rank.",
                    "Widen the ranges or choose another measure.",
                )
            )
    if key == "trend":
        for group, values in arrays.items():
            if np.ptp(values) == 0:
                problems.append(
                    Problem(
                        f"{_group_name(data, group, capital=True)} has the same value every "
                        "day, so there is no trend to fit.",
                        "Widen the range or choose another measure.",
                    )
                )
    if key == "weekday":
        frame = _detrended(data)
        counts = frame.groupby("weekday").size().reindex(WEEKDAYS, fill_value=0)
        short = [day for day, n in counts.items() if n < 2]
        if short:
            problems.append(
                Problem(
                    f"After comparing each day with its centered 7-day average, "
                    f"{_join(short)} {'has' if len(short) == 1 else 'have'} fewer than 2 days.",
                    "Use ranges that add up to at least 3 weeks of consecutive days.",
                )
            )
        elif np.ptp(frame["deviation"]) == 0:
            problems.append(
                Problem(
                    f"{measure.label} never moves away from its weekly average.",
                    "Choose another measure or wider ranges.",
                )
            )
    if key == "chi_square":
        table = _contingency(data)
        if table.shape[1] < 2:
            only = table.columns[0] if table.shape[1] else "none"
            problems.append(
                Problem(
                    f"Only one category of {measure.label.lower()} ({escape_markdown(str(only))}) "
                    "appears in the selection, so there is no mix to compare.",
                    "Choose another field, or wider ranges.",
                )
            )
        else:
            expected = stats.contingency.expected_freq(table.to_numpy(float))
            below_five = float((expected < 5).mean())
            if expected.min() < 1 or below_five > 0.2:
                problems.append(
                    Problem(
                        f"Too few records for the chi-square test: {below_five:.0%} of the "
                        f"expected counts are below 5 (the limit is 20%), and the smallest is "
                        f"{expected.min():.2f} (the limit is 1).",
                        f"Widen the ranges, choose a field with fewer categories, or use "
                        f"{METHODS['distribution'].name}.",
                    )
                )
    if key == "correlation" and check_second:
        problems += _correlation_problems(data, second)
    return problems


def _correlation_problems(data: AnalysisData, second: AnalysisData | None) -> list[Problem]:
    if second is None:
        return [Problem("The correlation needs a second measure.", "Choose one below the technique.")]
    if second.measure.key == data.measure.key:
        return [
            Problem(
                f"Both measures are {data.measure.label.lower()}.",
                "Choose a different second measure.",
            )
        ]
    if second.measure.kind != DAILY:
        return [
            Problem(
                f"{second.measure.label} is not a daily measure.",
                "Choose a census series or intakes per day.",
            )
        ]
    paired = _paired(data, second)
    problems = []
    if len(paired) < 10:
        problems.append(
            Problem(
                f"{data.measure.label} and {second.measure.label.lower()} both have data on "
                f"only {len(paired)} days in these ranges; the correlation needs at least 10.",
                "Choose ranges where both sources have data"
                + (
                    f" (intake records cover {format_date(second.coverage[0])} – {format_date(second.coverage[1])})."
                    if second.measure.source == INTAKES and second.coverage
                    else "."
                ),
            )
        )
    else:
        for column, label in [("x", data.measure.label), ("y", second.measure.label)]:
            if np.ptp(paired[column]) == 0:
                problems.append(
                    Problem(
                        f"{label} doesn't change over those days, so it can't be correlated.",
                        "Choose wider ranges or another measure.",
                    )
                )
    return problems


# --- Results --------------------------------------------------------------


@dataclass
class Result:
    title: str
    overview: list[str]  # Markdown paragraphs written from the numbers
    caveats: list[str]
    tables: list[tuple[str, pd.DataFrame]]
    chart: str  # which chart the page draws: means, medians, trend, weekday, scatter, shares
    chart_data: pd.DataFrame
    stats: dict = field(default_factory=dict)


def run(key: str, data: AnalysisData, second: AnalysisData | None = None) -> Result:
    """Run technique `key`. Call only when check() returns no problems."""
    runner = {
        "describe": _describe,
        "welch_t": _welch_t,
        "mann_whitney": _mann_whitney,
        "welch_anova": _welch_anova,
        "kruskal": _kruskal,
        "trend": _trend,
        "weekday": _weekday,
        "distribution": _distribution,
        "chi_square": _chi_square,
    }
    if key == "correlation":
        result = _correlation(data, second)
    else:
        result = runner[key](data)
    result.caveats = _caveats(key, data, second) + result.caveats
    return result


def to_markdown(result: Result, selection: list[str]) -> str:
    """The result as a Markdown document for download."""
    lines = [f"# {result.title}", "", "## Selection", ""]
    lines += [f"- {item}" for item in selection]
    lines += ["", "## Summary", ""]
    for paragraph in result.overview:
        lines += [paragraph, ""]
    if result.caveats:
        lines += ["## Keep in mind", ""]
        lines += [f"- {caveat}" for caveat in result.caveats]
        lines.append("")
    for title, table in result.tables:
        lines += [f"## {title}", "", _markdown_table(table), ""]
    return "\n".join(lines)


def _markdown_table(table: pd.DataFrame) -> str:
    def cell(value: object) -> str:
        if isinstance(value, float):
            text = "" if math.isnan(value) else _number(value)
        else:
            text = str(value)
        return text.replace("|", "\\|")

    header = [cell(column) for column in table.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


# Formatting helpers.


def _number(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    size = abs(value)
    if size >= 1000:
        return f"{value:,.0f}"
    if size >= 10:
        return f"{value:,.1f}"
    return f"{value:,.2f}"


def _signed(value: float) -> str:
    return ("+" if value > 0 else "−" if value < 0 else "") + _number(abs(value))


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _significance(p: float) -> str:
    verdict = "statistically significant" if p < ALPHA else "not statistically significant"
    return f"{verdict} at the 5% level ({_p(p)})"


def _size(value: float, cutoffs: tuple[float, float, float]) -> str:
    value = abs(value)
    if value < cutoffs[0]:
        return "negligible"
    if value < cutoffs[1]:
        return "small"
    if value < cutoffs[2]:
        return "medium"
    return "large"


def _join(items: list[str]) -> str:
    items = list(items)
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _group_name(data: AnalysisData, group: str, short: bool = False, capital: bool = False) -> str:
    """'range A (Sep 1 – Nov 26, 2026)', 'range A', or a category name."""
    if data.by_range:
        letter, dates = group.split(": ", 1)
        text = f"range {letter}" if short else f"range {letter} ({dates})"
    else:
        text = f"{CATEGORICAL_FIELDS[data.compare_key].lower()} “{escape_markdown(group)}”"
    return text[0].upper() + text[1:] if capital else text


def _with_unit(data: AnalysisData, value: float) -> str:
    unit = data.measure.unit
    if data.measure.kind == DAILY:
        return f"{_number(value)} a day"
    return f"{_number(value)} {unit}".strip()


def _label(data: AnalysisData) -> str:
    return data.measure.label.lower()


def _group_stats(data: AnalysisData) -> pd.DataFrame:
    rows = []
    for group, values in data.arrays().items():
        n = len(values)
        mean = values.mean() if n else math.nan
        sd = values.std(ddof=1) if n > 1 else math.nan
        half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else math.nan
        rows.append(
            {
                "group": group,
                "n": n,
                "mean": mean,
                "low": mean - half,
                "high": mean + half,
                "sd": sd,
                "min": values.min() if n else math.nan,
                "q1": np.percentile(values, 25) if n else math.nan,
                "median": np.median(values) if n else math.nan,
                "q3": np.percentile(values, 75) if n else math.nan,
                "max": values.max() if n else math.nan,
            }
        )
    return pd.DataFrame(rows)


def _stats_table(data: AnalysisData, summary: pd.DataFrame) -> pd.DataFrame:
    unit = data.unit_word.capitalize()
    return pd.DataFrame(
        {
            "Group": summary["group"],
            unit: summary["n"],
            "Mean": summary["mean"],
            "95% CI low": summary["low"],
            "95% CI high": summary["high"],
            "Std. dev.": summary["sd"],
            "Min": summary["min"],
            "25%": summary["q1"],
            "Median": summary["median"],
            "75%": summary["q3"],
            "Max": summary["max"],
        }
    )


def _key_numbers(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


# --- One function per technique ---------------------------------------------


def _describe(data: AnalysisData) -> Result:
    summary = _group_stats(data)
    label = _label(data)
    overview = []
    if len(summary) == 1:
        row = summary.iloc[0]
        overview.append(
            f"Over {_group_name(data, row['group'])}, {label} averaged "
            f"{_with_unit(data, row['mean'])} across {row['n']:,} {data.unit_word}. "
            f"The median was {_number(row['median'])}, the middle half of values ran from "
            f"{_number(row['q1'])} to {_number(row['q3'])}, and the full range was "
            f"{_number(row['min'])} to {_number(row['max'])}."
        )
    else:
        high = summary.loc[summary["mean"].idxmax()]
        low = summary.loc[summary["mean"].idxmin()]
        gap = high["mean"] - low["mean"]
        overview.append(
            f"Across {len(summary)} {_groups_word(data)}, {label} averaged highest in "
            f"{_group_name(data, high['group'])} at {_with_unit(data, high['mean'])} and lowest in "
            f"{_group_name(data, low['group'])} at {_with_unit(data, low['mean'])}: a gap of "
            f"{_number(gap)}"
            + (f" ({gap / low['mean']:.1%} of the lower average)." if low["mean"] else ".")
        )
        first = summary.iloc[0]
        others = []
        for _, row in summary.iloc[1:].iterrows():
            change = (row["mean"] - first["mean"]) / first["mean"] if first["mean"] else math.nan
            others.append(
                f"{_group_name(data, row['group'], short=True)} {_number(row['mean'])}"
                + ("" if math.isnan(change) else f" ({change:+.1%})")
            )
        overview.append(
            f"Compared with {_group_name(data, first['group'], short=True)} "
            f"({_number(first['mean'])}): {_join(others)}. To test whether these differences "
            f"are more than chance, choose "
            + (METHODS["welch_t"].name if len(summary) == 2 else METHODS["welch_anova"].name)
            + "."
        )
    return Result(
        title=f"Descriptive summary of {label}",
        overview=overview,
        caveats=[],
        tables=[("Summary by group", _stats_table(data, summary))],
        chart="means",
        chart_data=summary,
        stats={"summary": summary},
    )


def _welch(a: np.ndarray, b: np.ndarray) -> dict:
    n1, n2 = len(a), len(b)
    m1, m2 = a.mean(), b.mean()
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    se = math.sqrt(v1 / n1 + v2 / n2)
    df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    t, p = stats.ttest_ind_from_stats(m1, math.sqrt(v1), n1, m2, math.sqrt(v2), n2, equal_var=False)
    half = stats.t.ppf(0.975, df) * se
    spread = math.sqrt((v1 + v2) / 2)
    return {
        "diff": m1 - m2,
        "low": m1 - m2 - half,
        "high": m1 - m2 + half,
        "t": float(t),
        "df": df,
        "p": float(p),
        "d": (m1 - m2) / spread if spread else math.nan,
        "relative": (m1 - m2) / m2 if m2 else math.nan,
    }


def _welch_t(data: AnalysisData) -> Result:
    summary = _group_stats(data)
    arrays = data.arrays()
    first, second = data.groups
    test = _welch(arrays[first], arrays[second])
    label = _label(data)
    m1, m2 = summary["mean"]
    direction = "higher" if test["diff"] > 0 else "lower"
    relative = "" if math.isnan(test["relative"]) else f" ({abs(test['relative']):.1%})"
    overview = [
        f"Average {label} was {_with_unit(data, m1)} in {_group_name(data, first)} and "
        f"{_with_unit(data, m2)} in {_group_name(data, second)}. "
        f"{_group_name(data, first, short=True, capital=True)} was {_number(abs(test['diff']))}"
        f"{relative} {direction} (95% confidence interval for the difference: "
        f"{_signed(test['low'])} to {_signed(test['high'])}).",
        f"The difference is {_significance(test['p'])}; Welch's t = {test['t']:.2f} with "
        f"{test['df']:,.0f} degrees of freedom. "
        + (
            "The data are consistent with no difference in the averages. "
            if test["p"] >= ALPHA
            else ""
        )
        + f"In standard-deviation terms the difference is {_size(test['d'], (0.2, 0.5, 0.8))} "
        f"(Cohen's d = {test['d']:.2f}).",
    ]
    table = _key_numbers(
        [
            (f"Mean, {_group_name(data, first, short=True)}", _number(m1)),
            (f"Mean, {_group_name(data, second, short=True)}", _number(m2)),
            ("Difference (first − second)", _signed(test["diff"])),
            ("95% confidence interval", f"{_signed(test['low'])} to {_signed(test['high'])}"),
            ("Relative difference", "n/a" if math.isnan(test["relative"]) else f"{test['relative']:+.1%}"),
            ("Welch's t", f"{test['t']:.3f}"),
            ("Degrees of freedom", f"{test['df']:,.1f}"),
            ("p-value", _p(test["p"])),
            ("Cohen's d", f"{test['d']:.3f}"),
        ]
    )
    return Result(
        title=f"Difference in average {label}",
        overview=overview,
        caveats=[],
        tables=[("Test result", table), ("Summary by group", _stats_table(data, summary))],
        chart="means",
        chart_data=summary,
        stats=test,
    )


def _mann_whitney_pair(a: np.ndarray, b: np.ndarray) -> dict:
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    superiority = float(u) / (len(a) * len(b))
    return {"u": float(u), "p": float(p), "superiority": superiority, "r": 2 * superiority - 1}


def _mann_whitney(data: AnalysisData) -> Result:
    summary = _group_stats(data)
    arrays = data.arrays()
    first, second = data.groups
    test = _mann_whitney_pair(arrays[first], arrays[second])
    label = _label(data)
    med1, med2 = summary["median"]
    overview = [
        f"The median {label} was {_with_unit(data, med1)} in {_group_name(data, first)} and "
        f"{_with_unit(data, med2)} in {_group_name(data, second)}.",
        f"A value from {_group_name(data, first, short=True)} is larger than one from "
        f"{_group_name(data, second, short=True)} {test['superiority']:.0%} of the time (ties "
        f"count half; 50% would mean neither tends to be larger), a "
        f"{_size(test['r'], (0.1, 0.3, 0.5))} effect (rank-biserial r = {test['r']:.2f}). "
        f"The difference is {_significance(test['p'])}, Mann–Whitney U = {test['u']:,.0f}.",
    ]
    table = _key_numbers(
        [
            (f"Median, {_group_name(data, first, short=True)}", _number(med1)),
            (f"Median, {_group_name(data, second, short=True)}", _number(med2)),
            ("Probability of superiority", f"{test['superiority']:.3f}"),
            ("Rank-biserial r", f"{test['r']:.3f}"),
            ("Mann–Whitney U", f"{test['u']:,.1f}"),
            ("p-value", _p(test["p"])),
        ]
    )
    return Result(
        title=f"Difference in typical {label}",
        overview=overview,
        caveats=[],
        tables=[("Test result", table), ("Summary by group", _stats_table(data, summary))],
        chart="medians",
        chart_data=summary,
        stats=test,
    )


def _pairwise(data: AnalysisData, test: str) -> pd.DataFrame:
    arrays = data.arrays()
    rows = []
    for i, a in enumerate(data.groups):
        for b in data.groups[i + 1 :]:
            if test == "welch":
                result = _welch(arrays[a], arrays[b])
                rows.append({"first": a, "second": b, "difference": result["diff"], "p": result["p"]})
            else:
                result = _mann_whitney_pair(arrays[a], arrays[b])
                rows.append(
                    {"first": a, "second": b, "superiority": result["superiority"], "p": result["p"]}
                )
    pairs = pd.DataFrame(rows)
    pairs["p_holm"] = multipletests(pairs["p"], method="holm")[1]
    return pairs


def _pairwise_sentence(data: AnalysisData, pairs: pd.DataFrame, measure: str) -> str:
    differing = pairs.loc[pairs["p_holm"] < ALPHA]
    count = len(pairs)
    if differing.empty:
        return (
            f"After adjusting the {count} pairwise comparisons for multiple testing (Holm), no "
            "pair of groups differs significantly."
        )
    details = []
    for _, row in differing.iterrows():
        a = _group_name(data, row["first"], short=True)
        b = _group_name(data, row["second"], short=True)
        if measure == "difference":
            details.append(f"{a} vs. {b} ({_signed(row['difference'])})")
        else:
            details.append(f"{a} vs. {b} ({row['superiority']:.0%} superiority)")
    return (
        f"After adjusting the {count} pairwise comparisons for multiple testing (Holm), "
        f"{len(differing)} differ significantly: {_join(details)}."
    )


def _pairs_table(data: AnalysisData, pairs: pd.DataFrame, measure: str) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "First": [_group_name(data, g, short=True) for g in pairs["first"]],
            "Second": [_group_name(data, g, short=True) for g in pairs["second"]],
        }
    )
    if measure == "difference":
        table["Difference in means"] = pairs["difference"]
    else:
        table["Probability of superiority"] = pairs["superiority"]
    table["p-value"] = pairs["p"]
    table["Holm-adjusted p"] = pairs["p_holm"]
    return table


def _welch_anova(data: AnalysisData) -> Result:
    summary = _group_stats(data)
    arrays = list(data.arrays().values())
    test = anova_oneway(arrays, use_var="unequal")
    pooled = np.concatenate(arrays)
    total = ((pooled - pooled.mean()) ** 2).sum()
    between = sum(len(a) * (a.mean() - pooled.mean()) ** 2 for a in arrays)
    eta = between / total if total else math.nan
    label = _label(data)
    high = summary.loc[summary["mean"].idxmax()]
    low = summary.loc[summary["mean"].idxmin()]
    overview = [
        f"Across {len(arrays)} {_groups_word(data)}, average {label} ranged from "
        f"{_with_unit(data, low['mean'])} in {_group_name(data, low['group'])} to "
        f"{_with_unit(data, high['mean'])} in {_group_name(data, high['group'])}.",
        f"The differences between the averages are {_significance(test.pvalue)}; Welch's "
        f"F = {test.statistic:.2f} with {test.df[0]:.0f} and {test.df[1]:,.1f} degrees of "
        f"freedom. The groups explain {eta:.1%} of the variation in {label}, a "
        f"{_size(eta, (0.01, 0.06, 0.14))} effect (eta-squared).",
    ]
    tables = [("Summary by group", _stats_table(data, summary))]
    if len(arrays) >= 3:
        pairs = _pairwise(data, "welch")
        overview.append(_pairwise_sentence(data, pairs, "difference"))
        tables.append(("Pairwise Welch's t-tests", _pairs_table(data, pairs, "difference")))
    else:
        overview.append(f"With two groups, this matches {METHODS['welch_t'].name}.")
    tables.insert(
        0,
        (
            "Test result",
            _key_numbers(
                [
                    ("Welch's F", f"{test.statistic:.3f}"),
                    ("Degrees of freedom", f"{test.df[0]:.0f}, {test.df[1]:,.1f}"),
                    ("p-value", _p(test.pvalue)),
                    ("Eta-squared", f"{eta:.4f}"),
                ]
            ),
        ),
    )
    return Result(
        title=f"Average {label} across groups",
        overview=overview,
        caveats=[],
        tables=tables,
        chart="means",
        chart_data=summary,
        stats={"f": float(test.statistic), "p": float(test.pvalue), "eta": eta},
    )


def _kruskal(data: AnalysisData) -> Result:
    summary = _group_stats(data)
    arrays = list(data.arrays().values())
    h, p = stats.kruskal(*arrays)
    n = sum(len(a) for a in arrays)
    epsilon = float(h) / (n - 1)
    label = _label(data)
    high = summary.loc[summary["median"].idxmax()]
    low = summary.loc[summary["median"].idxmin()]
    overview = [
        f"Across {len(arrays)} {_groups_word(data)}, the median {label} ranged from "
        f"{_with_unit(data, low['median'])} in {_group_name(data, low['group'])} to "
        f"{_with_unit(data, high['median'])} in {_group_name(data, high['group'])}.",
        f"The groups' typical values differ in a way that is {_significance(p)}; "
        f"Kruskal–Wallis H = {h:.2f}. The effect is {_size(epsilon, (0.01, 0.08, 0.26))} "
        f"(epsilon-squared = {epsilon:.3f}).",
    ]
    tables = [
        (
            "Test result",
            _key_numbers(
                [
                    ("Kruskal–Wallis H", f"{h:.3f}"),
                    ("Degrees of freedom", f"{len(arrays) - 1}"),
                    ("p-value", _p(p)),
                    ("Epsilon-squared", f"{epsilon:.4f}"),
                ]
            ),
        ),
        ("Summary by group", _stats_table(data, summary)),
    ]
    if len(arrays) >= 3:
        pairs = _pairwise(data, "mann_whitney")
        overview.append(_pairwise_sentence(data, pairs, "superiority"))
        tables.append(("Pairwise Mann–Whitney tests", _pairs_table(data, pairs, "superiority")))
    return Result(
        title=f"Typical {label} across groups",
        overview=overview,
        caveats=[],
        tables=tables,
        chart="medians",
        chart_data=summary,
        stats={"h": float(h), "p": float(p), "epsilon": epsilon},
    )


def _trend(data: AnalysisData) -> Result:
    label = _label(data)
    rows, fitted, overview = [], [], []
    for group in data.groups:
        part = data.daily.loc[data.daily["group"] == group].sort_values("date")
        x = (part["date"] - part["date"].min()).dt.days.to_numpy(float)
        y = part["value"].to_numpy(float)
        lags = max(1, int(4 * (len(y) / 100) ** (2 / 9)))
        model = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        slope = float(model.params[1])
        low, high = (float(v) for v in model.conf_int()[1])
        p = float(model.pvalues[1])
        mean = y.mean()
        start_fit, end_fit = float(model.params[0]), float(model.params[0] + slope * x[-1])
        rows.append(
            {
                "group": group,
                "days": len(y),
                "mean": mean,
                "per30": slope * 30,
                "low30": low * 30,
                "high30": high * 30,
                "relative30": slope * 30 / mean if mean else math.nan,
                "p": p,
            }
        )
        fitted.append(part.assign(fitted=model.params[0] + slope * x))
        direction = "rose" if slope > 0 else "fell"
        relative = "" if not mean else f" ({abs(slope * 30 / mean):.1%} of its average)"
        overview.append(
            f"In {_group_name(data, group)}, {label} {direction} by about "
            f"{_number(abs(slope * 30))} per 30 days{relative}, from a fitted "
            f"{_number(start_fit)} on {format_date(part['date'].iloc[0])} to "
            f"{_number(end_fit)} on {format_date(part['date'].iloc[-1])} (95% interval for the "
            f"change per 30 days: {_signed(low * 30)} to {_signed(high * 30)}). The trend is "
            f"{_significance(p)}"
            + ("." if p < ALPHA else ", so it can't be told apart from a flat line.")
        )
    table = pd.DataFrame(rows)
    if len(table) > 1:
        steepest = table.loc[table["relative30"].abs().idxmax()]
        overview.append(
            f"Relative to its average, the steepest change was in "
            f"{_group_name(data, steepest['group'], short=True)} "
            f"({steepest['relative30']:+.1%} per 30 days)."
        )
    display = pd.DataFrame(
        {
            "Range": table["group"],
            "Days": table["days"],
            "Average": table["mean"],
            "Change per 30 days": table["per30"],
            "95% CI low": table["low30"],
            "95% CI high": table["high30"],
            "Change per 30 days (% of average)": table["relative30"] * 100,
            "p-value": table["p"],
        }
    )
    return Result(
        title=f"Trend in {label}",
        overview=overview,
        caveats=["A straight line summarizes the overall direction; swings within a range can bend it."],
        tables=[("Trend by range", display)],
        chart="trend",
        chart_data=pd.concat(fitted, ignore_index=True),
        stats={"trends": table},
    )


def _detrended(data: AnalysisData) -> pd.DataFrame:
    """Each day's value against the 7-day average centered on it."""
    series = (
        data.daily.drop_duplicates("date").set_index("date")["value"].sort_index().asfreq("D")
    )
    average = series.rolling(7, center=True, min_periods=7).mean()
    frame = pd.DataFrame({"value": series, "average": average}).dropna()
    frame["deviation"] = frame["value"] - frame["average"]
    frame["relative"] = frame["deviation"] / frame["average"].where(frame["average"] != 0)
    frame["weekday"] = frame.index.day_name()
    return frame.reset_index(names="date")


def _weekday(data: AnalysisData) -> Result:
    frame = _detrended(data)
    by_day = (
        frame.groupby("weekday")
        .agg(days=("deviation", "size"), deviation=("deviation", "mean"), relative=("relative", "mean"))
        .reindex(WEEKDAYS)
        .reset_index()
    )
    h, p = stats.kruskal(*[frame.loc[frame["weekday"] == day, "deviation"] for day in WEEKDAYS])
    epsilon = float(h) / (len(frame) - 1)
    high = by_day.loc[by_day["deviation"].idxmax()]
    low = by_day.loc[by_day["deviation"].idxmin()]
    label = _label(data)

    def relative(row) -> str:
        return "" if pd.isna(row["relative"]) else f", or {row['relative']:+.1%}"

    overview = [
        f"Compared with the 7-day average centered on each day, {label} runs highest on "
        f"{high['weekday']}s ({_signed(high['deviation'])}{relative(high)}) and lowest on "
        f"{low['weekday']}s ({_signed(low['deviation'])}{relative(low)}), based on "
        f"{len(frame):,} days.",
        f"The differences between weekdays are {_significance(p)}; Kruskal–Wallis H = "
        f"{h:.2f}, a {_size(epsilon, (0.01, 0.08, 0.26))} effect (epsilon-squared = "
        f"{epsilon:.3f}).",
    ]
    display = pd.DataFrame(
        {
            "Weekday": by_day["weekday"],
            "Days": by_day["days"],
            "Average difference from the 7-day average": by_day["deviation"],
            "As % of the 7-day average": by_day["relative"] * 100,
        }
    )
    return Result(
        title=f"Day-of-week pattern in {label}",
        overview=overview,
        caveats=[],
        tables=[("By weekday", display)],
        chart="weekday",
        chart_data=by_day,
        stats={"h": float(h), "p": float(p), "by_day": by_day},
    )


def _paired(first: AnalysisData, second: AnalysisData) -> pd.DataFrame:
    x = first.daily.drop_duplicates("date").set_index("date")["value"]
    y = second.daily.drop_duplicates("date").set_index("date")["value"]
    return pd.DataFrame({"x": x, "y": y}).dropna().sort_index()


def _strength(rho: float) -> str:
    return {"negligible": "no meaningful", "small": "a weak", "medium": "a moderate", "large": "a strong"}[
        _size(rho, (0.1, 0.3, 0.5))
    ]


def _correlation(data: AnalysisData, second: AnalysisData) -> Result:
    paired = _paired(data, second)
    rho, p = stats.spearmanr(paired["x"], paired["y"])
    rho, p = float(rho), float(p)
    one, two = _label(data), _label(second)
    sign = "" if abs(rho) < 0.1 else (" positive" if rho > 0 else " negative")
    overview = [
        f"Over the {len(paired):,} days in the selected ranges where both have data, {one} and "
        f"{two} show {_strength(rho)}{sign} relationship (Spearman ρ = {rho:.2f}), "
        f"{_significance(p)}."
    ]
    changes = paired.asfreq("D").diff().dropna()
    stats_out = {"rho": rho, "p": p, "n": len(paired)}
    rows = [("Days with both measures", f"{len(paired):,}"), ("Spearman ρ (levels)", f"{rho:.3f}"), ("p-value (levels)", _p(p))]
    if len(changes) >= 10 and np.ptp(changes["x"]) > 0 and np.ptp(changes["y"]) > 0:
        rho_c, p_c = (float(v) for v in stats.spearmanr(changes["x"], changes["y"]))
        stats_out.update(rho_changes=rho_c, p_changes=p_c)
        rows += [("Spearman ρ (day-to-day changes)", f"{rho_c:.3f}"), ("p-value (changes)", _p(p_c))]
        text = (
            f"Their day-to-day changes show {_strength(rho_c)} relationship (ρ = {rho_c:.2f}), "
            f"{_significance(p_c)}."
        )
        if abs(rho) >= 0.3 and abs(rho_c) < 0.1:
            text += (
                " So the two mostly share a longer-term trend rather than moving together "
                "from one day to the next."
            )
        elif abs(rho) >= 0.3 and abs(rho_c) >= 0.3 and rho * rho_c > 0:
            text += " They also move together from day to day, which is stronger evidence of a link."
        overview.append(text)
    else:
        overview.append(
            "There are too few consecutive days to also correlate day-to-day changes, so the "
            "relationship may only reflect shared trends."
        )
    chart_data = paired.reset_index(names="date")
    return Result(
        title=f"Correlation between {one} and {two}",
        overview=overview,
        caveats=["A correlation shows that two measures move together, not that one causes the other."],
        tables=[("Correlation", _key_numbers(rows))],
        chart="scatter",
        chart_data=chart_data,
        stats=stats_out,
    )


def _contingency(data: AnalysisData) -> pd.DataFrame:
    table = data.values.pivot_table(
        index="group", columns="category", values="count", aggfunc="sum", fill_value=0
    )
    table = table.reindex([g for g in data.groups if g in table.index])
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    return table[table.sum(axis=0).sort_values(ascending=False).index]


def _shares(data: AnalysisData) -> pd.DataFrame:
    table = _contingency(data)
    long = table.stack().rename("count").reset_index()
    long["share"] = long["count"] / long.groupby("group")["count"].transform("sum")
    return long


def _distribution(data: AnalysisData) -> Result:
    long = _shares(data)
    label = _label(data)
    overview = []
    leaders = []
    for group in data.groups:
        rows = long.loc[long["group"] == group]
        if rows.empty:
            continue
        top = rows.loc[rows["count"].idxmax()]
        leaders.append(
            f"in {_group_name(data, group, short=len(data.groups) > 1)}, "
            f"“{escape_markdown(str(top['category']))}” ({top['share']:.1%} of "
            f"{int(rows['count'].sum()):,} records)"
        )
    overview.append(f"The most common {label} was {_join(leaders)}.")
    if len(data.groups) > 1:
        wide = long.pivot(index="category", columns="group", values="share").fillna(0)
        spread = (wide.max(axis=1) - wide.min(axis=1)).sort_values(ascending=False)
        details = []
        for category in spread.index[:3]:
            hi, lo = wide.loc[category].idxmax(), wide.loc[category].idxmin()
            details.append(
                f"“{escape_markdown(str(category))}” made up {wide.at[category, hi]:.1%} of "
                f"{_group_name(data, hi, short=True)} and {wide.at[category, lo]:.1%} of "
                f"{_group_name(data, lo, short=True)} ({spread[category] * 100:.1f} points)"
            )
        overview.append(
            f"The largest differences between groups: {'; '.join(details)}. To test whether "
            f"the mix really differs, choose {METHODS['chi_square'].name}."
        )
    display = long.pivot(index="category", columns="group", values="share").reindex(
        columns=[g for g in data.groups if g in set(long["group"])]
    )
    display = (display * 100).reset_index().rename(columns={"category": label.capitalize()})
    counts = long.pivot(index="category", columns="group", values="count").reset_index()
    counts = counts.rename(columns={"category": label.capitalize()})
    return Result(
        title=f"{data.measure.label} breakdown",
        overview=overview,
        caveats=[],
        tables=[("Share of records (%)", display), ("Records", counts)],
        chart="shares",
        chart_data=long,
        stats={"shares": long},
    )


def _chi_square(data: AnalysisData) -> Result:
    table = _contingency(data)
    observed = table.to_numpy(float)
    chi2, p, dof, expected = stats.chi2_contingency(observed, correction=False)
    n = observed.sum()
    v = math.sqrt(chi2 / (n * (min(observed.shape) - 1)))
    row_share = observed.sum(axis=1, keepdims=True) / n
    col_share = observed.sum(axis=0, keepdims=True) / n
    residuals = (observed - expected) / np.sqrt(expected * (1 - row_share) * (1 - col_share))
    label = _label(data)
    overview = [
        f"The mix of {label} {'differs' if p < ALPHA else 'does not differ significantly'} "
        f"between the {len(table)} {_groups_word(data)}: the difference is {_significance(p)}, "
        f"with χ² = {chi2:,.1f} and {dof} degrees of freedom. Cramér's V = {v:.3f}, a "
        f"{_size(v, (0.1, 0.3, 0.5))} association."
    ]
    cells = pd.DataFrame(
        [
            {
                "group": group,
                "category": category,
                "residual": residuals[i, j],
                "share": observed[i, j] / observed[i].sum(),
                "overall": col_share[0, j],
            }
            for i, group in enumerate(table.index)
            for j, category in enumerate(table.columns)
        ]
    )
    notable = cells.loc[cells["residual"].abs() >= 2].sort_values(
        "residual", key=lambda s: s.abs(), ascending=False
    )
    if p < ALPHA and not notable.empty:
        details = [
            f"“{escape_markdown(str(row['category']))}” was "
            f"{'more' if row['residual'] > 0 else 'less'} common in "
            f"{_group_name(data, row['group'], short=True)} ({row['share']:.1%} vs. "
            f"{row['overall']:.1%} overall)"
            for _, row in notable.head(3).iterrows()
        ]
        overview.append(f"The cells furthest from an equal mix: {'; '.join(details)}.")
    else:
        shares = cells.pivot(index="category", columns="group", values="share")
        gaps = (shares.max(axis=1) - shares.min(axis=1)).sort_values(ascending=False)
        category = gaps.index[0]
        hi, lo = shares.loc[category].idxmax(), shares.loc[category].idxmin()
        overview.append(
            f"The largest gap is for “{escape_markdown(str(category))}”: "
            f"{shares.at[category, hi]:.1%} of {_group_name(data, hi, short=True)} vs. "
            f"{shares.at[category, lo]:.1%} of {_group_name(data, lo, short=True)} "
            f"({gaps.iloc[0] * 100:.1f} points)"
            + (", within what chance alone would produce." if p >= ALPHA else ".")
        )
    caveats = []
    if p < ALPHA and v < 0.1:
        caveats.append(
            f"With {int(n):,} records, even tiny differences are statistically significant; "
            "Cramér's V shows this one is negligible in size."
        )
    display = pd.DataFrame(
        {
            "Group": [_group_name(data, g, short=True) for g in cells["group"]],
            "Category": cells["category"],
            "Share of group (%)": cells["share"] * 100,
            "Share overall (%)": cells["overall"] * 100,
            "Adjusted residual": cells["residual"],
        }
    )
    return Result(
        title=f"Differences in {label}",
        overview=overview,
        caveats=caveats,
        tables=[
            (
                "Test result",
                _key_numbers(
                    [
                        ("Chi-square", f"{chi2:,.2f}"),
                        ("Degrees of freedom", f"{dof}"),
                        ("p-value", _p(p)),
                        ("Cramér's V", f"{v:.4f}"),
                        ("Records", f"{int(n):,}"),
                    ]
                ),
            ),
            ("Cells (a residual beyond ±2 is unusual)", display),
        ],
        chart="shares",
        chart_data=_shares(data),
        stats={"chi2": float(chi2), "p": float(p), "dof": int(dof), "v": v},
    )


def _caveats(key: str, data: AnalysisData, second: AnalysisData | None) -> list[str]:
    caveats = []
    sources = {data.measure.source} | ({second.measure.source} if second else set())
    if INTAKES in sources:
        caveats.append(
            "The intake records are synthetic, so these results describe the generated data, "
            "not real NYC intakes."
        )
    if data.missing:
        caveats.append(f"{data.missing:,} records with no {_label(data)} were left out.")
    if data.measure.kind == DAILY and key in ("describe", "welch_t", "mann_whitney", "welch_anova", "kruskal"):
        lags = [
            pd.Series(part.sort_values("date")["value"].to_numpy()).autocorr(1)
            for _, part in data.daily.groupby("group")
            if len(part) >= 3 and np.ptp(part["value"]) > 0
        ]
        lags = [value for value in lags if not math.isnan(value)]
        if lags and np.mean(lags) > 0.5:
            what = "intervals" if key == "describe" else "p-values"
            caveats.append(
                f"Consecutive days are strongly related (average lag-1 autocorrelation "
                f"{np.mean(lags):.2f}), so the days carry less independent information than "
                f"their number suggests. These {what} treat days as independent, so they "
                f"overstate the certainty; rely more on the size of the difference than on its "
                f"significance."
            )
    caveats += data.notes
    if second is not None:
        caveats += [note for note in second.notes if note not in caveats]
    return caveats
