"""Compare a measure across date ranges with a chosen statistical technique.

The calculations live in analysis.py (the checks, tests, and summaries) and
analysis_data.py (the Spark aggregations); this page only collects the
selection, shows the fail-safe's problems, and draws the results.
"""

import os
from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from analysis import (
    CATEGORICAL,
    CATEGORICAL_FIELDS,
    CENSUS,
    CENSUS_MEASURES,
    DAILY,
    DAILY_MEASURES,
    INTAKE_MEASURES,
    INTAKES,
    MAX_RANGES,
    METHOD_LIST,
    METHODS,
    NUMERIC,
    DateRange,
    check,
    daily_data,
    format_date,
    parse_ranges,
    record_data,
    run,
    to_markdown,
)
from analysis_data import intake_daily_counts, intake_series, record_counts
from app_spark import BUCKET, get_spark, load_or_none

st.set_page_config(page_title="Analysis", layout="wide")

DEFAULT_CENSUS_PATH = f"s3a://{BUCKET}/curated/dhs_daily"  # etl/dhs_daily_ingest.py
DEFAULT_INTAKE_PATH = f"s3a://{BUCKET}/curated/intakes"  # etl/intake_to_parquet.py
SOURCES = {CENSUS: "DHS daily census", INTAKES: "Synthetic intake records"}
DEFAULT_RANGE_DAYS = 90
LETTERS = "ABCDEF"

# The validated categorical palette in its fixed order (slots 1-3 match the
# main page), each stepped for its theme. A group always keeps its slot.
THEMES = {
    "light": {
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
        "text": "#31333f",
        "muted": "#8c8c8c",
        "surface": "#ffffff",
    },
    "dark": {
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        "text": "#fafafa",
        "muted": "#7a7a7a",
        "surface": "#0e1117",
    },
}
COUNT_LABELS = "format(datum.value, ',')"  # Streamlit's theme overrides an axis `format`
PERCENT_LABELS = "format(datum.value, '.0%')"


# --- Data (cached Spark reads; each returns a small pandas table) -----------


@st.cache_data(ttl=3600, show_spinner="Loading the DHS daily census...")
def load_census(path: str) -> pd.DataFrame:
    columns = ["census_date", *(measure.key for measure in CENSUS_MEASURES)]
    table = get_spark().read.parquet(path).select(*columns).toPandas()
    table["census_date"] = pd.to_datetime(table["census_date"])
    return table.set_index("census_date").sort_index()


@st.cache_data(ttl=3600, show_spinner="Counting synthetic intake records per day in Spark...")
def load_intake_days(path: str) -> pd.DataFrame:
    records = get_spark().read.parquet(path).select("synthetic_data", "intake_date", "household_type")
    return intake_daily_counts(records)


@st.cache_data(ttl=3600, max_entries=64, show_spinner="Aggregating intake records in Spark...")
def load_record_counts(
    path: str, field: str, ranges: tuple, compare_by: str | None, household: str | None
) -> pd.DataFrame:
    columns = {"synthetic_data", "intake_date", "intake_month", "household_type", field}
    if compare_by:
        columns.add(compare_by)
    records = get_spark().read.parquet(path).select(*sorted(columns))
    return record_counts(records, field, [DateRange(*r) for r in ranges], compare_by, household)


def missing_table(name: str, path: str, script: str) -> None:
    st.error(
        f"**The {name} table is missing**, so nothing can be analyzed. There is no curated "
        f"table at `{path}`; run `uv run python etl/{script}` on the Spark master first (see "
        "README).",
        icon=":material/block:",
    )
    st.stop()


# --- Charts ------------------------------------------------------------------


def theme() -> dict:
    return THEMES.get(st.context.theme.type, THEMES["light"])


def short_number(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:,.2f}"


def interval_chart(summary: pd.DataFrame, data, colors: dict, center: str) -> alt.LayerChart:
    """Each group's mean with its 95% CI, or its median with the middle half."""
    low, high = ("low", "high") if center == "mean" else ("q1", "q3")
    span = "95% confidence interval" if center == "mean" else "Middle half (25%–75%)"
    frame = summary.assign(
        center=summary[center],
        lo=summary[low],
        hi=summary[high],
        label=summary[center].map(short_number),
    )
    groups = data.groups
    y = alt.Y("group:N", sort=groups, title=None, axis=alt.Axis(labelLimit=320))
    x = alt.X(
        "center:Q",
        title=f"{'Mean' if center == 'mean' else 'Median'} {data.measure.label.lower()}",
        scale=alt.Scale(zero=False, nice=True),
        axis=alt.Axis(labelExpr=COUNT_LABELS),
    )
    color = alt.Color(
        "group:N", scale=alt.Scale(domain=groups, range=colors["series"][: len(groups)]), legend=None
    )
    tooltip = [
        alt.Tooltip("group:N", title="Group"),
        alt.Tooltip("center:Q", title=center.capitalize(), format=",.2f"),
        alt.Tooltip("lo:Q", title=f"{span}, low", format=",.2f"),
        alt.Tooltip("hi:Q", title=f"{span}, high", format=",.2f"),
        alt.Tooltip("n:Q", title=data.unit_word.capitalize(), format=","),
    ]
    base = alt.Chart(frame).encode(y=y, tooltip=tooltip)
    rule = base.mark_rule(strokeWidth=3).encode(x="lo:Q", x2="hi:Q", color=color)
    point = base.mark_point(
        filled=True, size=140, stroke=colors["surface"], strokeWidth=2, opacity=1
    ).encode(x=x, color=color)
    text = base.mark_text(align="left", dx=10, dy=-12, color=colors["text"]).encode(
        x="center:Q", text="label:N"
    )
    return alt.layer(rule, point, text).properties(height=alt.Step(56))


def series_chart(daily: pd.DataFrame, groups: list[str], colors: dict, label: str, fitted: bool) -> alt.LayerChart:
    """The daily values in each range (and with `fitted`, each range's trend line)."""
    x = alt.X("date:T", title=None, axis=alt.Axis(format="%b %d, %Y", labelOverlap=True))
    y = alt.Y("value:Q", title=label, scale=alt.Scale(zero=False), axis=alt.Axis(labelExpr=COUNT_LABELS))
    color = alt.Color(
        "group:N",
        scale=alt.Scale(domain=groups, range=colors["series"][: len(groups)]),
        legend=alt.Legend(orient="top", title=None, labelLimit=320),
    )
    tooltip = [
        alt.Tooltip("group:N", title="Range"),
        alt.Tooltip("date:T", title="Date", format="%a, %b %d, %Y"),
        alt.Tooltip("value:Q", title=label, format=",.0f"),
    ]
    if fitted:
        tooltip.append(alt.Tooltip("fitted:Q", title="Trend line", format=",.1f"))
    base = alt.Chart(daily).encode(x=x, color=color)
    layers = [base.mark_line(strokeWidth=1.5 if fitted else 2, opacity=0.55 if fitted else 1).encode(y=y)]
    if fitted:
        layers.append(base.mark_line(strokeWidth=2.5, strokeDash=[6, 4]).encode(y="fitted:Q"))
    # Invisible points carry the tooltips, so hovering anywhere on a line works.
    layers.append(base.mark_point(filled=True, size=80, opacity=0).encode(y=y, tooltip=tooltip))
    return alt.layer(*layers).properties(height=340)


def weekday_chart(by_day: pd.DataFrame, colors: dict, label: str) -> alt.LayerChart:
    frame = by_day.assign(text=by_day["deviation"].map(lambda v: f"{v:+,.1f}"))
    x = alt.X("weekday:N", sort=list(by_day["weekday"]), title=None, axis=alt.Axis(labelAngle=0))
    y = alt.Y(
        "deviation:Q",
        title="Difference from the 7-day average",
        axis=alt.Axis(labelExpr=COUNT_LABELS),
    )
    tooltip = [
        alt.Tooltip("weekday:N", title="Weekday"),
        alt.Tooltip("deviation:Q", title="Average difference", format="+,.2f"),
        alt.Tooltip("relative:Q", title="As a share of the 7-day average", format="+.2%"),
        alt.Tooltip("days:Q", title="Days"),
    ]
    bars = (
        alt.Chart(frame)
        .mark_bar(color=colors["series"][0], cornerRadius=4, width={"band": 0.6})
        .encode(x=x, y=y, tooltip=tooltip)
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=colors["muted"]).encode(y="y:Q")
    above = (
        alt.Chart(frame)
        .transform_filter("datum.deviation >= 0")
        .mark_text(color=colors["text"], dy=-8)
        .encode(x=x, y="deviation:Q", text="text:N")
    )
    below = (
        alt.Chart(frame)
        .transform_filter("datum.deviation < 0")
        .mark_text(color=colors["text"], dy=12)
        .encode(x=x, y="deviation:Q", text="text:N")
    )
    return alt.layer(bars, zero, above, below).properties(height=320)


def scatter_chart(paired: pd.DataFrame, colors: dict, x_label: str, y_label: str) -> alt.Chart:
    return (
        alt.Chart(paired)
        .mark_point(
            filled=True, size=60, opacity=0.75, color=colors["series"][0], stroke=colors["surface"], strokeWidth=1
        )
        .encode(
            x=alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False), axis=alt.Axis(labelExpr=COUNT_LABELS)),
            y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False), axis=alt.Axis(labelExpr=COUNT_LABELS)),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%a, %b %d, %Y"),
                alt.Tooltip("x:Q", title=x_label, format=",.0f"),
                alt.Tooltip("y:Q", title=y_label, format=",.0f"),
            ],
        )
        .properties(height=380)
    )


def shares_chart(long: pd.DataFrame, groups: list[str], colors: dict, label: str) -> alt.LayerChart:
    shown = [g for g in groups if g in set(long["group"])]
    categories = list(long.groupby("category")["count"].sum().sort_values(ascending=False).index)
    frame = long.assign(text=long["share"].map(lambda v: f"{v:.1%}"))
    y = alt.Y("category:N", sort=categories, title=None, axis=alt.Axis(labelLimit=260))
    y_offset = alt.YOffset("group:N", sort=shown)
    color = alt.Color(
        "group:N",
        scale=alt.Scale(domain=shown, range=colors["series"][: len(shown)]),
        legend=alt.Legend(orient="top", title=None, labelLimit=320) if len(shown) > 1 else None,
    )
    tooltip = [
        alt.Tooltip("group:N", title="Group"),
        alt.Tooltip("category:N", title=label),
        alt.Tooltip("count:Q", title="Records", format=","),
        alt.Tooltip("share:Q", title="Share of the group", format=".1%"),
    ]
    x = alt.X("share:Q", title="Share of the group's records", axis=alt.Axis(labelExpr=PERCENT_LABELS))
    bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, height={"band": 0.8}, stroke=colors["surface"], strokeWidth=2)
        .encode(x=x, y=y, yOffset=y_offset, color=color, tooltip=tooltip)
    )
    text = (
        alt.Chart(frame)
        .mark_text(align="left", dx=4, color=colors["text"], fontSize=11)
        .encode(x="share:Q", y=y, yOffset=y_offset, text="text:N")
    )
    return alt.layer(bars, text).properties(height=alt.Step(24 if len(shown) > 1 else 34))


def styled(table: pd.DataFrame):
    """Readable numbers: p-values to 4 places, percentages to 1, large counts with commas."""

    def p_value(v):
        return "" if pd.isna(v) else ("< 0.0001" if v < 0.0001 else f"{v:.4f}")

    def percent(v):
        return "" if pd.isna(v) else f"{v:.1f}"

    def number(v):
        return "" if pd.isna(v) else short_number(v)

    formats = {}
    for column in table.columns:
        if pd.api.types.is_float_dtype(table[column]):
            name = str(column)
            formats[column] = p_value if ("p-value" in name or name.endswith(" p")) else percent if "%" in name else number
    return table.style.format(formats)


# --- The page ----------------------------------------------------------------

st.title("Analysis")
st.caption(
    "Compare a measure across date ranges with a statistical technique of your choice. The "
    "page checks that the technique can run on your selection before it calculates anything."
)

colors = theme()
census_path = os.getenv("DHS_DAILY_PATH", DEFAULT_CENSUS_PATH)
intake_path = os.getenv("INTAKE_PARQUET_PATH", DEFAULT_INTAKE_PATH)

# 1. What to compare.
st.subheader("1. Data and measure")
left, middle, right = st.columns([2, 3, 3])
source = left.radio("Data source", list(SOURCES), format_func=SOURCES.get)

census = intake_days = None
if source == CENSUS:
    census = load_or_none(load_census, census_path)
    if census is None:
        missing_table("DHS daily census", census_path, "dhs_daily_ingest.py")
    coverage = (census.index.min().date(), census.index.max().date())
    measures = CENSUS_MEASURES
else:
    intake_days = load_or_none(load_intake_days, intake_path)
    if intake_days is None or intake_days.empty:
        missing_table("synthetic intake", intake_path, "intake_to_parquet.py")
    coverage = (intake_days["intake_date"].min().date(), intake_days["intake_date"].max().date())
    measures = INTAKE_MEASURES

KIND_HINT = {DAILY: "daily count", NUMERIC: "per record", CATEGORICAL: "category"}
measure = middle.selectbox(
    "Measure (the criterion to compare)",
    measures,
    format_func=lambda m: f"{m.label} ({KIND_HINT[m.kind]}{', ' + m.unit if m.kind == NUMERIC else ''})",
    key=f"measure_{source}",
)

compare_by = None
household = None
if source == INTAKES:
    if measure.kind != DAILY:
        compare_by = right.selectbox(
            "Compare",
            [None, *(k for k in CATEGORICAL_FIELDS if k != measure.key)],
            format_func=lambda k: "Date ranges against each other"
            if k is None
            else f"Categories of {CATEGORICAL_FIELDS[k].lower()}, within the date ranges",
            help="Compare the date ranges with each other, or pool the ranges and compare the "
            "categories of another intake field (for example, age by household type).",
        )
    if compare_by != "household_type" and measure.key != "household_type":
        households = sorted(intake_days["household_type"].dropna().unique())
        household = right.selectbox(
            "Household type",
            [None, *households],
            format_func=lambda h: "All household types" if h is None else h,
            help="Limit the intake records to one household type.",
        )

# 2. Date ranges.
st.subheader("2. Date ranges")
covers = "The DHS daily census covers" if source == CENSUS else "The synthetic intake records cover"
st.caption(
    f"{covers} {format_date(coverage[0])} – {format_date(coverage[1])}. Choose 1 to {MAX_RANGES} "
    "ranges; the others are compared with range A."
)
count = st.columns(3)[0].number_input(
    "Number of date ranges", min_value=1, max_value=MAX_RANGES, value=2, step=1
)


def default_range(index: int) -> tuple[date, date]:
    """Back-to-back 90-day ranges ending at the newest data."""
    end = coverage[1] - timedelta(days=DEFAULT_RANGE_DAYS * index)
    if end < coverage[0]:
        return coverage
    return max(end - timedelta(days=DEFAULT_RANGE_DAYS - 1), coverage[0]), end


raw_ranges = []
range_columns = st.columns(3)
for index in range(int(count)):
    raw_ranges.append(
        range_columns[index % 3].date_input(
            f"Range {LETTERS[index]}",
            value=default_range(index),
            min_value=date(2010, 1, 1),
            max_value=date.today() + timedelta(days=366),
            format="MM/DD/YYYY",
            key=f"range_{source}_{index}",
        )
    )
ranges, range_problems = parse_ranges(raw_ranges)


def show_problems(problems) -> None:
    st.error(
        "**This analysis can't run on the current selection, so nothing was calculated.**\n\n"
        + "\n".join(f"- {p.text} *{p.fix}*" for p in problems),
        icon=":material/block:",
    )
    st.stop()


if range_problems:
    show_problems(range_problems)


def build(chosen):
    """The AnalysisData for a measure over the chosen ranges and filters."""
    if chosen.source == CENSUS:
        table = census if census is not None else load_or_none(load_census, census_path)
        if table is None:
            missing_table("DHS daily census", census_path, "dhs_daily_ingest.py")
        return daily_data(chosen, table[chosen.key], ranges, "census data")
    days = intake_days if intake_days is not None else load_or_none(load_intake_days, intake_path)
    if days is None or days.empty:
        missing_table("synthetic intake", intake_path, "intake_to_parquet.py")
    if chosen.kind == DAILY:
        return daily_data(chosen, intake_series(days, household), ranges, "intake records")
    span = (days["intake_date"].min().date(), days["intake_date"].max().date())
    table = load_record_counts(
        intake_path, chosen.key, tuple((r.start, r.end) for r in ranges), compare_by, household
    )
    return record_data(chosen, table, ranges, span, compare_by)


data = build(measure)

# 3. Technique.
st.subheader("3. Technique")
available = {key: not check(key, data, check_second=False) for key in METHODS}
if st.session_state.get("method") not in METHODS:
    st.session_state["method"] = next((k for k, ok in available.items() if ok), "describe")
left, right = st.columns([2, 3])
key = left.selectbox(
    "Statistical technique",
    list(METHODS),
    format_func=lambda k: METHODS[k].name + ("" if available[k] else " (not available for this selection)"),
    key="method",
)
method = METHODS[key]
with right.container(border=True):
    st.markdown(f"**{method.name}**")
    st.markdown(method.description())

second = None
if key == "correlation":
    other = left.selectbox(
        "Second measure",
        [m for m in DAILY_MEASURES if m.key != measure.key],
        format_func=lambda m: f"{m.label} ({SOURCES[m.source]})",
        help="A daily measure to correlate with the first over the same date ranges.",
    )
    second = build(other)

with st.expander("Compare all techniques"):
    st.dataframe(
        pd.DataFrame(
            {
                "Technique": [m.name for m in METHOD_LIST],
                "Question it answers": [m.question for m in METHOD_LIST],
                "Needs": [m.needs for m in METHOD_LIST],
                "Available now": ["Yes" if available[m.key] else "No" for m in METHOD_LIST],
            }
        ),
        hide_index=True,
        width="stretch",
    )

# The fail-safe: nothing is calculated unless every check passes.
problems = check(key, data, second)
if problems:
    show_problems(problems)

try:
    result = run(key, data, second)
except Exception as error:  # noqa: BLE001 - shown to the user instead of a traceback
    st.error(
        f"**The analysis stopped unexpectedly** ({type(error).__name__}: {error}). Nothing is "
        "shown for this selection; try different ranges or another technique.",
        icon=":material/error:",
    )
    st.stop()

# 4. Results.
st.divider()
st.subheader(result.title)
for paragraph in result.overview:
    st.markdown(paragraph)
if result.caveats:
    st.info("**Keep in mind**\n\n" + "\n".join(f"- {c}" for c in result.caveats), icon=":material/info:")

if result.chart in ("means", "medians"):
    center = "mean" if result.chart == "means" else "median"
    st.altair_chart(interval_chart(result.chart_data, data, colors, center), width="stretch")
    st.caption(
        "Each dot is a group's "
        + ("mean; its bar is the 95% confidence interval." if center == "mean" else "median; its bar spans the middle half (25%–75%) of values.")
    )
if result.chart == "trend" or (measure.kind == DAILY and result.chart in ("means", "medians")):
    fitted = result.chart == "trend"
    frame = result.chart_data if fitted else data.daily
    st.altair_chart(series_chart(frame, data.groups, colors, measure.label, fitted), width="stretch")
    st.caption(
        "Thin lines are the daily values; dashed lines are each range's fitted trend."
        if fitted
        else "The daily values in each range."
    )
if result.chart == "weekday":
    st.altair_chart(weekday_chart(result.chart_data, colors, measure.label), width="stretch")
if result.chart == "scatter":
    st.altair_chart(scatter_chart(result.chart_data, colors, measure.label, second.measure.label), width="stretch")
    st.caption("Each dot is one day.")
if result.chart == "shares":
    st.altair_chart(shares_chart(result.chart_data, data.groups, colors, measure.label), width="stretch")

with st.expander("Table view"):
    for title, table in result.tables:
        st.markdown(f"**{title}**")
        st.dataframe(styled(table), hide_index=True, width="stretch")

selection = [
    f"Data: {SOURCES[source]}",
    f"Measure: {measure.label}",
    *([f"Compared by: {CATEGORICAL_FIELDS[compare_by]}"] if compare_by else []),
    *([f"Household type: {household}"] if household else []),
    *(f"Range {LETTERS[i]}: {r.text()}" for i, r in enumerate(ranges)),
    f"Technique: {method.name}",
    *([f"Second measure: {second.measure.label}"] if second is not None else []),
]
st.download_button(
    "Download this summary (Markdown)",
    to_markdown(result, selection),
    file_name=f"analysis-{key}-{measure.key}.md",
    mime="text/markdown",
)
