# DSAN6000 Big Data & Cloud Computing: Final Project
### Authors: Erin Brzusek and Jackson Howes

## Abstract 

New York City is one of the most recognizable cities in the world. The glitz and glamor of broadway theatres, the appeal of the incredible restaurant scene, and mindbending skyscrapers are contrasted with the likes of a homeless and housing insecure population not seen since the Great Depression:

> “In recent years, homelessness in New York City has reached the highest level since the Great Depression of the 1930s.” (via. *coalitionforthehomeless.org*)

Currently, New York City publishes ‘Stats & Reports’ on its over three-hundred homeless shelters to a public webpage daily. Unfortunately, these figures are static .pdfs that are overwritten daily and not conducive to modern data science techniques. The data is also scattered across multiple different reports, one describes ‘Pets Whose Owners Enter Homeless Shelters’ while another details ‘Encampment Cleanups and Aided Removals’. 

This project aims to create an interactive dashboard to house all of the data pertaining to the homeless population in the city. The mains tasks are to: 

- Preserve daily reports
- Capture historical trends
- Predict/forecast future needs
- Allow for the application of more modern analytical tools
- Simplify outputs for nontechnical audiences 


## Data Dashboard

The initial section of the dashboard contains the aggregate totals reported by NYC. The DHS census totals describe reported shelter population; intake statistics describe intake records, not current residents. A day-over-day change is flagged when it is 3 or more standard deviations from the average daily change over the previous 90 days.

It opens with **latest data at a glance**: the newest DHS census, with each group's change over 1, 7, and 28 days, and the newest intake day against the average of its last 4 same weekdays. Both sources are daily, so this replaces the "previous 12 hours" view proposed in issue #5.

![header](images/dashboard_1.png)

The DHS section also shows **where people are sheltered**: individuals per borough by facility type (adult, family with children, adult family), from DHS's monthly census by community district. Click a borough to see its community districts. NYC does not publish available beds, so this replaces the "available beds by location" view proposed in issue #5.

The synthetic intake-record profile section forecasts the day after the latest intake (November 11, 2026), using all synthetic records regardless of the filters. Method: Average of the last 4 same weekdays, which had the lowest average error when each of the last 56 days was forecast from only the days before it. The range covers 80% of those errors.

![forecast](images/dashboard_4.png)

The synthetic intake records also allow a user to pick a day and household type, then select a row to open the full record with its intake note and photo.

![photo](images/dashboard_3.png)

A second page, **Daily report**, shows the once-daily report (see [Generating the Daily Report](#generating-the-daily-report)).

A third page, **Analysis**, runs a statistical comparison the user sets up (issue #6):

1. **Data and measure.** Pick the DHS daily census or the synthetic intake records. Then pick the measure to compare:
   - a census series;
   - intakes per day;
   - a numeric intake field (age, children, housing instability, follow-up days, note length);
   - a categorical intake field (13, from household type to referral status).

   Intake record measures can compare the date ranges with each other, or the categories of another intake field (for example, age by household type). They can also be limited to one household type.
2. **Date ranges.** Choose 1 to 6 ranges. The defaults are the newest 90 days of data and the 90 days before.
3. **Technique.** A dropdown lists ten techniques, and each comes with a description of the question it answers, what it needs, what it assumes, and how to read it:
   - descriptive summary;
   - Welch's t-test;
   - Mann–Whitney U;
   - Welch's ANOVA;
   - Kruskal–Wallis;
   - linear trend with Newey–West errors;
   - day-of-week pattern;
   - Spearman correlation with a second measure;
   - category breakdown;
   - chi-square test.

   Techniques that can't run on the current selection are marked.

Before anything is calculated, a fail-safe checks the selection and lists every problem along with what to change. It checks:

- the date ranges are complete and in order;
- every range has data;
- the technique gets the number of groups it needs, and every group has the minimum observations;
- ranges don't overlap in tests between ranges;
- the measure type suits the technique;
- the values vary;
- chi-square expected counts are large enough;
- correlation has enough paired days;
- each weekday appears at least twice for the day-of-week pattern.

The result opens with a plain-language summary written from the numbers: direction, size (with a 95% interval and an effect size), and significance. Caveats tailored to the selection follow, for example:

- consecutive census days are strongly autocorrelated, so p-values overstate certainty;
- the intake records are synthetic;
- a range runs past the data.

A chart, a table view, and a Markdown download come last. Intake record measures are counted per value in Spark (`analysis_data.py`), so individual records never leave the cluster.

The calculations live in `analysis.py`, `census.py`, `daily_report.py`, `districts.py`, `forecast.py`, and `records.py`; run their tests with `uv run pytest`. To also check the real tables (for example, that the district totals match the daily report), point `DHS_DAILY_TEST_PATH` and `DHS_DISTRICT_TEST_PATH` at local copies of the curated Parquet.

## Spark Cluster (AWS)

### On the terminal of the master node, run:

```
cd ~/spark
./sbin/start-master.sh --host <IP_ADDRESS>
jps
```

**This code chunk is only required before ETL**:
```
mkdir -p "$HOME/spark/tmp"
export SPARK_LOCAL_DIRS="$HOME/spark/tmp"
export SPARK_MASTER_URL="spark://<MASTER_PRIVATE_IP>:7077"
uv run python etl/intake_to_parquet.py
```

### On the terminal of the worker nodes, run:

**This code chunk is only required before ETL**:
```
mkdir -p "$HOME/spark/tmp"
SPARK_LOCAL_DIRS="$HOME/spark/tmp" ./sbin/start-worker.sh spark://<MASTER_PRIVATE_IP>:7077
```

then:

```
cd ~/spark
./sbin/start-worker.sh spark://<IP_ADDRESS>:7077
jps
```

To stand down the master node, run:
```
./sbin/stop-master.sh
```

To stand down the worker nodes, run:
```
./sbin/stop-worker.sh
```

Then port-forward port 8080 on the master node to view Spark’s standalone Master UI. In VS Code, forward port 8080, then open http://localhost:8080

## Python Environment (uv)

Dependencies are managed with [uv](https://docs.astral.sh/uv/) and pinned in
`uv.lock`. Spark itself needs Java 17 or newer on every node, and the PyPI
`pyspark` version (4.3.0) must match the Spark install in `~/spark`.

Install uv once on the Spark master:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

From the repository root, create `.venv` with the pinned Python (3.14) and
all dependencies, including the notebook tools:

```bash
uv sync
```

Run commands inside the environment with `uv run` (no activation needed). For
the EDA notebook, select the `.venv` kernel (`.venv/bin/python`) in VS Code or
Jupyter. After pulling changes that touch `pyproject.toml` or `uv.lock`, run
`uv sync` again.

## Checks Before Pushing

Install the local pre-push checks once after `uv sync`:

```bash
uv run pre-commit install --hook-type pre-push
```

Each push then runs the full pytest suite and Ruff lint checks. GitHub Actions
runs those checks and a Gitleaks secret scan on every push and pull request as
well. You can run the checks manually with `uv run pytest` and
`uv run ruff check .`.

## Building the Intake Tables

The dashboard reads the intake records from curated Parquet tables rather than
the 4 GB source CSV. Build them once (and again whenever the source CSV
changes) on the Spark master. The CSV contains multiline fields, so Spark reads
it as one input partition. The job scans it twice, once for the smaller intake
table and once for notes and photos, to avoid shuffling and caching every field
together. This favors lower executor memory and scratch-space use over speed.
The ETL requests a 3 GiB executor heap by default; set `SPARK_EXECUTOR_MEMORY`
to override it if the worker memory available to Spark is different.
This step needs the AWS credentials described in
[AWS S3 Bucket](#aws-s3-bucket) because it writes to the bucket:

```bash
export SPARK_MASTER_URL="spark://<IP_ADDRESS>:7077"
uv run python etl/intake_to_parquet.py
```

This writes `s3a://dsan6000-nyc-dashboard-data/curated/intakes/` (every field
except the note and photo, partitioned by `intake_month`) and
`curated/intake_details/` (notes and photos, partitioned by `intake_date` so
the dashboard can open one record without scanning a month of photos), then
checks that the two output tables have matching row counts.

## Ingesting the DHS Daily Report

`etl/dhs_daily_ingest.py` pulls the full DHS Daily Report history (about
2,100 rows, one per day since March 2021) from the NYC Open Data API
(`k46n-sa2m`). It needs the same AWS credentials as above:

```bash
export SPARK_MASTER_URL="spark://<IP_ADDRESS>:7077"
uv run python etl/dhs_daily_ingest.py
```

Each run writes the API response as fetched to
`raw/dhs_daily/fetched_date=YYYY-MM-DD/` (CSV, so every day's report is
preserved) and rewrites `curated/dhs_daily/` (typed Parquet, used by the
dashboard). It refuses to write if any value fails to parse or a census date
repeats. Because every run re-fetches the whole history, a missed day is
filled in by the next run.

To run it every morning while the lab is up, add a cron entry on the master
(`crontab -e`). Cron starts with a minimal environment, so use absolute paths
and set the master URL in the line itself:

```cron
0 9 * * * cd $HOME/DSAN6000 && SPARK_MASTER_URL=spark://<MASTER_PRIVATE_IP>:7077 $HOME/.local/bin/uv run python etl/dhs_daily_ingest.py >> $HOME/dhs_daily_ingest.log 2>&1
```

AWS Academy credentials expire when the lab session ends, so paste the new
AWS Details block into `~/.aws/credentials` at the start of each session.
Runs with expired credentials fail at the S3 write and leave the bucket
unchanged.

## Ingesting the DHS Census by Community District

`etl/dhs_district_ingest.py` pulls DHS's "Individual Census by Borough,
Community District, and Facility Type" (`veav-vj3r`, about 5,700 rows: one
per community district per month since July 2018). It works like the daily
job: it re-fetches the whole history, keeps the response as fetched under
`raw/dhs_district/fetched_date=YYYY-MM-DD/`, and rewrites
`curated/dhs_district/`. Blank counts become 0 (with blanks as 0, every month
adds up to the daily report's total for that date).

```bash
export SPARK_MASTER_URL="spark://<MASTER_PRIVATE_IP>:7077"
uv run python etl/dhs_district_ingest.py
```

DHS adds one month at a time, so a weekly cron entry is plenty:

```cron
30 9 * * 1 cd $HOME/DSAN6000 && SPARK_MASTER_URL=spark://<MASTER_PRIVATE_IP>:7077 $HOME/.local/bin/uv run python etl/dhs_district_ingest.py >> $HOME/dhs_district_ingest.log 2>&1
```

## Generating the Daily Report

`etl/daily_report.py` writes one report per day (issue #4). It reads the
curated tables, fetches the NYC weather forecast
([Open-Meteo](https://open-meteo.com/)), active
[National Weather Service](https://www.weather.gov/documentation/services-web-api)
alerts, and recent NYC homelessness news
([GDELT](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/), with
Google News RSS added when GDELT is rate-limited or returns little). None of
these APIs needs a key. The report covers:

- **warnings**: overdue data sources, unusual census changes, weather hazards
  (feels-like 32°F or colder, the NYC Code Blue threshold; heat; heavy rain or
  snow; high wind), and active NWS alerts;
- occupancy with 1-, 7-, 28-day, and 1-year changes, and the newest borough
  breakdown;
- the newest intake day and the next-day forecast;
- the 3-day weather forecast and up to 8 headlines;
- each data source's newest date and status.

```bash
export SPARK_MASTER_URL="spark://<MASTER_PRIVATE_IP>:7077"
uv run python etl/daily_report.py
```

Each report is saved with the raw API responses it used to
`curated/daily_reports/report_date=YYYY-MM-DD/`, so past reports are kept;
rerunning on the same day replaces only that day's report. An API that fails
is noted in the report rather than stopping it. Run it after the daily ingest:

```cron
20 9 * * * cd $HOME/DSAN6000 && SPARK_MASTER_URL=spark://<MASTER_PRIVATE_IP>:7077 $HOME/.local/bin/uv run python etl/daily_report.py >> $HOME/daily_report.log 2>&1
```

The dashboard's **Daily report** page (in the sidebar) shows any saved report
and offers it as a Markdown download.

## Running the Dashboard

Set the Spark standalone master URL and start the dashboard:

```bash
export SPARK_MASTER_URL="spark://<IP_ADDRESS>:7077"
uv run streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

The dashboard reads the five curated tables built above and shows which ETL
job to run if one is missing. Set `DHS_DAILY_PATH`, `DHS_DISTRICT_PATH`,
`INTAKE_PARQUET_PATH`, `INTAKE_DETAILS_PATH`, or `DAILY_REPORTS_PATH` to read
them from somewhere other than `curated/dhs_daily/`, `curated/dhs_district/`,
`curated/intakes/`, `curated/intake_details/`, and `curated/daily_reports/`.

Open port 8501 through VS Code's port forwarding or an SSH tunnel; do not expose
the dashboard port publicly. `SPARK_MASTER_URL` defaults to `local[*]` if it is
not set. The dashboard reads the public S3 objects anonymously and caches the
daily report and the aggregated intake results for one hour.


## AWS S3 Bucket

In AWS Academy, open the lab’s AWS Details and copy its AWS CLI credentials/export block into the master terminal. 

On the master node terminal, open the credentials file:

First time:
```
mkdir -p ~/.aws
nano ~/.aws/credentials
```

Otherwise:
```
nano ~/.aws/credentials
```

In nano, paste the entire AWS Details block, including [default]:

```
[default]
aws_access_key_id = YOUR_ACCESS_KEY_ID
aws_secret_access_key = YOUR_SECRET_ACCESS_KEY
aws_session_token = YOUR_SESSION_TOKEN
```

Save with Ctrl+O, Enter, then exit with Ctrl+X. Keep the session token line if AWS Details provided one; temporary Academy credentials need it.

Then secure the file:

```
chmod 600 ~/.aws/credentials
```

Verify the credentials without printing them:

```
aws sts get-caller-identity
```

If that works, try an upload:
```
aws s3 cp \
  s3://dsan6000-final/nyc-shelters/intake_log.csv \
  s3://dsan6000-nyc-dashboard-data/source/nyc-shelters/intake_log.csv \
  --copy-props metadata-directive
```

**Public S3 Bucket Name: dsan6000-nyc-dashboard-data**

```
aws s3 ls s3://dsan6000-nyc-dashboard-data/ --recursive --no-sign-request
2026-11-20 16:31:18     221363 DHS_Daily_Report_20261120.csv
2026-11-20 16:26:36       3565 intakes_codebook.csv
2026-11-20 16:50:43 4055249999 source/nyc-shelters/intake_log.csv
```
