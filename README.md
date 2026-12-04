# DSAN6000 Big Data & Cloud Computing: Final Project
### Authors: Erin Brzusek and Jackson Howes

## Abstract 

New York City is one of the most recognizable cities in the world. The glitz and glamor of broadway theatres, the appeal of the incredible restaurant scene, and mindbending skyscrapers are contrasted with the likes of a homeless and housing insecure population not seen since the Great Depression:

> “In recent years, homelessness in New York City has reached the highest level since the Great Depression of the 1930s.” (via. *coalitionforthehomeless.org*)

Currently, New York City publishes *‘Stats & Reports’* on its over three-hundred homeless shelters to a public webpage daily. Unfortunately, these figures are static .pdfs that are overwritten daily and not conducive to modern data science techniques. The data is also scattered across multiple different reports, one describes *‘Pets Whose Owners Enter Homeless Shelters’* while another details *‘Encampment Cleanups and Aided Removals’*. 

This project aims to create an interactive dashboard to house all of the data pertaining to the homeless population in the city. The mains tasks are to: 

- Preserve daily reports
- Capture historical trends
- Predict/forecast future needs
- Allow for the application of more modern analytical tools
- Simplify outputs for nontechnical audiences 

## Data Dashboard

![home](images/dashboard_home.png)

The **dashboard** home page brings together the DHS shelter census and synthetic intake
records. Filter by census date, intake date range, and program; explore
population totals and trends, borough and district breakdowns, intake
forecasts, and individual records.

![daily](images/daily_report_home.png)

The **Daily report** tab allows users to browse saved reports by date, including warnings, census changes, borough
breakdowns, synthetic intake summaries, weather, alerts, news, and source
freshness. Download a report as Markdown.

![analysis](images/analysis_home.png)

The **Analysis** tab can compare a DHS census or synthetic intake measure across up to six date ranges.
Choose a statistical method; the page checks that the data supports it, then
shows a plain-language result, caveats, charts, tables, and a Markdown download.

The calculations live in `analysis.py`, `census.py`, `daily_report.py`, `districts.py`, `forecast.py`, and `records.py`; run their tests with `uv run pytest`. To also check the real tables (for example, that the district totals match the daily report), point `DHS_DAILY_TEST_PATH` and `DHS_DISTRICT_TEST_PATH` at local copies of the curated Parquet.

# Runbook

## Spark Cluster (AWS)

SSH to the master instance in VS Code using its Public DNS address. If you
plan to run ETL jobs, configure AWS credentials on the master as described in
[AWS S3 Bucket](#aws-s3-bucket); credentials are not needed just to read the
published data. Replace `<PRIVATE_IPS>` below with the master's private IP.

### Start the master

On the master node, run:

```bash
mkdir -p "$HOME/spark/tmp"
cd ~/spark
./sbin/start-master.sh --host <PRIVATE_IPS>
jps
```

`jps` should list `Master`.

### Start the workers

On each worker node, run:

```bash
mkdir -p "$HOME/spark/tmp"
cd ~/spark
SPARK_LOCAL_DIRS="$HOME/spark/tmp" ./sbin/start-worker.sh spark://<PRIVATE_IPS>:7077
jps
```

`jps` should list `Worker` on each worker node. To confirm that the workers
registered with the master, open the Spark Master UI: forward port 8080 in VS
Code and open <http://localhost:8080>.

### Check disk space

Run this on the master and every worker before ETL jobs:

```bash
df -h /
```

### Prepare to run ETL jobs

On the master, from the project directory, set the Spark connection and local
scratch directory before running an ETL command:

```bash
cd ~/DSAN6000
export SPARK_MASTER_URL="spark://<PRIVATE_IPS>:7077"
export SPARK_LOCAL_DIRS="$HOME/spark/tmp"
```

### Stop the cluster

Stop the workers first, running this on each worker node:

```bash
cd ~/spark
./sbin/stop-worker.sh
```

Then stop the master:

```bash
cd ~/spark
./sbin/stop-master.sh
```

### Troubleshooting

- **Workers are missing from the Master UI:** Check that the master and workers
  are running (`jps`) and that each worker started with the correct master
  private IP.
- **ETL reports “No space left on device”:** Run `df -h /` on every node. If a
  worker is full, inspect its Spark application work directories with:

  ```bash
  du -xhd1 "$HOME/spark/work" 2>/dev/null | sort -h
  ```

- **Clear stale work files on a full worker:** First confirm in the Master UI
  that no applications are running. On the affected worker, stop the worker
  process and confirm `Worker` is no longer listed by `jps`. Removing the work
  directory deletes local Spark application files and logs; do not do this
  while jobs are running.

  ```bash
  cd ~/spark
  ./sbin/stop-worker.sh
  jps
  rm -r "$HOME/spark/work"
  mkdir -p "$HOME/spark/work" "$HOME/spark/tmp"
  SPARK_LOCAL_DIRS="$HOME/spark/tmp" ./sbin/start-worker.sh spark://<PRIVATE_IPS>:7077
  df -h /
  ```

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

## Install Pre-Push Hooks to GitHub

Install the local pre-push checks once after `uv sync`:

```bash
uv run pre-commit install --hook-type pre-push
```

Each push then runs the full pytest suite and Ruff lint checks. GitHub Actions
runs those checks and a Gitleaks secret scan on every push and pull request as
well. You can run the checks manually with `uv run pytest` and
`uv run ruff check .`.

## AWS S3 Bucket

The project's published data is in the public
[dsan6000-nyc-dashboard-data S3 bucket](https://us-east-1.console.aws.amazon.com/s3/buckets/dsan6000-nyc-dashboard-data?region=us-east-1).
The dashboard reads these objects anonymously, so you can use the current
published data without running ETL or configuring AWS write credentials.

To ingest or refresh data, the master needs AWS credentials with write access
to the bucket. The ETL scripts currently read a `[default]` profile from
`~/.aws/credentials` and pass those credentials to Spark's S3A client.

### AWS Academy credentials

At the start of each lab session, open AWS Details and copy the current
credentials into `~/.aws/credentials` on the master. Temporary Academy
credentials expire when the lab ends, so refresh them each session. 

```bash
mkdir -p ~/.aws
nano ~/.aws/credentials
```

In nano, paste the AWS Details credentials under the `[default]` profile,
including the session token when provided:

```ini
[default]
aws_access_key_id = YOUR_ACCESS_KEY_ID
aws_secret_access_key = YOUR_SECRET_ACCESS_KEY
aws_session_token = YOUR_SESSION_TOKEN
```

Save with Ctrl+O, Enter, then exit with Ctrl+X. Secure the file and verify the
credentials without printing them:

```bash
chmod 600 ~/.aws/credentials
aws sts get-caller-identity
```

To list the public bucket contents from the CLI:

```bash
aws s3 ls s3://dsan6000-nyc-dashboard-data/ --recursive --no-sign-request
```

## ETL

Replace `<PRIVATE_IPS>` with the Spark master's private IP in commands that
set `SPARK_MASTER_URL`.

### Build the intake tables

The dashboard reads intake records from curated Parquet tables rather than the
4 GB source CSV. Build the tables once on the Spark master. The CSV contains multiline fields, so Spark reads
it as one input partition. The job scans it twice, once for the smaller intake
table and once for notes and photos, to avoid shuffling and caching every field
together. The ETL requests a 3 GiB executor heap by default; set `SPARK_EXECUTOR_MEMORY`
to override it if the worker memory available to Spark is different.
This job writes to the S3 bucket, so the master needs the credentials
described in [AWS S3 Bucket](#aws-s3-bucket):

```bash
export SPARK_MASTER_URL="spark://<PRIVATE_IPS>:7077"
uv run python etl/intake_to_parquet.py
```

This writes `s3a://dsan6000-nyc-dashboard-data/curated/intakes/` (every field
except the note and photo, partitioned by `intake_month`) and
`curated/intake_details/` (notes and photos, partitioned by `intake_date` so
the dashboard can open one record without scanning a month of photos), then
checks that the two output tables have matching row counts.

### Ingest the DHS daily census

`etl/dhs_daily_ingest.py` pulls the full DHS Daily Report history (about
2,100 rows, one per day since March 2021) from the NYC Open Data API
(`k46n-sa2m`). It needs the same AWS credentials as above:

```bash
export SPARK_MASTER_URL="spark://<PRIVATE_IPS>:7077"
uv run python etl/dhs_daily_ingest.py
```

Each run writes the API response as fetched to
`raw/dhs_daily/fetched_date=YYYY-MM-DD/` (CSV, so every day's report is
preserved) and rewrites `curated/dhs_daily/` (typed Parquet, used by the
dashboard). It refuses to write if any value fails to parse or a census date
repeats. Because every run re-fetches the whole history, a missed day is
filled in by the next run.

### Ingest the DHS district census

`etl/dhs_district_ingest.py` pulls DHS's "Individual Census by Borough,
Community District, and Facility Type" (`veav-vj3r`, about 5,700 rows: one
per community district per month since July 2018). It works like the daily
job: it re-fetches the whole history, keeps the response as fetched under
`raw/dhs_district/fetched_date=YYYY-MM-DD/`, and rewrites
`curated/dhs_district/`. Blank counts become 0 (with blanks as 0, every month
adds up to the daily report's total for that date).

```bash
export SPARK_MASTER_URL="spark://<PRIVATE_IPS>:7077"
uv run python etl/dhs_district_ingest.py
```

### Generate the daily report

`etl/daily_report.py` writes one report per day. It reads the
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
export SPARK_MASTER_URL="spark://<PRIVATE_IPS>:7077"
uv run python etl/daily_report.py
```

Each report is saved with the raw API responses it used to
`curated/daily_reports/report_date=YYYY-MM-DD/`, so past reports are kept;
rerunning on the same day replaces only that day's report. An API that fails
is noted in the report rather than stopping it. Run it after the daily ingest.

The dashboard's **Daily report** page (in the sidebar) shows any saved report
and offers it as a Markdown download.

### Run manually (AWS Academy)

AWS Academy is best suited to manual runs because the lab can stop and its
credentials expire. Start the lab and Spark cluster, refresh the credentials
as described in [AWS S3 Bucket](#aws-s3-bucket), then run the needed commands
from the repository directory on the master:

```bash
cd ~/DSAN6000
export SPARK_MASTER_URL="spark://<PRIVATE_IPS>:7077"
export SPARK_LOCAL_DIRS="$HOME/spark/tmp"

# Run once, and again only when the intake source changes:
uv run python etl/intake_to_parquet.py
```

Run the daily ingest and then the report:

```bash
uv run python etl/dhs_daily_ingest.py &&
uv run python etl/daily_report.py
```

Run the district ingest weekly or whenever you want to refresh that table:

```bash
uv run python etl/dhs_district_ingest.py
```

The daily report uses the latest successfully ingested data. If a command in
an `&&` chain fails, later commands in that chain do not run.

### Schedule with cron (persistent AWS)

For a persistent AWS master, cron can run the daily census ingest, daily
report, and weekly district ingest. The instance and Spark cluster must be
running, and credentials must remain valid. The ETL code currently requires a
`[default]` profile in `~/.aws/credentials`; an EC2 instance role alone will
not work until the credential-loading code is updated.

Check the server timezone with `date`, then edit the master user's crontab:

```bash
crontab -e
```

Add these lines, replacing `<PRIVATE_IPS>` with the master's private IP. The
report is scheduled after the daily ingest and, on Mondays, after the district
ingest. 

```cron
0 9 * * * cd $HOME/DSAN6000 && SPARK_LOCAL_DIRS=$HOME/spark/tmp SPARK_MASTER_URL=spark://<PRIVATE_IPS>:7077 $HOME/.local/bin/uv run python etl/dhs_daily_ingest.py >> $HOME/dhs_daily_ingest.log 2>&1
20 9 * * 1 cd $HOME/DSAN6000 && SPARK_LOCAL_DIRS=$HOME/spark/tmp SPARK_MASTER_URL=spark://<PRIVATE_IPS>:7077 $HOME/.local/bin/uv run python etl/dhs_district_ingest.py >> $HOME/dhs_district_ingest.log 2>&1
40 9 * * * cd $HOME/DSAN6000 && SPARK_LOCAL_DIRS=$HOME/spark/tmp SPARK_MASTER_URL=spark://<PRIVATE_IPS>:7077 $HOME/.local/bin/uv run python etl/daily_report.py >> $HOME/daily_report.log 2>&1
```

Verify the entries with `crontab -l` and check `systemctl is-active cron`.
Each job appends output to its log under `~/`.

## Running the Dashboard

The dashboard reads the five curated tables from the published public S3 data,
so you can use it without running ETL or configuring AWS write credentials.
From the repository directory:

```bash
cd ~/DSAN6000
export SPARK_MASTER_URL="spark://<PRIVATE_IPS>:7077"
uv run streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Set `DHS_DAILY_PATH`, `DHS_DISTRICT_PATH`, `INTAKE_PARQUET_PATH`,
`INTAKE_DETAILS_PATH`, or `DAILY_REPORTS_PATH` to use locations other than
`curated/dhs_daily/`, `curated/dhs_district/`, `curated/intakes/`,
`curated/intake_details/`, and `curated/daily_reports/`.

Forward port 8501 through VS Code or an SSH tunnel; do not expose the dashboard
port publicly. `SPARK_MASTER_URL` defaults to `local[*]` if it is not set. The
dashboard caches the daily report and aggregated intake results for one hour.
