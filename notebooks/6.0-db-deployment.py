# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Model Deployment for AML Alert Triage
#
# This notebook deploys the saved machine learning pipeline as a REST API and tests how accurate and
# how fast it is. The service lives in the `aml` package, which holds the code of feature
# engineering and of the ML pipeline in a form that a server can import:
#
# | Module                 | Contents                                                             |
# | ---------------------- | -------------------------------------------------------------------- |
# | `aml.features`         | The features, in batch with DuckDB and online with account histories |
# | `aml.state`            | Saving the account histories after day 8 as a snapshot               |
# | `aml.modeling.train`   | Training with the tuned settings                                     |
# | `aml.modeling.predict` | Scoring and explanations                                             |
# | `aml.api`              | The FastAPI service and its request and response schemas             |
#
# The notebook first checks that the package agrees with the earlier results, then starts the
# service and measures it. Each section answers one question:
#
# | Section            | Question                                                     |
# | ------------------ | ------------------------------------------------------------ |
# | Parity             | Does the package reproduce the earlier features and scores?  |
# | Service            | Does the API answer correctly and reject bad input?          |
# | Accuracy and speed | Are the alerts the same, and how fast is a request or batch? |
# | Bottlenecks        | Where does the time go?                                      |
# | Optimizations      | What does each one gain?                                     |

# %% [markdown]
# ## Setup
#
# Unlike the earlier notebooks, this one imports the `aml` package, since testing the package is
# its purpose. `httpx2` calls the API over HTTP, as any other client would. We turn off the
# package's log lines and keep temporary files in a scratch folder:

# %%
import os
from pathlib import Path
import pickle
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import duckdb
import numpy as np
import pandas as pd

import joblib

import matplotlib.pyplot as plt

import httpx2

from loguru import logger
import psutil

from aml.api.schemas import TransactionIn
from aml.features import INPUTS, batch_features, build_state, replay
from aml.modeling.predict import RawTransaction, Scorer

logger.disable("aml")
SCRATCH_DIR = Path(tempfile.mkdtemp())

# %% [markdown]
# We define shared visualization settings for consistent plots:

# %%
SERVICE_COLOR = "#6250d6"
BASELINE_COLOR = "#eda100"

plt.rcParams.update({
    "figure.dpi": 100,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e4e3df",
    "axes.axisbelow": True,
})

# %% [markdown]
# All plots are saved as PDF figures to be included in the report:

# %%
FIGURES_DIR = Path("../reports/figures")


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save a figure to the reports folder as a PDF."""
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})


# %% [markdown]
# The measurements run on four logical CPUs, a limit that the service and the training process
# started below inherit. The service shares them with its only client, so the measured times include
# the client's work, but no real network. The output names the machine, which runs WSL2 on Windows,
# and its allocated memory:

# %%
os.sched_setaffinity(0, range(4))

cpu_info = Path("/proc/cpuinfo").read_text().splitlines()
cpu_model = next(line for line in cpu_info if line.startswith("model name")).split(": ")[1]
cpus = len(os.sched_getaffinity(0))
memory_gb = psutil.virtual_memory().total / 1e9

print(f"{cpu_model}, {cpus} of {os.cpu_count()} logical CPUs, {memory_gb:.1f} GB of memory")
print(platform.platform())

# %% [markdown]
# ## 1. Parity
#
# The code for the features and the model now exists twice, in the notebooks and in the package. If
# the two versions differed, the API could score transactions differently from the evaluation of the
# ML pipeline. We therefore compare the batch features, the online features, and a retrained model
# with the earlier results.
#
# ### 1.1. Batch features
#
# The package's batch features should reproduce the feature table of feature engineering exactly:

# %%
DATA_DIR = Path("../data/processed/hi-small")
MODELS_DIR = Path("../models")

con = duckdb.connect(config={"memory_limit": "2GB"})
con.execute("SET enable_progress_bar = false")
con.execute(f"""
    CREATE TABLE transactions AS
    FROM read_parquet('{DATA_DIR}/*/day=*/*.parquet', hive_partitioning = true)
    ORDER BY timestamp, transaction_id
""")

table = pd.read_parquet("../data/processed/features/hi-small", columns=["transaction_id", *INPUTS])
table = table.set_index("transaction_id")
ported = batch_features(con, "transactions").loc[table.index]

pd.testing.assert_frame_equal(ported, table, check_dtype=False, check_exact=True)
print(f"All {len(ported):,} rows match")
del ported  # Free memory for the measurements

# %% [markdown]
# ### 1.2. Online features
#
# The batch features come from queries over the whole table, which the API can't run for every
# request. Instead, it keeps each account's history in memory and updates it one transaction at a
# time, with the same rules. Building the histories from days 1-8 takes far longer than loading them
# from a file, so `aml.state` saves them once as a _snapshot_, which the service loads:

# %%
snapshot_path = MODELS_DIR / "account_state.pkl"

start = time.perf_counter()
snapshot = pickle.loads(snapshot_path.read_bytes())
load_seconds = time.perf_counter() - start

snapshot_mb = snapshot_path.stat().st_size / 1e6
print(f"Snapshot of {len(snapshot.accounts):,} accounts loaded in {load_seconds:.1f} s")
print(f"Snapshot file: {snapshot_mb:.0f} MB")

# %% [markdown]
# Feeding the test days (9-10) through it, in time order, has to give the same features as the
# table:

# %%
test_rows = con.execute("FROM transactions WHERE day >= DATE '2022-09-09' AND day <= DATE '2022-09-10'").df()

start = time.perf_counter()
online = replay(test_rows, snapshot)
replay_seconds = time.perf_counter() - start

test_features = table.loc[test_rows["transaction_id"], INPUTS]
online.index = test_features.index
pd.testing.assert_frame_equal(online, test_features, check_dtype=False, check_exact=True)

microseconds = replay_seconds / len(online) * 1e6
print(f"All {len(online):,} test rows match, at {microseconds:.0f} µs per transaction")

# %% [markdown]
# ### 1.3. Model
#
# Finally, `aml.modeling.train` retrains the pipeline with the settings in the model card. Its
# scores on the test days should match those of the saved model:

# %%
retrained_dir = SCRATCH_DIR / "retrained"
subprocess.run(
    [
        *(sys.executable, "-m", "aml.modeling.train"),
        *("--models-dir", str(retrained_dir), "--scores-dir", str(retrained_dir)),
    ],
    check=True,
    stdout=subprocess.DEVNULL,
)

saved = joblib.load(MODELS_DIR / "model.joblib")
retrained = joblib.load(retrained_dir / "model.joblib")

saved_scores = saved.predict_proba(test_features)[:, 1]
retrained_scores = retrained.predict_proba(test_features)[:, 1]
print(f"Largest difference in a test score: {np.abs(saved_scores - retrained_scores).max():.2e}")

# %% [markdown]
# Every feature matches exactly, and the scores of the two models differ by no more than the
# rounding error of a 64-bit number, so the package reproduces the earlier results.

# %% [markdown]
# ## 2. Service
#
# The service loads five files once, when it starts: the model, its card, the USD rates, the account
# numbers, and the snapshot. Its _clock_ is the minute of the latest transaction that it has seen.
# It has four endpoints:
#
# | Endpoint            | Purpose                                                   |
# | ------------------- | --------------------------------------------------------- |
# | `GET /health`       | Show the status, threshold, account count, and clock      |
# | `POST /score`       | Score one transaction and add it to the account histories |
# | `POST /score/batch` | The same for many transactions, in time order             |
# | `POST /explain`     | Score without recording, with each feature's contribution |
#
# The request schema is the data contract: a transaction has the fields of a raw AMLworld row except
# the label, and anything else is rejected before it reaches the model. We start the service as a
# separate process, as in production, and wait until it answers:

# %%
PORT = 8001
API_URL = f"http://127.0.0.1:{PORT}"


def start_service(fast: bool = True) -> tuple[subprocess.Popen, float]:
    """Start the API in its own process and return it with its startup time."""
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", PORT)) != 0, f"Port {PORT} is already in use"

    environment = {**os.environ, "AML_FAST_SCORING": "1" if fast else "0"}
    command = [sys.executable, "-m", "uvicorn", "aml.api.main:app", "--port", str(PORT)]
    command += ["--log-level", "warning"]

    start = time.perf_counter()
    process = subprocess.Popen(command, cwd="..", env=environment)

    while process.poll() is None:
        try:
            httpx2.get(f"{API_URL}/health")
            return process, time.perf_counter() - start
        except (httpx2.ConnectError, httpx2.ConnectTimeout):  # Still loading, so not listening yet
            time.sleep(0.2)

    raise RuntimeError(f"The service stopped with exit code {process.returncode}")


service, startup_seconds = start_service()
client = httpx2.Client(base_url=API_URL)
startup_gb = psutil.Process(service.pid).memory_info().rss / 1e9

print(f"Started in {startup_seconds:.1f} s, with {startup_gb:.2f} GB of resident memory")
client.get("/health").json()

# %% [markdown]
# The test days arrive as they would from a bank: raw rows with account IDs and amounts in their own
# currencies. We rebuild these rows from the processed tables. The output shows their load on the
# service, followed by the first request:

# %%
raw_rows = con.execute(f"""
    SELECT
        t.transaction_id, strftime(t.timestamp, '%Y-%m-%dT%H:%M:00') AS timestamp,
        t.from_bank, s.account AS from_account, t.to_bank, r.account AS to_account,
        t.amount_paid, t.payment_currency, t.amount_received, t.receiving_currency,
        t.payment_format
    FROM transactions AS t
    JOIN '{DATA_DIR}/accounts.parquet' AS s ON t.sender = s.account_id
    JOIN '{DATA_DIR}/accounts.parquet' AS r ON t.receiver = r.account_id
    WHERE t.day >= DATE '2022-09-09' AND t.day <= DATE '2022-09-10'
    ORDER BY t.timestamp, t.transaction_id
""").df()

per_minute = raw_rows.groupby("timestamp").size()
print(f"Mean load: {len(raw_rows) / (2 * 86400):.1f} transactions per second")
print(f"Busiest minute: {per_minute.max() / 60:.1f} transactions per second")

payloads = raw_rows.drop(columns="transaction_id").to_dict(orient="records")
payloads[0]

# %% [markdown]
# Invalid requests are rejected with a status code that says why. A wrong or missing field fails the
# schema (422). A transaction before the clock is a conflict (409) because the histories have
# already moved past it. One more than 24 hours after the clock is also a conflict, since a single
# wrong date would otherwise move the clock ahead and block the transactions that follow:

# %%
checks = {
    "Unknown currency": {**payloads[0], "payment_currency": "Doubloon"},
    "Negative amount": {**payloads[0], "amount_paid": -5.0},
    "Bank ID with letters": {**payloads[0], "from_bank": "bank-1"},
    "Missing field": {key: value for key, value in payloads[0].items() if key != "payment_format"},
    "Out of time order": {**payloads[0], "timestamp": "2022-09-08T23:00:00"},
    "Far after the clock": {**payloads[0], "timestamp": "2999-01-01T00:00:00"},
}
pd.Series({name: client.post("/score", json=body).status_code for name, body in checks.items()})

# %% [markdown]
# `POST /explain` answers what-if questions, so it must not record anything. We explain the first
# transaction and check that the service's state stays the same. The output shows the five features
# that contribute most to the score, in log-odds, where a positive contribution raises the score:

# %%
before = client.get("/health").json()
explanation = client.post("/explain", json=payloads[0]).json()
assert client.get("/health").json() == before

print(f"Score: {explanation['score']:.2e}, alert: {explanation['alert']}")
pd.DataFrame(explanation["contributions"]).head().round(3)

# %% [markdown]
# ## 3. Accuracy and speed
#
# The test days are replayed through the API in time order. The first 2,000 transactions go one
# request at a time, as a stream would deliver them, and we time each request:

# %%
SINGLE = 2000  # Transactions sent one request at a time


def stream(client: httpx2.Client, bodies: list[dict]) -> tuple[list[dict], list[float]]:
    """Score transactions one request at a time and return their results and latencies."""
    results, latencies = [], []
    for body in bodies:
        start = time.perf_counter()
        response = client.post("/score", json=body)
        latencies.append(time.perf_counter() - start)
        results.append(response.json())

    return results, latencies


api_results, latencies = stream(client, payloads[:SINGLE])
latency_ms = pd.Series(latencies) * 1000

print(f"Requests from {payloads[0]['timestamp']} to {payloads[SINGLE - 1]['timestamp']}")
latency_ms.describe(percentiles=[0.5, 0.95, 0.99])[["50%", "95%", "99%", "max"]].round(2)

# %% [markdown]
# A request takes 1.51 ms at the median, and 99% of the requests take at most 2.19 ms. The rest of
# the transactions go in batches. We time 50 batches each of 10, 100, and 1,000 transactions, then
# send the remaining transactions in batches of 1,000:

# %%
BATCH_SIZES = [10, 100, 1000]
TIMED_BATCHES = 50
position = SINGLE
batch_seconds = {}


def score_batch(client: httpx2.Client, bodies: list[dict]) -> list[dict]:
    """Score transactions in one request and return their results."""
    response = client.post("/score/batch", json={"transactions": bodies}, timeout=60)
    return response.json()["results"]


for size in BATCH_SIZES:
    batch_seconds[size] = []
    for _ in range(TIMED_BATCHES):
        start = time.perf_counter()
        api_results += score_batch(client, payloads[position : position + size])
        batch_seconds[size].append(time.perf_counter() - start)
        position += size

start = time.perf_counter()
while position < len(payloads):
    api_results += score_batch(client, payloads[position : position + BATCH_SIZES[-1]])
    position += BATCH_SIZES[-1]
rest_seconds = time.perf_counter() - start

timed = SINGLE + TIMED_BATCHES * sum(BATCH_SIZES)
rest = len(payloads) - timed
print(f"Scored {len(api_results):,} transactions")
print(f"The last {rest:,} took {rest_seconds:.1f} s, {rest / rest_seconds:,.0f} per second")

# %% [markdown]
# The API's scores and alert flags should equal the offline scores and alerts of the ML pipeline,
# transaction for transaction:

# %%
offline = pd.read_parquet("../data/processed/scores/hi-small/scores.parquet")
offline = offline.set_index("transaction_id").loc[raw_rows["transaction_id"]]

api = pd.DataFrame(api_results, index=offline.index)
replayed = offline.assign(api_score=api["score"], api_alert=api["alert"])

score_difference = (replayed["api_score"] - replayed["score"]).abs().max()
print(f"Largest difference in a score: {score_difference:.2e}")
print(f"Alerts that differ: {(replayed['api_alert'] != replayed['alert']).sum()}")

day = replayed["timestamp"].dt.day.rename("day")
outcome = replayed.groupby(day).agg(alerts=("api_alert", "sum"), laundering=("is_laundering", "sum"))
outcome["found"] = (replayed["api_alert"] & replayed["is_laundering"]).groupby(day).sum()
outcome.loc["both"] = outcome.sum()
outcome["recall"] = outcome["found"] / outcome["laundering"]
outcome["precision"] = outcome["found"] / outcome["alerts"]
outcome.round(3)

# %% [markdown]
# No score or alert differs, so the alerts, recall, and precision are those of the offline
# evaluation. Day 9 still raises more alerts than the capacity of 1,000.
#
# Before the service stops, we take two more measurements. The latency of 2,000 empty requests
# (`GET /health`, with no body and no scoring) shows the cost of HTTP itself, and the resident memory
# shows how much the service grew during the replay:

# %%
health_seconds = []
for _ in range(2000):
    start = time.perf_counter()
    client.get("/health")
    health_seconds.append(time.perf_counter() - start)

empty_ms = pd.Series(health_seconds).median() * 1000
replay_gb = psutil.Process(service.pid).memory_info().rss / 1e9
print(f"Empty request: {empty_ms:.2f} ms at the median")
print(f"Resident memory after the replay: {replay_gb:.2f} GB")

service.terminate()
service.wait()
client.close()

# %% [markdown]
# ## 4. Bottlenecks
#
# To see where the time of one request goes, we repeat its steps in this process, on the same first
# 2,000 transactions and a fresh copy of the service's state. What these steps leave of the median
# latency splits into the empty request, measured above, and the JSON body and response model.
#
# The service scores with the _booster_, LightGBM's trained trees called directly on a NumPy array.
# The full scikit-learn pipeline is timed after it on the same row. It isn't part of the request, so
# we print it apart from the table:

# %%
scorer = Scorer.load(MODELS_DIR, DATA_DIR)
steps = {"validation": [], "features": [], "model, booster": [], "model, pipeline": []}

for body in payloads[:SINGLE]:
    start = time.perf_counter()
    raw = RawTransaction(**TransactionIn.model_validate(body).model_dump())
    validated = time.perf_counter()
    row = scorer.state.observe(scorer.to_transaction(raw))
    featured = time.perf_counter()
    scorer.predict_fast([row])
    boosted = time.perf_counter()
    scorer.predict([row])
    piped = time.perf_counter()

    steps["validation"].append(validated - start)
    steps["features"].append(featured - validated)
    steps["model, booster"].append(boosted - featured)
    steps["model, pipeline"].append(piped - boosted)

step_seconds = pd.DataFrame(steps)
timestamps = raw_rows["timestamp"].iloc[:SINGLE]
new_minute = timestamps.ne(timestamps.shift()).to_numpy()
flush_ms = step_seconds.loc[new_minute, "features"] * 1000
print(f"Features of the requests that start a new minute (ms): {flush_ms.round(2).tolist()}")

step_ms = step_seconds.median() * 1000
pipeline_ms = step_ms.pop("model, pipeline")
print(f"Pipeline instead of the booster: {pipeline_ms:.2f} ms at the median")

json_ms = latency_ms.median() - empty_ms - step_ms.sum()
http_ms = pd.Series({"empty request": empty_ms, "JSON body and response model": json_ms})
step_ms = pd.concat([http_ms, step_ms])
pd.DataFrame({"median_ms": step_ms, "share_of_latency": step_ms / latency_ms.median()}).round(3)

# %% [markdown]
# Called for every request, the full pipeline would be the bottleneck. It needs 4.45 ms per
# transaction because it builds a one-row DataFrame and runs the encoder before LightGBM sees the
# row. This is over 35 times the 0.13 ms of the booster. With the booster, most of the time goes to
# HTTP: the empty request takes 1.09 ms, or 72.5% of the median latency of 1.51 ms, and the JSON body
# and response model take about 0.22 ms more. Validation and the feature update take under 0.1 ms
# together.
#
# A request that starts a new minute first applies the last minute's transactions to the histories,
# which takes 5.3-8.4 ms. Only three of the 2,000 requests do this, so the cost can show only above
# the 99th percentile.
#
# In batches of 1,000, the same steps divide the time differently. We time them on the next 20
# batches, which continue from the same state:

# %%
batch_steps = {"validation": [], "features": [], "model, booster": [], "model, pipeline": []}

for first in range(SINGLE, SINGLE + 20_000, 1000):
    bodies = payloads[first : first + 1000]
    start = time.perf_counter()
    raws = [RawTransaction(**TransactionIn.model_validate(body).model_dump()) for body in bodies]
    validated = time.perf_counter()
    rows = [scorer.state.observe(scorer.to_transaction(raw)) for raw in raws]
    featured = time.perf_counter()
    scorer.predict_fast(rows)
    boosted = time.perf_counter()
    scorer.predict(rows)
    piped = time.perf_counter()

    batch_steps["validation"].append(validated - start)
    batch_steps["features"].append(featured - validated)
    batch_steps["model, booster"].append(boosted - featured)
    batch_steps["model, pipeline"].append(piped - boosted)

batch_ms = pd.DataFrame(batch_steps).median() * 1000
batch_ms.round(1)

# %% [markdown]
# In a batch of 1,000, the fixed cost of the request is shared, and the work on the transactions
# dominates. The feature updates take 21.5 ms, the booster 12.1 ms, and validation 3.7 ms. Together
# they make up about 37 ms of the 46 ms that a batch request takes at the median (see Batching). The
# pipeline needs 17.5 ms for the same rows, so here it takes only 1.4 times as long as the booster,
# against over 35 times for a single request.

# %% [markdown]
# ## 5. Optimizations
#
# The service scores with the booster, accepts batches, and starts from a snapshot. This section
# measures the gain from each one.
#
# ### 5.1. Scoring with the booster
#
# The scikit-learn pipeline builds a one-row DataFrame, encodes it, and passes it to LightGBM. The
# service instead encodes the row itself and calls the booster on a NumPy array. To measure the gain
# end to end, we start the service again with a setting that selects the pipeline, and stream the
# same transactions. The scores must stay the same:

# %%
baseline_service, _ = start_service(fast=False)

with httpx2.Client(base_url=API_URL) as baseline_client:
    baseline_results, baseline_latencies = stream(baseline_client, payloads[:SINGLE])

baseline_service.terminate()
baseline_service.wait()

assert baseline_results == api_results[:SINGLE]

baseline_ms = pd.Series(baseline_latencies) * 1000
both = pd.DataFrame({"pipeline": baseline_ms, "booster": latency_ms})
both.describe(percentiles=[0.5, 0.95, 0.99]).loc[["50%", "95%", "99%", "max"]].round(2)

# %% [markdown]
# The booster cuts the median latency from 6.51 ms to 1.51 ms and the 99th percentile from 14.26 ms
# to 2.19 ms. The two distributions, shown on a log scale, barely overlap:

# %%
fig, ax = plt.subplots(figsize=(6.3, 2.7), layout="constrained")

lowest = min(latency_ms.min(), baseline_ms.min())
highest = max(latency_ms.max(), baseline_ms.max())
bins = np.geomspace(lowest, highest, 60)
ticks = [1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100]

ax.hist(baseline_ms, bins, color=BASELINE_COLOR, alpha=0.7, label="Pipeline")
ax.hist(latency_ms, bins, color=SERVICE_COLOR, alpha=0.7, label="Booster")
ax.set_xscale("log")
ax.set_xticks(ticks, labels=[f"{tick:g}" for tick in ticks])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlim(lowest, highest)
ax.set_xlabel("Latency of one request (ms)")
ax.set_ylabel("Requests")
ax.set_title("Latency of single requests")
ax.legend(frameon=False)

save_figure(fig, "p6-deployment-speed")
plt.show()

# %% [markdown]
# ### 5.2. Batching
#
# Batching spreads the fixed cost of a request over many transactions. The throughput is that of one
# client that sends its requests in sequence, computed from the total time of the timed requests:

# %%
request_seconds = {1: pd.Series(latencies)}
request_seconds |= {size: pd.Series(seconds) for size, seconds in batch_seconds.items()}

median_ms = {size: times.median() * 1000 for size, times in request_seconds.items()}
per_second = {size: size * len(times) / times.sum() for size, times in request_seconds.items()}

columns = {"median_ms_per_request": median_ms, "transactions_per_second": per_second}
throughput = pd.DataFrame(columns).rename_axis("batch_size")
throughput.round({"median_ms_per_request": 2, "transactions_per_second": 0})

# %% [markdown]
# Batches of 10 already give 7 times the throughput of single requests, and batches of 1,000 give 35
# times. The much longer run over the rest of the test days reached a lower rate of 17,606 per
# second. The price of a batch is the wait, since a transaction is scored only when its batch is
# sent.

# %% [markdown]
# ### 5.3. Startup
#
# Without the snapshot, the service would rebuild the account histories from days 1-8 at every
# start. We time this rebuild, to compare it with the loading times below:

# %%
history = con.execute("FROM transactions WHERE day <= DATE '2022-09-08'").df()

start = time.perf_counter()
rebuilt = build_state(history)
rebuild_seconds = time.perf_counter() - start

print(f"Rebuilt the history of {len(rebuilt.accounts):,} accounts")

# %% [markdown]
# The snapshot is saved with plain pickle rather than joblib, the usual format for scikit-learn
# models. joblib's unpickler is written in Python, so for an object of many small parts, such as
# hundreds of thousands of accounts, plain pickle loads much faster. We save the rebuilt histories
# in both formats and load each one:

# %%
pickle_path = SCRATCH_DIR / "account_state.pkl"
joblib_path = SCRATCH_DIR / "account_state.joblib"
pickle_path.write_bytes(pickle.dumps(rebuilt))
joblib.dump(rebuilt, joblib_path)

start = time.perf_counter()
pickle.loads(pickle_path.read_bytes())
pickle_seconds = time.perf_counter() - start

start = time.perf_counter()
joblib.load(joblib_path)
joblib_seconds = time.perf_counter() - start

startup = {
    "Rebuilding the histories": rebuild_seconds,
    "Loading the snapshot with pickle": pickle_seconds,
    "Loading the snapshot with joblib": joblib_seconds,
    "Service startup": startup_seconds,
}
shutil.rmtree(SCRATCH_DIR)
pd.Series(startup).round(1)

# %% [markdown]
# Rebuilding the histories alone takes 64.4 s, while the service is ready in 4.2 s with the
# snapshot. The format matters too, since joblib would add over 7 s to every start.

# %% [markdown]
# ## Conclusions
#
# The API serves the saved ML pipeline without changing a single alert:
#
# | Check            | Result                                                     |
# | ---------------- | ---------------------------------------------------------- |
# | Batch features   | All 5,078,345 rows match the feature table exactly         |
# | Online features  | All 862,792 test rows match exactly, at 45 µs each         |
# | Retrained model  | Test scores within 1.11e-16 of the saved model             |
# | Replay over HTTP | Identical scores and alerts, recall 58.4%, precision 26.3% |
#
# - **Bad input.** A wrong or missing field gets status 422, and a transaction before the clock or
#   more than 24 hours after it gets 409.
# - **Latency.** On four logical CPUs shared with the client, one transaction takes 1.51 ms at the
#   median, 2.19 ms at the 99th percentile, and 10.91 ms at most.
# - **Load.** One client that streams single requests scores 642 transactions per second, which is
#   39 times the load of the busiest minute of the test days (16.6 per second).
# - **Memory.** The service holds 1.24 GB after startup and 1.30 GB after the replay.
# - **Bottlenecks.** With the booster, most of a single request goes to HTTP (1.09 of 1.51 ms). In a
#   batch of 1,000, the largest step is updating the account histories (21.5 of 46 ms).
# - **Booster over pipeline.** Calling LightGBM on a NumPy array instead of the scikit-learn
#   pipeline cuts the median latency 4.3 times, from 6.51 ms to 1.51 ms, with the same scores.
# - **Batching.** In the timed requests, batches of 1,000 raise the throughput from 642 to 22,184
#   transactions per second. Over the last 805,292 test transactions, they sustain 17,606 per
#   second, which is 21% less.
# - **Startup.** The service starts in 4.2 s from the snapshot, against 64.4 s to rebuild the
#   histories. Pickle loads the snapshot in 1.1 s, against 8.5 s with joblib.
