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
# # Data Pipeline for AMLworld Transactions
#
# This notebook builds a data processing pipeline that turns IBM's AMLworld files into validated
# Parquet tables for the models of the alert triage system. It continues the value chain from the
# previous project and automates its acquisition, cleaning, and transformation. The pipeline never
# loads a transactions file into memory, so the same code also handles HI-Large. In CRISP-ML(Q),
# it covers the data collection, data verification, and data preparation tasks. It has five
# stages:
#
# | Stage          | Task                             | Output             | On failure          |
# | -------------- | -------------------------------- | ------------------ | ------------------- |
# | Acquisition    | Download files, verify checksums | Verified raw files | Retry, then stop    |
# | Validation     | Check the header and every row   | Valid rows by day  | Stop, or quarantine |
# | Patterns       | Parse attempts, link them        | Attempt tables     | Stop, or quarantine |
# | Transformation | Split off the tail, enrich rows  | Clean rows by day  | Stop                |
# | Publication    | Reconcile, swap in the output    | Published dataset  | Stop, keep the old  |
#
# After building the pipeline, the notebook tests it with four questions:
#
# 1. Does its output agree with the earlier, in-memory cleaning of the same data?
# 2. Does every fault end as expected, without harming the published data?
# 3. Does the same code handle data that doesn't fit in memory?
# 4. How much does the storage format save later queries?

# %% [markdown]
# ## Setup
#
# The pipeline runs on DuckDB, an embedded database that stays within a memory limit by spilling
# to disk, and writes partitioned Parquet directly. `loguru` handles the logging, and `psutil`
# measures memory:

# %%
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import tempfile
import threading
import time

import duckdb
import numpy as np
import pandas as pd

from IPython.display import display
import matplotlib.pyplot as plt

from loguru import logger
import psutil

# %% [markdown]
# We define shared visualization settings for consistent plots:

# %%
PIPELINE_COLOR = "#6250d6"
PANDAS_COLOR = "#c27c00"
NEUTRAL_COLOR = "#52514e"

plt.rcParams.update({
    "figure.dpi": 100,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e4e3df",
    "axes.axisbelow": True,
    "axes.titlepad": 12,
})

# %% [markdown]
# All plots are saved as PDF figures for the report. The files carry no creation date, so that a
# file only changes when its plot does:

# %%
FIGURES_DIR = Path("../reports/figures")


def save_figure(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})


# %% [markdown]
# ## 1. Configuration
#
# The pipeline's settings live in one place. The data can't say how many bad rows to tolerate, so
# the tolerances are judgment calls:

# %%
# Folder of the raw, interim, and processed data.
DATA_DIR = Path("../data")

# Memory limit of the engine.
MEMORY_LIMIT = "2GB"

# Threads of the engine.
THREADS = 4

# Maximum share of bad rows, and of duplicate rows, in a file that can be trusted.
MAX_BAD_ROWS = 0.001

# Maximum share of malformed attempts, and of pattern rows without a transaction.
MAX_BAD_PATTERNS = 0.05

# Minimum share of the busiest day's transactions on a day of normal activity.
TAIL_VOLUME_SHARE = 0.01

# Number of test days at the end of normal activity, which the USD rates must not use.
TEST_DAY_COUNT = 2

# %% [markdown]
# The data contract states what a valid raw file looks like, based on the EDA:

# %%
raw_header = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)

column_names = [
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
]

currencies = (
    "Australian Dollar",
    "Bitcoin",
    "Brazil Real",
    "Canadian Dollar",
    "Euro",
    "Mexican Peso",
    "Ruble",
    "Rupee",
    "Saudi Riyal",
    "Shekel",
    "Swiss Franc",
    "UK Pound",
    "US Dollar",
    "Yen",
    "Yuan",
)

payment_formats = ("ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire")

# %% [markdown]
# ## 2. Error handling and logging
#
# Failures fall into two groups. Some mean that a whole input can't be trusted, such as a wrong
# file version, so the run stops with an error. Others affect only a few rows, which go to a
# _quarantine_ with their reason, as long as they stay within the tolerance.


# %%
class PipelineError(Exception):
    """Raised when an input can't be trusted, so the run stops."""


class ChecksumError(PipelineError):
    """Raised when a raw file isn't the expected version."""


class SchemaError(PipelineError):
    """Raised when a raw file doesn't have the expected columns."""


class DataQualityError(PipelineError):
    """Raised when too many rows break the rules, or a required value is missing."""


class ReconciliationError(PipelineError):
    """Raised when the outputs don't agree with the inputs."""


# %% [markdown]
# Log messages go to the notebook:

# %%
LOG_FORMAT = "{time:HH:mm:ss} | {level: <7} | {message}"


def set_log_level(level: str) -> None:
    logger.remove()
    logger.add(sys.stdout, format=LOG_FORMAT, level=level)


set_log_level("INFO")


# %% [markdown]
# Each run also writes them to a file of its variant, which holds the latest run:


# %%
@contextmanager
def log_to(path: Path) -> Iterator[None]:
    sink = logger.add(path, format=LOG_FORMAT, mode="w")
    try:
        yield
    finally:
        logger.remove(sink)


# %% [markdown]
# All tolerances are checked the same way. The share of bad items is logged, and a share above the
# tolerance stops the run, because the input itself is then suspect:


# %%
def check_tolerance(bad: int, total: int, limit: float, problem: str) -> None:
    share = bad / total
    logger.info(f"{bad:,} of {total:,} {problem} ({share:.3%})")
    if share > limit:
        raise DataQualityError(f"{share:.1%} of the {problem}")


# %% [markdown]
# Every stage logs its outcome and records its duration and memory, which a background thread
# samples every 50 ms while the stage runs:


# %%
@contextmanager
def stage(name: str, stats: dict) -> Iterator[None]:
    process = psutil.Process()
    start_bytes = process.memory_info().rss
    peak = start_bytes
    finished = threading.Event()

    def sample_memory() -> None:
        nonlocal peak
        while not finished.wait(0.05):
            peak = max(peak, process.memory_info().rss)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    start = time.perf_counter()
    logger.info(f"{name}: started")

    try:
        yield
    except Exception as error:
        error_name = type(error).__name__
        logger.error(f"{name}: stopped by {error_name}: {error}")
        raise
    finally:
        finished.set()
        sampler.join()
        seconds = time.perf_counter() - start
        stats[name] = {"seconds": seconds, "start_bytes": start_bytes, "peak_bytes": peak}

    logger.info(f"{name}: finished in {seconds:.1f} s")


# %% [markdown]
# ## 3. Runs and tables
#
# Every stage is a function that takes the _run_ and returns what it found. The run reads its raw
# files from a _source_, which fetches a file by name and knows the checksum that each file must
# have:


# %%
@dataclass
class Source:
    fetch: Callable[[str], Path]
    checksums: dict[str, str]


# %% [markdown]
# The run builds its output in a staging folder, through one connection to the engine. What the
# stages find goes into the _manifest_, which is published with the output:


# %%
@dataclass
class Run:
    variant: str
    source: Source
    folder: Path
    con: duckdb.DuckDBPyConnection
    manifest: dict


# %% [markdown]
# The output has two layers. The _interim_ layer keeps every valid row as it came, and the
# _processed_ layer holds what the models read. A connection has the limits, no progress bar, and
# a schema for each layer:


# %%
def connect(**config: str) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(config={"memory_limit": MEMORY_LIMIT, "threads": THREADS, **config})
    con.execute("SET enable_progress_bar = false")
    con.execute("CREATE SCHEMA interim")
    con.execute("CREATE SCHEMA processed")
    return con


# %% [markdown]
# A table is a Parquet file, or a folder with one subfolder of Parquet files per day. The engine
# opens each table in the schema of its layer, so the queries name tables, such as
# `interim.transactions`, instead of files. A table split by day stays on disk as a view, while
# the other tables are small, so they are loaded into memory:


# %%
def open_table(con: duckdb.DuckDBPyConnection, table: str, path: Path) -> None:
    if path.is_dir():
        files = f"read_parquet('{path}/day=*/*.parquet', hive_partitioning = true)"
        con.execute(f"CREATE OR REPLACE VIEW {table} AS FROM {files}")
    else:
        con.execute(f"CREATE OR REPLACE TABLE {table} AS FROM '{path}'")


# %% [markdown]
# Most tables come from a single query, which a stage saves to the staging folder and opens:


# %%
def save(run: Run, table: str, query: str) -> None:
    layer, name = table.split(".")
    path = run.folder / layer / f"{name}.parquet"
    run.con.execute(f"COPY ({query}) TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
    open_table(run.con, table, path)


# %% [markdown]
# The engine keeps a result open until it has been read to the end, so queries that return one row
# are read whole:


# %%
def first_row(con: duckdb.DuckDBPyConnection, query: str) -> tuple:
    return con.execute(query).fetchall()[0]


# %% [markdown]
# Tables split by day are processed one day at a time, which needs the list of their days:


# %%
def days_of(con: duckdb.DuckDBPyConnection, table: str) -> list[date]:
    days = con.execute(f"SELECT DISTINCT day FROM {table} ORDER BY day").fetchall()
    return [day for (day,) in days]


# %% [markdown]
# A small helper deletes an output, whether it is a file or a folder:


# %%
def remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


# %% [markdown]
# ## 4. Acquisition
#
# Each file is downloaded from version 8 of the Kaggle dataset through `kagglehub`, which caches
# it in `data/raw`:

# %%
os.environ.setdefault("KAGGLEHUB_CACHE", str((DATA_DIR / "raw/kagglehub").resolve()))
import kagglehub

dataset = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/versions/8"


def download(name: str) -> Path:
    return Path(kagglehub.dataset_download(dataset, path=name))


# %% [markdown]
# Network errors are usually temporary, so a failed download is tried again after 2 and then 4
# seconds:


# %%
def fetch_with_retries(fetch: Callable[[str], Path], name: str) -> Path:
    for attempt in range(1, 4):
        try:
            return fetch(name)
        except OSError as error:
            if attempt == 3:
                raise

            logger.warning(f"Download attempt {attempt} of 3 failed: {error}")
            time.sleep(2**attempt)


# %% [markdown]
# Checksums pin the version of each file. Together with the download, they make Kaggle the source
# of the real runs:

# %%
expected_checksums = {
    "HI-Small_Trans.csv": "b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040",
    "HI-Small_Patterns.txt": "2c546b5ce6009e73851f0139af053cf845f08bf92f3bc82fe1eb937dec2ef39b",
    "HI-Medium_Trans.csv": "3126afb8155e7c8815d62bc5370549a7b5ae6bf7dfe872b3cd7813e66a3d7ff5",
    "HI-Medium_Patterns.txt": "d612cd7ed6f7761c0e36f3b788dfbae68aa0842c77145b192c777c22daba5c9f",
    "HI-Large_Trans.csv": "d13635e297c64673826217631fb88d635c4f506052e1bde833895eda2a65c3f2",
    "HI-Large_Patterns.txt": "bcf815a1931cfdcefd5d6d9feaa8f95dbc33cfd6ef8cd52d9a41e8d994c22820",
}

kaggle = Source(download, expected_checksums)


# %% [markdown]
# The same pass that computes a checksum also counts the lines, independently of the engine that
# parses them later, so that any lines the engine loses can be detected. A last line without a
# line break still counts:


# %%
def inspect_file(path: Path) -> dict:
    digest = hashlib.sha256()
    lines = 0
    last_byte = b"\n"
    with open(path, "rb") as f:
        while chunk := f.read(2**20):
            digest.update(chunk)
            lines += chunk.count(b"\n")
            last_byte = chunk[-1:]

    if last_byte != b"\n":
        lines += 1

    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "lines": lines,
        "sha256": digest.hexdigest(),
    }


# %% [markdown]
# Acquisition fetches both files of a variant and stops if either isn't the expected version:


# %%
def acquire(run: Run) -> dict:
    inputs = {}
    names = {"transactions": f"{run.variant}_Trans.csv", "patterns": f"{run.variant}_Patterns.txt"}

    for kind, name in names.items():
        inputs[kind] = inspect_file(fetch_with_retries(run.source.fetch, name))
        if inputs[kind]["sha256"] != run.source.checksums[name]:
            raise ChecksumError(f"{name} is not the version this pipeline was written for")

        megabytes = inputs[kind]["bytes"] / 1e6
        logger.info(f"{name}: {megabytes:,.1f} MB, checksum verified")

    return {"inputs": inputs}


# %% [markdown]
# ### 4.1. Sample input
#
# The transactions are a CSV file with a repeated `Account` header and bank IDs with leading zeros:

# %%
with open(download("HI-Small_Trans.csv")) as f:
    for _ in range(4):
        print(f.readline(), end="")

# %% [markdown]
# The patterns are semi-structured, with each laundering attempt as a block of transaction rows:

# %%
patterns_text = download("HI-Small_Patterns.txt").read_text()
first_attempt = patterns_text.split("\n\n")[0].splitlines()

shown = first_attempt[:3] + ["...", first_attempt[-1]]
print("\n".join(shown))


# %% [markdown]
# ## 5. Validation
#
# A file with different columns can't be interpreted at all, so its header must match exactly:


# %%
def check_file(source: dict) -> None:
    with open(source["path"]) as f:
        header = f.readline().rstrip("\n")

    if header != raw_header:
        raise SchemaError(f"Unexpected header: {header!r}")
    if source["lines"] < 2:
        raise DataQualityError("The file has no rows")


# %% [markdown]
# Every field is read as text first, so that no value can fail the scan. Lines with the wrong
# number of fields go to DuckDB's reject store. Quoting is off, since the files have no quotes.
# With quoting on, a stray `"` makes the parser read the following lines as one field, up to the
# next quote: the run fails, or those rows vanish and only the line count reveals it.

# %%
text_columns = dict.fromkeys(column_names, "VARCHAR")


def read_text_csv(path: str, store_rejects: bool = False) -> str:
    return f"""
        read_csv(
            '{path}', header = true, columns = {text_columns}, auto_detect = false,
            delim = ',', quote = '', escape = '', store_rejects = {store_rejects}
        )
    """


# %% [markdown]
# The fields are then cast explicitly. The pattern rows go through the same casts later, so that
# equal values compare as equal:

# %%
parsed_columns = """
    try_strptime(timestamp, '%Y/%m/%d %H:%M') AS parsed_timestamp,
    try_cast(amount_paid AS DOUBLE) AS parsed_paid,
    try_cast(amount_received AS DOUBLE) AS parsed_received
"""

typed_columns = """
    parsed_timestamp AS timestamp,
    from_bank, from_account, to_bank, to_account,
    parsed_received AS amount_received, receiving_currency,
    parsed_paid AS amount_paid, payment_currency,
    payment_format,
    is_laundering = '1' AS is_laundering
"""

# %% [markdown]
# The rules below state what a valid row looks like. HI-Small breaks none of them, but the checks
# still run on every row, which makes it safe to accept other files:

# %%
row_rules = {
    "invalid timestamp": "parsed_timestamp IS NOT NULL",
    "invalid bank": "regexp_full_match(from_bank, '[0-9]+') AND regexp_full_match(to_bank, '[0-9]+')",
    "invalid account": "regexp_full_match(from_account, '[0-9A-F]+') AND regexp_full_match(to_account, '[0-9A-F]+')",
    "invalid amount": (
        "isfinite(parsed_paid) AND parsed_paid > 0 AND isfinite(parsed_received) AND parsed_received > 0"
    ),
    "unknown currency": f"payment_currency IN {currencies} AND receiving_currency IN {currencies}",
    "unknown payment format": f"payment_format IN {payment_formats}",
    "invalid label": "is_laundering IN ('0', '1')",
    "inconsistent amounts": "payment_currency != receiving_currency OR parsed_paid = parsed_received",
}

# %% [markdown]
# Each row gets the name of the first rule it breaks as its reason, or no reason if it breaks
# none:

# %%
cases = [f"WHEN NOT coalesce({rule}, false) THEN '{name}'" for name, rule in row_rules.items()]
reason_case = "CASE " + " ".join(cases) + " END"


# %% [markdown]
# A single pass over the file writes the valid rows into one folder per day and the rest into a
# folder of their own. It also numbers the rows in file order: the raw data has no transaction ID,
# and later stages need one to link pattern rows and to keep a stable order within each minute.
# Because the pass writes both kinds of rows, the valid rows keep the `reject_reason` and
# `raw_line` columns, which stay empty for them:


# %%
def write_checked_rows(run: Run, path: str) -> None:
    rows = read_text_csv(path, store_rejects=True)
    raw_fields = ", ".join(f"coalesce({name}, '')" for name in column_names)
    folder = run.folder / "interim/transactions"

    run.con.execute(f"""
        COPY (
            WITH
                scanned AS (SELECT row_number() OVER () AS transaction_id, * FROM {rows}),
                parsed AS (SELECT *, {parsed_columns} FROM scanned),
                checked AS (SELECT *, {reason_case} AS reject_reason FROM parsed)
            SELECT
                transaction_id,
                {typed_columns},
                reject_reason,
                CASE
                    WHEN reject_reason IS NOT NULL THEN concat_ws(',', {raw_fields})
                END AS raw_line,
                CASE
                    WHEN reject_reason IS NULL THEN strftime(parsed_timestamp, '%Y-%m-%d')
                    ELSE 'rejected'
                END AS day
            FROM checked
        ) TO '{folder}' (FORMAT parquet, PARTITION_BY (day), COMPRESSION zstd)
    """)


# %% [markdown]
# The quarantine of the transactions, `bad_rows`, brings together the rows that break a rule and
# the lines in the reject store. A line can have more than one error there, so the quarantine
# keeps one row for each line. The folder of rejected rows is then deleted, and the valid rows
# open as `interim.transactions`:


# %%
def write_bad_rows(run: Run) -> None:
    folder = run.folder / "interim/transactions"
    rule_breaks = f"""
        SELECT reject_reason AS reason, raw_line
        FROM read_parquet('{folder}/day=*/*.parquet')
        WHERE reject_reason IS NOT NULL
    """
    malformed_lines = """
        SELECT DISTINCT ON (line)
            'malformed line: ' || lower(error_type) AS reason, csv_line AS raw_line
        FROM reject_errors
        ORDER BY line
    """

    save(run, "interim.bad_rows", f"{rule_breaks} UNION ALL ({malformed_lines})")
    remove(folder / "day=rejected")
    open_table(run.con, "interim.transactions", folder)


# %% [markdown]
# The quarantined rows are logged by reason:


# %%
def count_bad_rows(con: duckdb.DuckDBPyConnection) -> int:
    reasons = con.execute("""
        SELECT reason, count(*) AS n_rows FROM interim.bad_rows
        GROUP BY reason ORDER BY n_rows DESC
    """).fetchall()

    for reason, n_rows in reasons:
        logger.warning(f"Quarantined rows ({reason}): {n_rows:,}")

    return sum(n_rows for _, n_rows in reasons)


# %% [markdown]
# Line counts can't show a file that was delivered twice. The EDA keeps the few exact duplicates
# as plausible repeats within a minute, so a small number is acceptable, but a large number stops
# the run. Duplicates fall on the same day, so the count goes one day at a time, which keeps it
# cheap:


# %%
def count_duplicates(con: duckdb.DuckDBPyConnection) -> int:
    keys = ", ".join(column_names)
    duplicates = 0
    for day in days_of(con, "interim.transactions"):
        copies = f"""
            SELECT count(*) AS copies FROM interim.transactions
            WHERE day = DATE '{day}' GROUP BY {keys}
        """
        (extra,) = first_row(con, f"SELECT coalesce(sum(copies - 1), 0) FROM ({copies})")
        duplicates += extra

    return duplicates


# %% [markdown]
# Validation puts these steps together. Too many bad rows, or too many duplicates, stop the run:


# %%
def validate(run: Run) -> dict:
    source = run.manifest["inputs"]["transactions"]
    check_file(source)
    write_checked_rows(run, source["path"])
    write_bad_rows(run)

    file_rows = source["lines"] - 1
    rejected = count_bad_rows(run.con)
    check_tolerance(rejected, file_rows, MAX_BAD_ROWS, "rows are invalid")

    duplicates = count_duplicates(run.con)
    check_tolerance(duplicates, file_rows, MAX_BAD_ROWS, "rows are exact duplicates")
    return {"duplicates": duplicates}


# %% [markdown]
# ## 6. Patterns
#
# The parser comes from the EDA, with one change: a malformed attempt goes to the quarantine
# instead of stopping the run. Typologies only explain the models' errors later, and they don't
# affect the labels. Each attempt begins and ends with a line that names its typology:

# %%
begin_line = re.compile(r"BEGIN LAUNDERING ATTEMPT - (?P<typology>[A-Z-]+)(:\s*(?P<detail>.*))?")
end_line = re.compile(r"END LAUNDERING ATTEMPT - (?P<typology>[A-Z-]+)")


# %% [markdown]
# A block splits into its typology, the typology's detail, and its transaction rows:


# %%
def split_attempt(block: str) -> tuple[str, str, list[list[str]]]:
    first, *rows, last = block.splitlines()

    begin = begin_line.fullmatch(first)
    if begin is None:
        raise ValueError(f"no BEGIN line: {first!r}")

    end = end_line.fullmatch(last)
    if end is None or end["typology"] != begin["typology"]:
        raise ValueError(f"no matching END line: {last!r}")

    fields = [row.split(",") for row in rows]
    if any(len(row) != len(column_names) for row in fields):
        raise ValueError("a row with the wrong number of fields")

    detail = begin["detail"] or ""
    return begin["typology"], detail, fields


# %% [markdown]
# The parser returns the attempts, their rows, and the malformed attempts. Too many malformed
# attempts stop the run:


# %%
def parse_patterns(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    attempts = []
    rows = []
    malformed = []

    blocks = path.read_text().strip().split("\n\n")
    for attempt_id, block in enumerate(blocks, start=1):
        try:
            typology, detail, fields = split_attempt(block)
        except ValueError as error:
            logger.warning(f"Quarantined attempt {attempt_id}: {error}")
            malformed.append((f"malformed attempt: {error}", block))
            continue

        attempts.append((attempt_id, typology, detail))
        rows += [(attempt_id, *row) for row in fields]

    check_tolerance(len(malformed), len(blocks), MAX_BAD_PATTERNS, "attempts are malformed")

    attempts = pd.DataFrame(attempts, columns=["attempt_id", "typology", "typology_detail"])
    rows = pd.DataFrame(rows, columns=["attempt_id", *column_names])
    malformed = pd.DataFrame(malformed, columns=["reason", "raw_line"], dtype=str)
    return attempts, rows, malformed


# %% [markdown]
# Pattern rows carry no transaction ID, so they are linked to the laundering transactions on all
# columns, after the same casts. Duplicate rows are numbered on both sides and paired one to one.
# A pattern row without a transaction keeps an empty ID:


# %%
def link_rows(con: duckdb.DuckDBPyConnection) -> None:
    keys = ", ".join(column_names)
    con.execute(f"""
        CREATE TEMP TABLE linked_rows AS
        WITH
            typed_rows AS (
                SELECT attempt_id, concat_ws(',', {keys}) AS raw_line, {typed_columns}
                FROM (SELECT *, {parsed_columns} FROM parsed_rows)
            ),
            numbered_rows AS (
                SELECT *, row_number() OVER (PARTITION BY {keys} ORDER BY attempt_id) AS twin
                FROM typed_rows
            ),
            numbered_transactions AS (
                SELECT
                    transaction_id, {keys},
                    row_number() OVER (PARTITION BY {keys} ORDER BY transaction_id) AS twin
                FROM interim.transactions
                WHERE is_laundering
            )
        SELECT r.attempt_id, r.raw_line, r.timestamp, t.transaction_id
        FROM numbered_rows AS r
        LEFT JOIN numbered_transactions AS t USING ({keys}, twin)
    """)


# %% [markdown]
# The linked rows give three tables: the attempt of each linked transaction, a summary of each
# attempt, and the quarantine of malformed attempts and pattern rows without a transaction:

# %%
pattern_tables = {
    "interim.links": """
        SELECT l.transaction_id, l.attempt_id, a.typology
        FROM linked_rows AS l JOIN parsed_attempts AS a USING (attempt_id)
        WHERE l.transaction_id IS NOT NULL
        ORDER BY l.transaction_id
    """,
    "interim.attempts": """
        SELECT
            a.attempt_id, a.typology, a.typology_detail,
            count(l.transaction_id) AS transactions,
            min(l.timestamp) AS start,
            max(l.timestamp) AS "end"
        FROM parsed_attempts AS a LEFT JOIN linked_rows AS l USING (attempt_id)
        GROUP BY ALL
        ORDER BY a.attempt_id
    """,
    "interim.bad_patterns": """
        SELECT reason, raw_line FROM malformed_attempts
        UNION ALL
        SELECT 'no matching transaction', raw_line FROM linked_rows WHERE transaction_id IS NULL
    """,
}


# %% [markdown]
# The stage hands the parser's tables to the engine, links the rows, and saves the three tables.
# Too many pattern rows without a transaction stop the run:


# %%
def link_patterns(run: Run) -> dict:
    path = Path(run.manifest["inputs"]["patterns"]["path"])
    attempts, rows, malformed = parse_patterns(path)
    run.con.register("parsed_attempts", attempts)
    run.con.register("parsed_rows", rows)
    run.con.register("malformed_attempts", malformed)

    link_rows(run.con)
    for table, query in pattern_tables.items():
        save(run, table, query)

    query = "SELECT count(transaction_id), count(*) FROM linked_rows"
    linked, total = first_row(run.con, query)
    unmatched = total - linked
    if unmatched > 0:
        logger.warning(f"Quarantined {unmatched:,} pattern rows without a transaction")

    check_tolerance(unmatched, total, MAX_BAD_PATTERNS, "pattern rows have no transaction")
    return {"attempts": len(attempts), "bad_patterns": len(malformed) + unmatched}


# %% [markdown]
# ## 7. Transformation
#
# This stage applies the decisions of the value chain. Laundering schemes run on after normal
# activity stops, so the end of normal activity is found from the daily volumes. On HI-Small, this
# gives September 10, as the dataset's creator advises. The test days are the last two days of
# normal activity, September 9 and 10:


# %%
def find_periods(con: duckdb.DuckDBPyConnection) -> tuple[date, date]:
    daily = con.execute("""
        SELECT day, count(*) AS n_rows FROM interim.transactions
        GROUP BY day ORDER BY day
    """).df()

    days = pd.to_datetime(daily["day"]).dt.date
    normal_days = days[daily["n_rows"] >= TAIL_VOLUME_SHARE * daily["n_rows"].max()]
    last_normal_day = normal_days.iloc[-1]
    first_test_day = normal_days.iloc[-TEST_DAY_COUNT]

    logger.info(f"Normal activity ends on {last_normal_day}, test days start on {first_test_day}")
    return last_normal_day, first_test_day


# %% [markdown]
# The dataset has no exchange rates, but cross-currency transactions record both sides of an
# exchange. As in the value chain, each currency's rate is the median of its exchanges into USD
# before the test days. A currency without one would leave amounts unconverted, so this stops the
# run:


# %%
def write_usd_rates(run: Run, first_test_day: date) -> None:
    rates = f"""
        SELECT
            payment_currency AS currency,
            median(amount_received / amount_paid) AS usd_rate,
            count(*) AS exchanges
        FROM interim.transactions
        WHERE day < DATE '{first_test_day}'
            AND receiving_currency = 'US Dollar'
            AND payment_currency != 'US Dollar'
        GROUP BY currency
        UNION ALL SELECT 'US Dollar', 1.0, 0
        ORDER BY usd_rate DESC
    """
    save(run, "processed.usd_rates", rates)

    missing = run.con.execute("""
        SELECT DISTINCT payment_currency FROM interim.transactions
        WHERE payment_currency NOT IN (SELECT currency FROM processed.usd_rates)
    """).fetchall()
    if missing:
        without_rate = sorted(row[0] for row in missing)
        raise DataQualityError(f"No USD rate for {without_rate}")


# %% [markdown]
# Account IDs are unique only within a bank, so each (bank, account ID) pair gets a number. Each
# side of the transactions is deduplicated on its own first, because one aggregation over both
# sides of HI-Large doesn't fit in the memory limit:


# %%
def write_accounts(run: Run) -> None:
    accounts = """
        WITH
            senders AS (
                SELECT DISTINCT from_bank AS bank, from_account AS account
                FROM interim.transactions
            ),
            receivers AS (
                SELECT DISTINCT to_bank AS bank, to_account AS account
                FROM interim.transactions
            )
        SELECT
            (row_number() OVER (ORDER BY bank, account))::INTEGER AS account_id,
            bank, account
        FROM (FROM senders UNION FROM receivers)
    """
    save(run, "processed.accounts", accounts)


# %% [markdown]
# The rows are then transformed one day at a time, which bounds the memory by the size of the
# largest day. Each day is read straight from its folder, so that the engine knows its size when
# it plans the joins. Sorting by the row number within each minute gives the same order as the
# stable sort of the value chain:


# %%
def write_day(con: duckdb.DuckDBPyConnection, day_folder: Path, path: Path) -> None:
    con.execute(f"""
        COPY (
            SELECT
                t.transaction_id, t.timestamp,
                sender.account_id AS sender, receiver.account_id AS receiver,
                t.from_bank, t.to_bank,
                t.amount_paid, t.payment_currency,
                t.amount_paid * rate.usd_rate AS amount_in_usd,
                t.amount_received, t.receiving_currency,
                t.payment_format, t.is_laundering,
                link.attempt_id, link.typology
            FROM read_parquet('{day_folder}/*.parquet') AS t
            JOIN processed.accounts AS sender
                ON t.from_bank = sender.bank AND t.from_account = sender.account
            JOIN processed.accounts AS receiver
                ON t.to_bank = receiver.bank AND t.to_account = receiver.account
            JOIN processed.usd_rates AS rate ON t.payment_currency = rate.currency
            LEFT JOIN interim.links AS link USING (transaction_id)
            ORDER BY t.timestamp, t.transaction_id
        ) TO '{path}' (FORMAT parquet, COMPRESSION zstd)
    """)


# %% [markdown]
# Days after normal activity go to a separate `tail` table, so that no model can use them by
# accident, while the paper's split still can. The attempts are copied as they are, so that the
# processed layer holds everything the models read:


# %%
def transform(run: Run) -> dict:
    last_normal_day, first_test_day = find_periods(run.con)
    write_usd_rates(run, first_test_day)
    write_accounts(run)
    save(run, "processed.attempts", "FROM interim.attempts")

    rows = run.folder / "interim/transactions"
    for day in days_of(run.con, "interim.transactions"):
        table = "transactions" if day <= last_normal_day else "tail"
        folder = run.folder / "processed" / table / f"day={day}"
        folder.mkdir(parents=True)
        write_day(run.con, rows / f"day={day}", folder / "part-0.parquet")

    for table in ["transactions", "tail"]:
        open_table(run.con, f"processed.{table}", run.folder / "processed" / table)

    return {"last_normal_day": str(last_normal_day), "first_test_day": str(first_test_day)}


# %% [markdown]
# ## 8. Publication
#
# Before publication, the outputs must agree with the inputs. The checks follow every row from the
# raw file to the final tables, so they count each kind of row. The `published` rows are those of
# normal activity and the tail together:

# %%
row_counts = {
    "accepted": "SELECT count(*) FROM interim.transactions",
    "rejected": "SELECT count(*) FROM interim.bad_rows",
    "published": "SELECT count(*) FROM published",
    "tail": "SELECT count(*) FROM processed.tail",
    "laundering": "SELECT count(*) FILTER (is_laundering) FROM interim.transactions",
    "published_laundering": "SELECT count(*) FILTER (is_laundering) FROM published",
    "tail_laundering": "SELECT count(*) FILTER (is_laundering) FROM processed.tail",
    "linked": "SELECT count(*) FROM interim.links",
    "typed": "SELECT count(attempt_id) FROM published",
    "missing_usd": "SELECT count(*) FILTER (amount_in_usd IS NULL) FROM published",
}

# %% [markdown]
# One check compares an order-independent hash of every column the two layers share, before and
# after the transformation:

# %%
row_hash = """
    bit_xor(hash(
        transaction_id, timestamp, from_bank, to_bank, amount_paid, payment_currency,
        amount_received, receiving_currency, payment_format, is_laundering
    ))
"""

row_hashes = {
    "accepted": f"SELECT {row_hash} FROM interim.transactions",
    "published": f"SELECT {row_hash} FROM published",
}


# %% [markdown]
# Each of these queries returns a single value:


# %%
def evaluate(con: duckdb.DuckDBPyConnection, queries: dict[str, str]) -> dict:
    return {name: first_row(con, query)[0] for name, query in queries.items()}


# %% [markdown]
# The checks then compare the values that must agree:


# %%
def reconcile(run: Run) -> dict:
    published = "FROM processed.transactions UNION ALL FROM processed.tail"
    run.con.execute(f"CREATE TEMP VIEW published AS {published}")

    rows = {"file": run.manifest["inputs"]["transactions"]["lines"] - 1}
    rows |= evaluate(run.con, row_counts)
    hashes = evaluate(run.con, row_hashes)

    checks = {
        "every line is accepted or rejected": (rows["accepted"] + rows["rejected"], rows["file"]),
        "every accepted row is published": (rows["published"], rows["accepted"]),
        "every laundering label is preserved": (rows["published_laundering"], rows["laundering"]),
        "row contents are unchanged": (hashes["published"], hashes["accepted"]),
        "every pattern link reaches a row": (rows["typed"], rows["linked"]),
        "every amount has a USD value": (rows["missing_usd"], 0),
    }

    failed = {name: pair for name, pair in checks.items() if pair[0] != pair[1]}
    if failed:
        raise ReconciliationError(f"Seen and expected values differ: {failed}")

    logger.info(f"All {len(checks)} reconciliation checks passed")
    return {"rows": rows}


# %% [markdown]
# Publishing swaps the finished folders into place. The manifest travels inside the processed
# folder. That folder moves last, and the old manifest is deleted first, so a manifest means that
# the dataset is complete:


# %%
def publish(manifest: dict, staging: Path, interim: Path, processed: Path) -> None:
    (staging / "processed/manifest.json").write_text(json.dumps(manifest, indent=2))
    (processed / "manifest.json").unlink(missing_ok=True)

    for built, target in [(staging / "interim", interim), (staging / "processed", processed)]:
        remove(target)
        built.rename(target)

    remove(staging)


# %% [markdown]
# ## 9. Running the pipeline
#
# The pipeline is its five stages, in order:

# %%
pipeline = {
    "Acquisition": acquire,
    "Validation": validate,
    "Patterns": link_patterns,
    "Transformation": transform,
    "Publication": reconcile,
}


# %% [markdown]
# A run builds a new version from the raw files in a staging folder. It runs the stages one after
# another and adds what each one finds to the manifest, together with the measurements of every
# stage. Only a run that passes every check replaces the published version:


# %%
def run_pipeline(variant: str, source: Source = kaggle, data_dir: Path = DATA_DIR) -> dict:
    slug = variant.lower()
    staging = data_dir / "interim" / f".staging-{slug}"
    remove(staging)
    (staging / "interim").mkdir(parents=True)
    (staging / "processed").mkdir()
    (data_dir / "processed").mkdir(exist_ok=True)

    manifest = {"variant": variant, "memory_limit": MEMORY_LIMIT, "threads": THREADS}
    stats: dict[str, dict] = {}

    with log_to(data_dir / "processed" / f"{slug}.log"):
        with connect(temp_directory=str(staging / "spill")) as con:
            run = Run(variant, source, staging, con, manifest)
            for name, step in pipeline.items():
                with stage(name, stats):
                    manifest |= step(run)

        finished_at = datetime.now(UTC).isoformat(timespec="seconds")
        manifest |= {"stages": stats, "finished_at": finished_at}
        publish(manifest, staging, data_dir / "interim" / slug, data_dir / "processed" / slug)

        published, tail = manifest["rows"]["published"], manifest["rows"]["tail"]
        logger.success(f"{variant} published: {published:,} rows, {tail:,} of them in the tail")

    return manifest


# %% [markdown]
# We run it on HI-Small first:

# %%
manifest = run_pipeline("HI-Small")

# %% [markdown]
# ## 10. Sample output
#
# The pipeline leaves the two layers next to the raw files:
#
# ```txt
# data
# ├── interim/hi-small
# │   ├── transactions          <- All valid rows, with types, by day.
# │   ├── bad_rows.parquet      <- Quarantined lines of the transactions file.
# │   ├── links.parquet         <- The attempt of each typed laundering transaction.
# │   ├── attempts.parquet      <- One row per laundering attempt.
# │   └── bad_patterns.parquet  <- Quarantined attempts and pattern rows.
# └── processed/hi-small
#     ├── transactions          <- Normal activity, by day: sorted, in USD, with typologies.
#     ├── tail                  <- The same columns, for the days after normal activity.
#     ├── accounts.parquet      <- The number of each (bank, account ID) pair.
#     ├── attempts.parquet      <- One row per laundering attempt.
#     ├── usd_rates.parquet     <- The USD rate of each currency.
#     └── manifest.json         <- Inputs, row counts, and measurements of the run.
# ```
#
# Any connection can open a published dataset with the same views, one for each table:


# %%
def open_dataset(con: duckdb.DuckDBPyConnection, variant: str) -> dict[str, Path]:
    tables = {}
    for layer in ["interim", "processed"]:
        for path in sorted((DATA_DIR / layer / variant.lower()).iterdir()):
            if path.suffix != ".json":
                table = f"{layer}.{path.stem}"
                open_table(con, table, path)
                tables[table] = path

    return tables


# %%
con = connect()
hi_small = open_dataset(con, "HI-Small")


# %% [markdown]
# The tables have the following rows and sizes:


# %%
def size_gb(path: Path) -> float:
    files = path.rglob("*.parquet") if path.is_dir() else [path]
    return sum(file.stat().st_size for file in files) / 1e9


# %%
tables = {}
for table, path in hi_small.items():
    (n_rows,) = first_row(con, f"SELECT count(*) FROM {table}")
    tables[table] = {"rows": n_rows, "MB": 1000 * size_gb(path)}

pd.DataFrame.from_dict(tables, orient="index").round(1)

# %% [markdown]
# The manifest of the run records, among other things, where every row went:

# %%
summary_keys = ["rows", "last_normal_day", "first_test_day"]
run_summary = {key: manifest[key] for key in summary_keys}
print(json.dumps(run_summary, indent=2))

# %% [markdown]
# Any Parquet reader can read a table and filter it by day without touching the files of other
# days. These are three typed laundering transactions of the first test day:

# %%
test_day = pd.read_parquet(
    hi_small["processed.transactions"],
    filters=[("day", "==", "2022-09-09")],
    dtype_backend="numpy_nullable",
)

test_day[test_day["typology"].notna()].head(3).T

# %% [markdown]
# The new columns, compared with the raw file:
#
# | Column           | Meaning                                                         |
# | ---------------- | --------------------------------------------------------------- |
# | `transaction_id` | The row's position among the well-formed lines of the raw file |
# | `sender`         | The sending account's number in `accounts.parquet`              |
# | `receiver`       | The receiving account's number in `accounts.parquet`            |
# | `amount_in_usd`  | `amount_paid` at the rate in `usd_rates.parquet`                |
# | `attempt_id`     | The row's laundering attempt, if it is typed                    |
# | `typology`       | The attempt's typology, if the row is typed                     |
# | `day`            | The partition, from the folder name                             |
#
# `transaction_id`, `attempt_id`, and `typology` are never model features: the raw file lists
# laundering early within each minute, and only laundering rows have an attempt. We measure where
# each row sits within its minute, from 0 for the first row to 1 for the last:

# %%
position = """
    SELECT
        is_laundering,
        (row_number() OVER (PARTITION BY timestamp ORDER BY transaction_id) - 1)
            / greatest(count(*) OVER (PARTITION BY timestamp) - 1, 1) AS position
    FROM processed.transactions
"""

con.execute(f"""
    SELECT is_laundering, avg(position) AS position_in_minute
    FROM ({position}) GROUP BY 1 ORDER BY 1
""").df()

# %% [markdown]
# On average, laundering sits about a quarter of the way into its minute. The small lookup tables
# are published next to the transactions:

# %%
con.execute("FROM processed.usd_rates").df().round(5)

# %%
con.execute("FROM processed.attempts LIMIT 3").df()

# %%
con.execute("FROM processed.accounts LIMIT 3").df()

# %% [markdown]
# ## 11. Acceptance tests
#
# The reconciliation only shows that the pipeline agrees with itself. To test the output against
# something independent, we first compare it with the numbers of the EDA:

# %%
rows = manifest["rows"]
attempts = con.execute("FROM processed.attempts").df()
accounts = con.execute("FROM processed.accounts").df()

eda_numbers = {
    "Transactions in the file": (rows["file"], 5_078_345),
    "Laundering transactions": (rows["laundering"], 5_177),
    "Exact duplicates, kept": (manifest["duplicates"], 9),
    "Transactions after day 10": (rows["tail"], 1_108),
    "Laundering after day 10": (rows["tail_laundering"], 655),
    "Laundering attempts": (len(attempts), 370),
    "Typed laundering transactions": (rows["typed"], 3_209),
    "Accounts, all 18 days": (len(accounts), 515_088),
}

comparison = pd.DataFrame.from_dict(eda_numbers, orient="index", columns=["pipeline", "eda"])
assert comparison["pipeline"].equals(comparison["eda"])
comparison

# %% [markdown]
# The attempts of each typology also match:

# %%
typology_attempts = {
    "CYCLE": 54,
    "GATHER-SCATTER": 51,
    "BIPARTITE": 49,
    "FAN-OUT": 48,
    "SCATTER-GATHER": 44,
    "STACK": 43,
    "RANDOM": 41,
    "FAN-IN": 40,
}

assert attempts["typology"].value_counts().to_dict() == typology_attempts

# %% [markdown]
# Next, we recompute the cleaning and the USD amounts from the raw file in pandas, as the value
# chain did, and compare them with the output row by row. The raw file is loaded as in the EDA:

# %%
dtypes = {
    "from_bank": str,
    "from_account": str,
    "to_bank": str,
    "to_account": str,
    "receiving_currency": "category",
    "payment_currency": "category",
    "payment_format": "category",
    "is_laundering": bool,
}


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        header=0,
        names=column_names,
        dtype=dtypes,
        parse_dates=["timestamp"],
        date_format="%Y/%m/%d %H:%M",
    )


# %% [markdown]
# Its rows are numbered like the pipeline's, and the cleaning keeps days 1-10, sorted by time:

# %%
raw = load_raw(download("HI-Small_Trans.csv"))
raw["transaction_id"] = raw.index + 1

clean = raw[raw["timestamp"].dt.day <= 10].sort_values("timestamp", kind="stable")
clean = clean.reset_index(drop=True)

# %% [markdown]
# The USD rates come from the exchanges before the test days:

# %%
before_test = clean["timestamp"].dt.day < 9
paid_currency = clean["payment_currency"].astype(str)
received_currency = clean["receiving_currency"].astype(str)
into_usd = before_test & (received_currency == "US Dollar") & (paid_currency != "US Dollar")
quotes = clean["amount_received"] / clean["amount_paid"]

usd_rates = quotes[into_usd].groupby(paid_currency[into_usd]).median()
usd_rates["US Dollar"] = 1.0

# %% [markdown]
# Every shared column, every USD amount, and every account must match:

# %%
published = pd.read_parquet(hi_small["processed.transactions"])

for column in published.columns.intersection(clean.columns):
    assert (published[column].to_numpy() == clean[column].to_numpy()).all(), column

expected_usd = clean["amount_paid"] * paid_currency.map(usd_rates)
assert np.allclose(published["amount_in_usd"], expected_usd)

accounts_by_number = accounts.set_index("account_id")

for side, number in [("from", "sender"), ("to", "receiver")]:
    owners = accounts_by_number.loc[published[number]]
    assert (owners["bank"].to_numpy() == clean[f"{side}_bank"].to_numpy()).all()
    assert (owners["account"].to_numpy() == clean[f"{side}_account"].to_numpy()).all()

print(f"All {len(published):,} rows match")

# %% [markdown]
# Every row matches the in-memory cleaning and USD conversion of the value chain, so the models
# can read this output instead of the raw file. We close the connection and free the memory of the
# comparison before the measurements:

# %%
con.close()

del raw, clean, published, owners, expected_usd, test_day
del before_test, paid_currency, received_currency, into_usd, quotes
_ = gc.collect()

# %% [markdown]
# ## 12. Robustness
#
# The real files are clean, so none of the error paths have run so far. To test them, we inject
# faults into a small sample of HI-Small: its first 30 attempts, all its exchanges into USD
# (Bitcoin has very few), and every 50th transaction:


# %%
def write_sample(raw: Path) -> None:
    blocks = download("HI-Small_Patterns.txt").read_text().strip().split("\n\n")[:30]
    attempt_rows = {row for block in blocks for row in block.splitlines()[1:-1]}

    raw.mkdir(parents=True)
    with (
        open(download("HI-Small_Trans.csv")) as source,
        open(raw / "Sample_Trans.csv", "w") as f,
    ):
        f.write(source.readline())
        for number, line in enumerate(source):
            row = line.rstrip("\n")
            fields = row.split(",")
            is_exchange = fields[6] == "US Dollar" and fields[8] != "US Dollar"
            if number % 50 == 0 or is_exchange or row in attempt_rows:
                f.write(line)

    (raw / "Sample_Patterns.txt").write_text("\n\n".join(blocks) + "\n\n")


# %% [markdown]
# The source of a sample run reads the files from a local folder and expects the checksums that
# they have when the source is created:


# %%
def local_source(raw: Path) -> Source:
    checksums = {path.name: inspect_file(path)["sha256"] for path in raw.iterdir()}
    return Source(raw.joinpath, checksums)


# %% [markdown]
# We write the sample to a temporary data folder and publish it, showing only warnings and errors
# in the log from now on:

# %%
sample_folder = tempfile.TemporaryDirectory()
sample_dir = Path(sample_folder.name)
write_sample(sample_dir / "raw")

set_log_level("WARNING")
sample_manifest = run_pipeline("Sample", local_source(sample_dir / "raw"), sample_dir)


# %% [markdown]
# Each fault gets its own copy of the folder, with the published sample:


# %%
@contextmanager
def sandbox(sample: Path) -> Iterator[Path]:
    with tempfile.TemporaryDirectory() as folder:
        shutil.copytree(sample, folder, dirs_exist_ok=True)
        yield Path(folder)


# %% [markdown]
# A fault changes the raw files of its copy, or how they arrive, and returns the source that the
# run reads from. Most faults change one file:


# %%
def replace_first(path: Path, old: str, new: str) -> None:
    path.write_text(path.read_text().replace(old, new, 1))


def append(path: Path, text: str) -> None:
    with open(path, "a") as f:
        f.write(text)


# %% [markdown]
# Eight bad rows each break one rule, three have the wrong number of fields (two of them
# identical), and the last one holds a stray quote:

# %%
valid_row = "2022/09/05 10:00,010,8000EBD30,020,8000EBD31,100.00,US Dollar,100.00,US Dollar,ACH,0"

bad_rows = [
    valid_row.replace("2022/09/05 10:00", "05-09-2022"),
    valid_row.replace(",010,", ",bank-10,"),
    valid_row.replace("8000EBD30", ""),
    valid_row.replace("100.00,US Dollar,ACH", "-100.00,US Dollar,ACH"),
    valid_row.replace(",US Dollar,ACH", ",Doubloon,ACH"),
    valid_row.replace("ACH", "Barter"),
    valid_row.removesuffix("0") + "2",
    valid_row.replace("100.00,US Dollar,ACH", "250.00,US Dollar,ACH"),
    valid_row.replace(",US Dollar,ACH,0", ""),
    valid_row + ",extra",
    valid_row + ",extra",
    valid_row.replace("8000EBD30", '"8000EBD30'),
]


# %% [markdown]
# Two faults change how the files arrive. The first fails the download twice before it succeeds:


# %%
def network_errors(raw: Path) -> Source:
    errors = iter([ConnectionError("Connection reset"), TimeoutError("Timed out")])

    def flaky_fetch(name: str) -> Path:
        error = next(errors, None)
        if error:
            raise error
        return raw / name

    return Source(flaky_fetch, local_source(raw).checksums)


# %% [markdown]
# The second changes a file after its expected checksum is known:


# %%
def corrupted_download(raw: Path) -> Source:
    source = local_source(raw)
    replace_first(raw / "Sample_Trans.csv", "Euro", "Eurp")
    return source


# %% [markdown]
# The other faults are new inputs that the pipeline has to judge on their content:


# %%
def renamed_column(raw: Path) -> Source:
    replace_first(raw / "Sample_Trans.csv", "Amount Paid", "Paid")
    return local_source(raw)


def bad_rows_within_tolerance(raw: Path) -> Source:
    append(raw / "Sample_Trans.csv", "\n".join(bad_rows) + "\n")
    return local_source(raw)


def bad_rows_over_tolerance(raw: Path) -> Source:
    append(raw / "Sample_Trans.csv", f"{bad_rows[3]}\n" * 1000)
    return local_source(raw)


def rows_delivered_twice(raw: Path) -> Source:
    path = raw / "Sample_Trans.csv"
    first_rows = path.read_text().splitlines(keepends=True)[1:1001]
    append(path, "".join(first_rows))
    return local_source(raw)


def blank_line(raw: Path) -> Source:
    replace_first(raw / "Sample_Trans.csv", "\n", "\n\n")
    return local_source(raw)


def malformed_attempt(raw: Path) -> Source:
    replace_first(raw / "Sample_Patterns.txt", "END LAUNDERING", "END")
    return local_source(raw)


def currency_without_rate(raw: Path) -> Source:
    path = raw / "Sample_Trans.csv"
    lines = path.read_text().splitlines(keepends=True)
    kept = [line for line in lines if not ("Yuan" in line and "US Dollar" in line)]
    path.write_text("".join(kept))
    return local_source(raw)


# %% [markdown]
# Each fault is listed with its expected outcome, after a run without a fault for comparison. A
# blank line loses no data, because the engine skips it, but the independent line count includes
# it, so the run stops on the side of caution:

# %%
faults = {
    "No fault": (local_source, "Published"),
    "Temporary network errors": (network_errors, "Published"),
    "Corrupted download": (corrupted_download, "ChecksumError"),
    "Renamed column": (renamed_column, "SchemaError"),
    "Bad rows, within the tolerance": (bad_rows_within_tolerance, "Published"),
    "Bad rows, over the tolerance": (bad_rows_over_tolerance, "DataQualityError"),
    "Rows delivered twice": (rows_delivered_twice, "DataQualityError"),
    "Blank line (no data lost)": (blank_line, "ReconciliationError"),
    "Malformed attempt": (malformed_attempt, "Published"),
    "Currency without a USD rate": (currency_without_rate, "DataQualityError"),
}


# %% [markdown]
# A run reports how it ended:


# %%
def try_run(folder: Path, source: Source) -> dict:
    try:
        manifest = run_pipeline("Sample", source, folder)
    except (PipelineError, OSError) as error:
        return {"outcome": type(error).__name__}

    return {
        "outcome": "Published",
        "rows": manifest["rows"]["accepted"],
        "bad_rows": manifest["rows"]["rejected"],
        "bad_patterns": manifest["bad_patterns"],
    }


# %% [markdown]
# A failed run must also leave the published version in place. Every manifest records the
# measurements of its own run, so the published manifest shows which run the published version
# comes from:


# %%
def published_manifest(folder: Path) -> dict:
    return json.loads((folder / "processed/sample/manifest.json").read_text())


# %% [markdown]
# We run every fault:

# %%
results = {}
for name, (fault, expected) in faults.items():
    logger.warning(f"--- {name}")
    with sandbox(sample_dir) as folder:
        outcome = try_run(folder, fault(folder / "raw"))
        kept = published_manifest(folder) == sample_manifest

    results[name] = {"expected": expected, **outcome, "old_version_kept": kept}

# %%
results = pd.DataFrame.from_dict(results, orient="index")
assert (results["outcome"] == results["expected"]).all()
assert (results["old_version_kept"] == (results["outcome"] != "Published")).all()

results.drop(columns="expected").convert_dtypes()

# %% [markdown]
# Every fault ends as expected, and every failed run leaves the published version in place. The
# quarantine keeps the bad rows together with their reasons, so they can be reviewed and corrected
# at the source:

# %%
set_log_level("ERROR")

with sandbox(sample_dir) as folder:
    try_run(folder, bad_rows_within_tolerance(folder / "raw"))
    quarantine = pd.read_parquet(folder / "interim/sample/bad_rows.parquet")

set_log_level("INFO")
assert len(quarantine) == len(bad_rows)

with pd.option_context("display.max_colwidth", None):
    display(quarantine.sort_values("reason", ignore_index=True))

# %% [markdown]
# ## 13. Scaling
#
# The real question is whether the same code handles data that doesn't fit in memory. This is the
# machine:

# %%
machine_gb = psutil.virtual_memory().total / 1e9

print(f"System: {platform.platform()}")
print(f"Memory: {machine_gb:.1f} GB")
print(f"Logical processors: {psutil.cpu_count()}")
print(f"Threads for the engine: {THREADS}")
print(f"Memory limit for the engine: {MEMORY_LIMIT}")

# %% [markdown]
# The larger variants come from the same generator. On a first run, this downloads about 20 GB and
# takes a while. HI-Small is built again, so that all three runs start from the same state:

# %%
variants = ["HI-Small", "HI-Medium", "HI-Large"]

manifests = {variant: run_pipeline(variant) for variant in variants}


# %% [markdown]
# Each run is summarized by the size of its inputs and outputs, and by what it took:


# %%
def describe_run(manifest: dict) -> dict:
    processed = DATA_DIR / "processed" / manifest["variant"].lower()
    stages = manifest["stages"].values()
    rows = manifest["rows"]
    return {
        "rows_millions": rows["file"] / 1e6,
        "normal_days": len(list((processed / "transactions").glob("day=*"))),
        "tail_days": len(list((processed / "tail").glob("day=*"))),
        "tail_rows": rows["tail"],
        "tail_laundering": rows["tail_laundering"],
        "rejected_rows": rows["rejected"],
        "duplicates": manifest["duplicates"],
        "csv_gb": manifest["inputs"]["transactions"]["bytes"] / 1e9,
        "parquet_gb": size_gb(processed),
        "minutes": sum(run["seconds"] for run in stages) / 60,
        "peak_memory_gb": max(run["peak_bytes"] for run in stages) / 1e9,
    }


# %%
runs = {variant: describe_run(manifest) for variant, manifest in manifests.items()}

scaling = pd.DataFrame.from_dict(runs, orient="index")
scaling["seconds_per_million"] = 60 * scaling["minutes"] / scaling["rows_millions"]
scaling.round(2).T

# %% [markdown]
# Peak memory includes the Python process, which the engine's limit doesn't cover. The pipeline
# finds the same lengths of normal activity as the paper that introduced the dataset: 10, 16, and
# 97 days. On all three variants, about 60% of the tail is laundering. Time goes mainly to
# validation, the only stage that parses the text of every line:

# %%
stage_seconds = {}
for variant, run in manifests.items():
    stage_seconds[variant] = pd.DataFrame(run["stages"]).loc["seconds"]

stage_minutes = pd.DataFrame(stage_seconds) / 60
stage_minutes.round(2)


# %% [markdown]
# A row-by-row comparison of the larger variants would need them in pandas, so we compare 2,000
# random rows of their interim layers, plus the first and last, with their raw lines instead. The
# IDs equal line numbers because these files have no malformed lines:


# %%
def spot_check(manifest: dict) -> int:
    total = manifest["rows"]["file"]
    rng = np.random.default_rng(2026)
    sampled = rng.choice(total, 2000, replace=False)
    numbers = {int(n) for n in sampled} | {0, total - 1}

    with open(manifest["inputs"]["transactions"]["path"]) as f:
        next(f)
        lines = {n + 1: line for n, line in enumerate(f) if n in numbers}

    with connect() as con:
        open_dataset(con, manifest["variant"])
        typed = con.execute(f"""
            SELECT transaction_id, strftime(timestamp, '%Y/%m/%d %H:%M'), * EXCLUDE (
                transaction_id, timestamp, reject_reason, raw_line, day
            )
            FROM interim.transactions WHERE transaction_id IN {tuple(lines)}
        """).fetchall()

    assert len(typed) == len(lines)

    for number, *values in typed:
        fields = lines[number].rstrip("\n").split(",")
        fields[5], fields[7] = float(fields[5]), float(fields[7])
        fields[10] = fields[10] == "1"
        assert values == fields, number

    return len(typed)


# %%
for variant in ["HI-Medium", "HI-Large"]:
    matched = spot_check(manifests[variant])
    print(f"{variant}: {matched:,} rows match their raw lines")

# %% [markdown]
# For comparison, we measure the in-memory approach of the EDA, which loads and sorts a whole file
# in pandas, on the two variants that fit in memory:

# %%
pandas_runs = {}
pandas_minutes = {}
frame_gb = {}

for variant in ["HI-Small", "HI-Medium"]:
    name = f"pandas on {variant}"
    with stage(name, pandas_runs):
        loaded = load_raw(download(f"{variant}_Trans.csv"))
        loaded = loaded.sort_values("timestamp", kind="stable")

    pandas_minutes[variant] = pandas_runs[name]["seconds"] / 60
    frame_gb[variant] = loaded.memory_usage(deep=True).sum() / 1e9
    del loaded
    _ = gc.collect()

# %% [markdown]
# The HI-Large value is the sorted DataFrame alone, scaled by rows. Sorting needs a copy on top,
# so this value is a lower bound:

# %%
gb_per_million = frame_gb["HI-Medium"] / scaling.loc["HI-Medium", "rows_millions"]
frame_estimate_gb = gb_per_million * scaling.loc["HI-Large", "rows_millions"]

for variant, size in frame_gb.items():
    print(f"pandas DataFrame of {variant}: {size:.2f} GB")
print(f"pandas DataFrame of HI-Large, estimated: {frame_estimate_gb:.1f} GB")

# %% [markdown]
# Both approaches side by side:

# %%
approaches = {
    "pipeline_minutes": scaling["minutes"],
    "pandas_minutes": pd.Series(pandas_minutes),
    "pipeline_peak_gb": scaling["peak_memory_gb"],
    "pandas_frame_gb": pd.Series(frame_gb),
}

pd.DataFrame(approaches).reindex(variants).round(2)

# %% [markdown]
# pandas is faster on the variants that fit, because it neither validates nor writes. However, its
# DataFrame grows with the file and would exceed the allocated memory on HI-Large, while the
# pipeline's peak stays below 3 GB. The plot leaves room for its legend above the data:

# %%
millions = scaling["rows_millions"]
peak_gb = scaling["peak_memory_gb"]
measured_gb = pd.Series(list(frame_gb.values()), index=millions.iloc[:2])
estimated_gb = pd.Series([frame_gb["HI-Medium"], frame_estimate_gb], index=millions.iloc[1:])

estimate_label = "pandas DataFrame, estimated"
estimate_style = {"linestyle": "--", "marker": "o", "markevery": [1], "markerfacecolor": "white"}
machine_label = f"Machine memory ({machine_gb:.1f} GB)"

fig, ax = plt.subplots(figsize=(4.2, 2.6), layout="constrained")
ax.plot(millions, peak_gb, color=PIPELINE_COLOR, marker="o", linewidth=2, label="Pipeline peak")
ax.plot(measured_gb, color=PANDAS_COLOR, marker="o", linewidth=2, label="pandas DataFrame")
ax.plot(estimated_gb, color=PANDAS_COLOR, linewidth=2, label=estimate_label, **estimate_style)

ax.axhline(machine_gb, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.5, label=machine_label)

ax.set_xlim(0)
ax.set_ylim(0, 2.4 * machine_gb)

ax.set_xlabel("Transactions (millions)")
ax.set_ylabel("Memory (GB)")
ax.set_title("Peak memory")
ax.legend(loc="upper left", frameon=False)

save_figure(fig, "p3-pipeline-scaling")
plt.show()


# %% [markdown]
# ## 14. Storage
#
# The storage format decides how much later work costs. We ask the same two questions of the
# HI-Large CSV and of its Parquet tables, with the same engine: one that needs a single day, and
# one that needs all of them. The following function measures how long a query takes:


# %%
def timed(con: duckdb.DuckDBPyConnection, query: str) -> float:
    start = time.perf_counter()
    con.execute(query).fetchall()
    return time.perf_counter() - start


# %% [markdown]
# Both questions count the transactions and the laundering, on the eleventh day or on every day:

# %%
large_csv = manifests["HI-Large"]["inputs"]["transactions"]
csv_scan = read_text_csv(large_csv["path"])
csv_laundering = "count(*) FILTER (is_laundering = '1')"

con = connect()
hi_large = open_dataset(con, "HI-Large")
one_day = days_of(con, "processed.transactions")[10]
csv_day_prefix = one_day.strftime("%Y/%m/%d")

csv_day = f"""
    SELECT count(*), {csv_laundering} FROM {csv_scan}
    WHERE timestamp LIKE '{csv_day_prefix}%'
"""
csv_all = f"SELECT left(timestamp, 10), count(*), {csv_laundering} FROM {csv_scan} GROUP BY 1"

parquet_day = f"""
    SELECT count(*), count(*) FILTER (is_laundering) FROM processed.transactions
    WHERE day = DATE '{one_day}'
"""
parquet_all = """
    SELECT day, count(*), count(*) FILTER (is_laundering) FROM processed.transactions GROUP BY 1
"""

storage = {
    "CSV": {
        "size_gb": large_csv["bytes"] / 1e9,
        "one_day_seconds": timed(con, csv_day),
        "all_days_seconds": timed(con, csv_all),
    },
    "Parquet": {
        "size_gb": size_gb(hi_large["processed.transactions"]),
        "one_day_seconds": timed(con, parquet_day),
        "all_days_seconds": timed(con, parquet_all),
    },
}
con.close()

pd.DataFrame(storage).T.round(2)

# %% [markdown]
# ## Conclusions
#
# The pipeline turns the raw files of any HI variant into validated, day-partitioned Parquet tables:
#
# 1. **Agreement.** On HI-Small, the output matches the in-memory cleaning of the value chain row
#    by row, so feature engineering can start from `data/processed/hi-small`.
# 2. **Robustness.** Every injected fault ends as expected, and every failed run leaves the
#    published version in place, with bad rows quarantined together with their reasons.
# 3. **Scale.** The same code processes HI-Large within a fixed memory limit, with a peak below
#    3 GB, where pandas would exceed the allocated memory.
# 4. **Storage.** The tables take under a third of the CSV's space, and a query of one day reads
#    only its folder, so it takes a fraction of a second.
