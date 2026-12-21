"""Turn the raw AMLworld files into validated Parquet tables, one folder per day.

This follows `notebooks/3.0-db-data-pipeline`, which also tests the pipeline. A run has five
stages: acquisition, validation, patterns, transformation, and publication. It builds the new
version in a staging folder and replaces the published version only when every check passes.
Rows that break a rule go to a quarantine, and too many of them stop the run.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

import duckdb
import pandas as pd

import typer

from loguru import logger

from aml.config import DATA_DIR
from aml.dataset import download

app = typer.Typer()

MEMORY_LIMIT = "2GB"
THREADS = 4

MAX_BAD_ROWS = 0.001  # Share of invalid rows, and of duplicate rows, in a file that can be trusted
MAX_BAD_PATTERNS = 0.05  # Share of malformed attempts, and of pattern rows without a transaction
TAIL_VOLUME_SHARE = 0.01  # Share of the busiest day's transactions on a day of normal activity
TEST_DAY_COUNT = 2  # Days at the end of normal activity that the USD rates must not use

RAW_HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)

COLUMNS = [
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

CURRENCIES = (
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

PAYMENT_FORMATS = ("ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire")


class PipelineError(Exception):
    """Raised when an input cannot be trusted, so the run stops."""


class SchemaError(PipelineError):
    """Raised when a raw file does not have the expected columns."""


class DataQualityError(PipelineError):
    """Raised when too many rows break the rules, or a required value is missing."""


class ReconciliationError(PipelineError):
    """Raised when the outputs do not agree with the inputs."""


@dataclass
class Run:
    """A run of the pipeline: its variant, staging folder, connection, and findings."""

    variant: str
    folder: Path
    con: duckdb.DuckDBPyConnection
    manifest: dict


def check_tolerance(bad: int, total: int, limit: float, problem: str) -> None:
    """Log the share of bad items, and stop the run when it is above the limit."""
    share = bad / total
    logger.info(f"{bad:,} of {total:,} {problem} ({share:.3%})")
    if share > limit:
        raise DataQualityError(f"{share:.1%} of the {problem}")


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Log the start and the duration of a stage, or the error that stopped it."""
    start = time.perf_counter()
    logger.info(f"{name}: started")

    try:
        yield
    except Exception as error:
        logger.error(f"{name}: stopped by {type(error).__name__}: {error}")
        raise

    logger.info(f"{name}: finished in {time.perf_counter() - start:.1f} s")


# ---------------------------------------------------------------------------------------- Tables


def connect(**config: str) -> duckdb.DuckDBPyConnection:
    """Open a connection with the limits and a schema for each layer of the output."""
    con = duckdb.connect(config={"memory_limit": MEMORY_LIMIT, "threads": THREADS, **config})
    con.execute("SET enable_progress_bar = false")
    con.execute("CREATE SCHEMA interim")
    con.execute("CREATE SCHEMA processed")
    return con


def open_table(con: duckdb.DuckDBPyConnection, table: str, path: Path) -> None:
    """Open a Parquet file as a table, or a folder with one subfolder per day as a view."""
    if path.is_dir():
        files = f"read_parquet('{path}/day=*/*.parquet', hive_partitioning = true)"
        con.execute(f"CREATE OR REPLACE VIEW {table} AS FROM {files}")
    else:
        con.execute(f"CREATE OR REPLACE TABLE {table} AS FROM '{path}'")


def save(run: Run, table: str, query: str) -> None:
    """Save the result of a query to the staging folder, and open it as a table."""
    layer, name = table.split(".")
    path = run.folder / layer / f"{name}.parquet"
    run.con.execute(f"COPY ({query}) TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
    open_table(run.con, table, path)


def first_row(con: duckdb.DuckDBPyConnection, query: str) -> tuple:
    """Return the only row of a query. Reading it whole closes the result."""
    return con.execute(query).fetchall()[0]


def days_of(con: duckdb.DuckDBPyConnection, table: str) -> list[date]:
    """List the days of a table that is split by day."""
    days = con.execute(f"SELECT DISTINCT day FROM {table} ORDER BY day").fetchall()
    return [day for (day,) in days]


def remove(path: Path) -> None:
    """Delete a file or a folder."""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------------- Acquisition


def inspect_file(path: Path) -> dict:
    """Count the lines of a file, independently of the engine that parses it later."""
    lines = 0
    last_byte = b"\n"
    with open(path, "rb") as file:
        while chunk := file.read(2**20):
            lines += chunk.count(b"\n")
            last_byte = chunk[-1:]

    if last_byte != b"\n":
        lines += 1  # A last line without a line break still counts

    with open(path, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()

    return {"path": str(path), "bytes": path.stat().st_size, "lines": lines, "sha256": digest}


def acquire(run: Run) -> dict:
    """Download both files of the variant, check their versions, and count their lines."""
    names = {"transactions": f"{run.variant}_Trans.csv", "patterns": f"{run.variant}_Patterns.txt"}
    return {"inputs": {kind: inspect_file(download(name)) for kind, name in names.items()}}


# ------------------------------------------------------------------------------------ Validation

TEXT_COLUMNS = dict.fromkeys(COLUMNS, "VARCHAR")

PARSED_COLUMNS = """
    try_strptime(timestamp, '%Y/%m/%d %H:%M') AS parsed_timestamp,
    try_cast(amount_paid AS DOUBLE) AS parsed_paid,
    try_cast(amount_received AS DOUBLE) AS parsed_received
"""

TYPED_COLUMNS = """
    parsed_timestamp AS timestamp,
    from_bank, from_account, to_bank, to_account,
    parsed_received AS amount_received, receiving_currency,
    parsed_paid AS amount_paid, payment_currency,
    payment_format,
    is_laundering = '1' AS is_laundering
"""

ROW_RULES = {
    "invalid timestamp": "parsed_timestamp IS NOT NULL",
    "invalid bank": "regexp_full_match(from_bank, '[0-9]+') AND regexp_full_match(to_bank, '[0-9]+')",
    "invalid account": "regexp_full_match(from_account, '[0-9A-F]+') AND regexp_full_match(to_account, '[0-9A-F]+')",
    "invalid amount": (
        "isfinite(parsed_paid) AND parsed_paid > 0 AND isfinite(parsed_received) AND parsed_received > 0"
    ),
    "unknown currency": f"payment_currency IN {CURRENCIES} AND receiving_currency IN {CURRENCIES}",
    "unknown payment format": f"payment_format IN {PAYMENT_FORMATS}",
    "invalid label": "is_laundering IN ('0', '1')",
    "inconsistent amounts": "payment_currency != receiving_currency OR parsed_paid = parsed_received",
}

# The name of the first rule that a row breaks, or no name
RULE_CASES = [f"WHEN NOT coalesce({rule}, false) THEN '{name}'" for name, rule in ROW_RULES.items()]
REASON = "CASE " + " ".join(RULE_CASES) + " END"


def check_file(source: dict) -> None:
    """Stop the run when a file does not have the expected header or has no rows."""
    with open(source["path"]) as file:
        header = file.readline().rstrip("\n")

    if header != RAW_HEADER:
        raise SchemaError(f"Unexpected header: {header!r}")
    if source["lines"] < 2:
        raise DataQualityError("The file has no rows")


def read_text_csv(path: str, store_rejects: bool = False) -> str:
    """Read every field as text, without quoting, since the files have no quotes.

    With quoting on, a stray quotation mark would merge the following lines into one field.
    Lines with the wrong number of fields go to the reject store.
    """
    return f"""
        read_csv(
            '{path}', header = true, columns = {TEXT_COLUMNS}, auto_detect = false,
            delim = ',', quote = '', escape = '', store_rejects = {store_rejects}
        )
    """


def write_checked_rows(run: Run, path: str) -> None:
    """Number the rows in file order, check them, and write them in one folder per day.

    The rows that break a rule go to a folder of their own, with their reason and raw line.
    """
    rows = read_text_csv(path, store_rejects=True)
    raw_fields = ", ".join(f"coalesce({name}, '')" for name in COLUMNS)
    folder = run.folder / "interim/transactions"

    run.con.execute(f"""
        COPY (
            WITH
                scanned AS (SELECT row_number() OVER () AS transaction_id, * FROM {rows}),
                parsed AS (SELECT *, {PARSED_COLUMNS} FROM scanned),
                checked AS (SELECT *, {REASON} AS reject_reason FROM parsed)
            SELECT
                transaction_id,
                {TYPED_COLUMNS},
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


def write_bad_rows(run: Run) -> None:
    """Put the rows that break a rule and the malformed lines in the quarantine `bad_rows`."""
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


def count_bad_rows(con: duckdb.DuckDBPyConnection) -> int:
    """Log the quarantined rows by reason, and return their number."""
    reasons = con.execute("""
        SELECT reason, count(*) AS n_rows FROM interim.bad_rows
        GROUP BY reason ORDER BY n_rows DESC
    """).fetchall()

    for reason, n_rows in reasons:
        logger.warning(f"Quarantined rows ({reason}): {n_rows:,}")

    return sum(n_rows for _, n_rows in reasons)


def count_duplicates(con: duckdb.DuckDBPyConnection) -> int:
    """Count the extra copies of exact duplicates, one day at a time."""
    keys = ", ".join(COLUMNS)
    duplicates = 0
    for day in days_of(con, "interim.transactions"):
        copies = f"""
            SELECT count(*) AS copies FROM interim.transactions
            WHERE day = DATE '{day}' GROUP BY {keys}
        """
        (extra,) = first_row(con, f"SELECT coalesce(sum(copies - 1), 0) FROM ({copies})")
        duplicates += extra

    return duplicates


def validate(run: Run) -> dict:
    """Check the header and every row. Too many bad rows or duplicates stop the run."""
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


# -------------------------------------------------------------------------------------- Patterns

BEGIN_LINE = re.compile(r"BEGIN LAUNDERING ATTEMPT - (?P<typology>[A-Z-]+)(:\s*(?P<detail>.*))?")
END_LINE = re.compile(r"END LAUNDERING ATTEMPT - (?P<typology>[A-Z-]+)")


def split_attempt(block: str) -> tuple[str, str, list[list[str]]]:
    """Split an attempt into its typology, the typology's detail, and its transaction rows."""
    first, *rows, last = block.splitlines()

    begin = BEGIN_LINE.fullmatch(first)
    if begin is None:
        raise ValueError(f"no BEGIN line: {first!r}")

    end = END_LINE.fullmatch(last)
    if end is None or end["typology"] != begin["typology"]:
        raise ValueError(f"no matching END line: {last!r}")

    fields = [row.split(",") for row in rows]
    if any(len(row) != len(COLUMNS) for row in fields):
        raise ValueError("a row with the wrong number of fields")

    return begin["typology"], begin["detail"] or "", fields


def parse_patterns(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse the attempts and their rows. A malformed attempt goes to the quarantine."""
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
    rows = pd.DataFrame(rows, columns=["attempt_id", *COLUMNS])
    malformed = pd.DataFrame(malformed, columns=["reason", "raw_line"], dtype=str)
    return attempts, rows, malformed


def link_rows(con: duckdb.DuckDBPyConnection) -> None:
    """Link the pattern rows to the laundering transactions on all columns, after the same casts.

    Duplicate rows are numbered on both sides and paired one to one. A pattern row without a
    transaction keeps an empty ID.
    """
    keys = ", ".join(COLUMNS)
    con.execute(f"""
        CREATE TEMP TABLE linked_rows AS
        WITH
            typed_rows AS (
                SELECT attempt_id, concat_ws(',', {keys}) AS raw_line, {TYPED_COLUMNS}
                FROM (SELECT *, {PARSED_COLUMNS} FROM parsed_rows)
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


PATTERN_TABLES = {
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


def link_patterns(run: Run) -> dict:
    """Link the attempts to their transactions. Too many rows without a transaction stop the run."""
    path = Path(run.manifest["inputs"]["patterns"]["path"])
    attempts, rows, malformed = parse_patterns(path)
    run.con.register("parsed_attempts", attempts)
    run.con.register("parsed_rows", rows)
    run.con.register("malformed_attempts", malformed)

    link_rows(run.con)
    for table, query in PATTERN_TABLES.items():
        save(run, table, query)

    linked, total = first_row(run.con, "SELECT count(transaction_id), count(*) FROM linked_rows")
    unmatched = total - linked
    if unmatched > 0:
        logger.warning(f"Quarantined {unmatched:,} pattern rows without a transaction")

    check_tolerance(unmatched, total, MAX_BAD_PATTERNS, "pattern rows have no transaction")
    return {"attempts": len(attempts), "bad_patterns": len(malformed) + unmatched}


# -------------------------------------------------------------------------------- Transformation


def find_periods(con: duckdb.DuckDBPyConnection) -> tuple[date, date]:
    """Find the last day of normal activity from the daily volumes, and the first test day."""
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


def write_usd_rates(run: Run, first_test_day: date) -> None:
    """Estimate each currency's USD rate as the median of its exchanges before the test days."""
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
        raise DataQualityError(f"No USD rate for {sorted(row[0] for row in missing)}")


def write_accounts(run: Run) -> None:
    """Number each (bank, account ID) pair, since account IDs are unique only within a bank.

    Each side is deduplicated on its own first, which keeps HI-Large within the memory limit.
    """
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


def write_day(con: duckdb.DuckDBPyConnection, day_folder: Path, path: Path) -> None:
    """Convert the amounts of one day to USD, number its accounts, and add its attempts."""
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


def transform(run: Run) -> dict:
    """Transform the rows one day at a time, and put the days after normal activity in `tail`."""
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


# ----------------------------------------------------------------------------------- Publication

ROW_COUNTS = {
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

# An order-independent hash of every column that both layers have
ROW_HASH = """
    bit_xor(hash(
        transaction_id, timestamp, from_bank, to_bank, amount_paid, payment_currency,
        amount_received, receiving_currency, payment_format, is_laundering
    ))
"""

ROW_HASHES = {
    "accepted": f"SELECT {ROW_HASH} FROM interim.transactions",
    "published": f"SELECT {ROW_HASH} FROM published",
}


def evaluate(con: duckdb.DuckDBPyConnection, queries: dict[str, str]) -> dict:
    """Run queries that return a single value each."""
    return {name: first_row(con, query)[0] for name, query in queries.items()}


def reconcile(run: Run) -> dict:
    """Follow every row from the raw file to the published tables, and stop when one is lost."""
    run.con.execute("CREATE TEMP VIEW published AS FROM processed.transactions UNION ALL FROM processed.tail")

    rows = {"file": run.manifest["inputs"]["transactions"]["lines"] - 1}
    rows |= evaluate(run.con, ROW_COUNTS)
    hashes = evaluate(run.con, ROW_HASHES)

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


def publish(manifest: dict, staging: Path, interim: Path, processed: Path) -> None:
    """Swap the finished folders into place. The manifest moves last, so it marks a complete dataset."""
    (staging / "processed/manifest.json").write_text(json.dumps(manifest, indent=2))
    (processed / "manifest.json").unlink(missing_ok=True)

    for built, target in [(staging / "interim", interim), (staging / "processed", processed)]:
        remove(target)
        built.rename(target)

    remove(staging)


STAGES = {
    "Acquisition": acquire,
    "Validation": validate,
    "Patterns": link_patterns,
    "Transformation": transform,
    "Publication": reconcile,
}


@app.command()
def main(variant: str = "HI-Small", data_dir: Path = DATA_DIR) -> None:
    """Build the tables of a variant in data/interim and data/processed."""
    slug = variant.lower()
    staging = data_dir / "interim" / f".staging-{slug}"
    remove(staging)
    (staging / "interim").mkdir(parents=True)
    (staging / "processed").mkdir()
    (data_dir / "processed").mkdir(exist_ok=True)

    manifest = {"variant": variant, "memory_limit": MEMORY_LIMIT, "threads": THREADS}
    with connect(temp_directory=str(staging / "spill")) as con:
        run = Run(variant, staging, con, manifest)
        for name, step in STAGES.items():
            with stage(name):
                manifest |= step(run)

    manifest["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    publish(manifest, staging, data_dir / "interim" / slug, data_dir / "processed" / slug)

    published, tail = manifest["rows"]["published"], manifest["rows"]["tail"]
    logger.success(f"{variant} published: {published:,} rows, {tail:,} of them in the tail")


if __name__ == "__main__":
    app()
