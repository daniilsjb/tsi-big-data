"""Transaction features, computed in batch with DuckDB or online, one transaction at a time.

Both implementations follow `notebooks/4.0-db-feature-engineering`. A transaction has its own
columns and the history of its two accounts. Only earlier minutes count as history, because the
timestamps have a resolution of one minute. Self-transfers are not counterparties.

Run as a script, the module writes the feature table that the model trains on.
"""

from collections import deque
from collections.abc import Iterator
import copy
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import typer

from loguru import logger

from aml.config import PROCESSED_DATA_DIR

CATEGORIES = ["payment_format", "payment_currency", "receiving_currency"]

HISTORY = [
    "pair_count",
    "sender_sent",
    "sender_receivers",
    "sender_received",
    "sender_senders",
    "receiver_received",
    "receiver_senders",
    "receiver_sent",
    "receiver_receivers",
    "sender_age_hours",
    "receiver_age_hours",
    "amount_to_sender_mean",
    "sender_sent_24h",
    "sender_usd_received_24h",
    "receiver_received_24h",
]

NUMBERS = ["log_amount", "cross_currency", "cross_bank", "self_transfer", "hour", *HISTORY]
INPUTS = CATEGORIES + NUMBERS  # The model's inputs, in order

WINDOW_MINUTES = 24 * 60

# ---------------------------------------------------------------------------------------- Batch

ACTIVITY = """
    CREATE OR REPLACE TABLE activity AS
    WITH links AS (
        SELECT
            sender, receiver, timestamp, amount_in_usd::DECIMAL(18, 2) AS cents,
            row_number() OVER (
                PARTITION BY sender, receiver ORDER BY timestamp, transaction_id
            ) = 1 AS new_link
        FROM {rows}
        WHERE sender != receiver
    )
    SELECT
        account, minute,
        sum(sent) AS sent, sum(new_receiver) AS new_receivers,
        sum(usd_sent) AS usd_sent, sum(received) AS received,
        sum(new_sender) AS new_senders, sum(usd_received) AS usd_received
    FROM (
        SELECT
            sender AS account, timestamp AS minute,
            1 AS sent, new_link::INT AS new_receiver, cents AS usd_sent,
            0 AS received, 0 AS new_sender, 0.00 AS usd_received
        FROM links
        UNION ALL
        SELECT receiver, timestamp, 0, 0, 0.00, 1, new_link::INT, cents FROM links
    )
    GROUP BY ALL
"""

TOTALS = """
    CREATE OR REPLACE TABLE totals AS
    SELECT
        account, minute,
        sum(sent) OVER history AS sent,
        sum(new_receivers) OVER history AS receivers,
        sum(usd_sent) OVER history AS usd_sent,
        sum(received) OVER history AS received,
        sum(new_senders) OVER history AS senders,
        sum(usd_received) OVER history AS usd_received,
        min(minute) OVER (PARTITION BY account) AS first_minute
    FROM activity
    WINDOW history AS (PARTITION BY account ORDER BY minute ROWS UNBOUNDED PRECEDING);

    CREATE OR REPLACE TABLE pair_totals AS
    SELECT
        sender, receiver, minute,
        sum(n) OVER (PARTITION BY sender, receiver ORDER BY minute ROWS UNBOUNDED PRECEDING) AS n
    FROM (SELECT sender, receiver, timestamp AS minute, count(*) AS n FROM {rows} GROUP BY ALL)
"""

FEATURES = """
    CREATE OR REPLACE TABLE features AS
    SELECT
        t.transaction_id,
        coalesce(p.n, 0) AS pair_count,
        coalesce(s.sent, 0) AS sender_sent,
        coalesce(s.receivers, 0) AS sender_receivers,
        coalesce(s.received, 0) AS sender_received,
        coalesce(s.senders, 0) AS sender_senders,
        coalesce(s.sent, 0) - coalesce(s_day.sent, 0) AS sender_sent_24h,
        (coalesce(s.usd_received, 0) - coalesce(s_day.usd_received, 0))::DOUBLE
            AS sender_usd_received_24h,
        t.amount_in_usd / nullif(s.usd_sent::DOUBLE / s.sent, 0) AS amount_to_sender_mean,
        coalesce(date_diff('minute', s.first_minute, t.timestamp) / 60, 0) AS sender_age_hours,
        coalesce(r.received, 0) AS receiver_received,
        coalesce(r.senders, 0) AS receiver_senders,
        coalesce(r.sent, 0) AS receiver_sent,
        coalesce(r.receivers, 0) AS receiver_receivers,
        coalesce(r.received, 0) - coalesce(r_day.received, 0) AS receiver_received_24h,
        coalesce(date_diff('minute', r.first_minute, t.timestamp) / 60, 0) AS receiver_age_hours
    FROM {rows} AS t
    ASOF LEFT JOIN pair_totals AS p
        ON t.sender = p.sender AND t.receiver = p.receiver AND t.timestamp > p.minute
    ASOF LEFT JOIN totals AS s
        ON t.sender = s.account AND t.timestamp > s.minute
    ASOF LEFT JOIN totals AS s_day
        ON t.sender = s_day.account AND t.timestamp - INTERVAL 1 DAY > s_day.minute
    ASOF LEFT JOIN totals AS r
        ON t.receiver = r.account AND t.timestamp > r.minute
    ASOF LEFT JOIN totals AS r_day
        ON t.receiver = r_day.account AND t.timestamp - INTERVAL 1 DAY > r_day.minute
"""


def build_history(con: duckdb.DuckDBPyConnection, rows: str) -> pd.DataFrame:
    """Compute the history features of a table of transactions, indexed by transaction ID.

    `rows` is a table name or a subquery with the columns of the processed transactions.
    """
    for query in [ACTIVITY, TOTALS, FEATURES]:
        con.execute(query.format(rows=rows))

    history = con.execute("FROM features").df().set_index("transaction_id")

    for table in ["activity", "totals", "pair_totals", "features"]:
        con.execute(f"DROP TABLE {table}")

    return history


def add_transaction_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Add the features of the transactions themselves to a frame of transactions."""
    return rows.assign(
        log_amount=np.log10(rows["amount_in_usd"]),
        cross_currency=rows["payment_currency"] != rows["receiving_currency"],
        cross_bank=rows["from_bank"] != rows["to_bank"],
        self_transfer=rows["sender"] == rows["receiver"],
        hour=rows["timestamp"].dt.hour,
    )


def batch_features(con: duckdb.DuckDBPyConnection, rows: str) -> pd.DataFrame:
    """Compute all the model's inputs for a table of transactions, indexed by transaction ID."""
    transactions = con.execute(f"FROM {rows}").df().set_index("transaction_id")
    history = build_history(con, rows)

    features = add_transaction_features(transactions).join(history)
    features["amount_to_sender_mean"] = features["amount_to_sender_mean"].fillna(1.0)
    return features[INPUTS]


# --------------------------------------------------------------------------------------- Online


@dataclass(frozen=True)
class Transaction:
    """A transaction as the online features need it, with the amount already in USD."""

    timestamp: datetime
    sender: int | str  # The service uses account numbers, and the tests use letters
    receiver: int | str
    from_bank: str
    to_bank: str
    amount_in_usd: float
    payment_currency: str
    receiving_currency: str
    payment_format: str


@dataclass
class Account:
    """An account's history up to the last finished minute, plus its activity in the window."""

    sent: int = 0
    receivers: int = 0
    cents_sent: int = 0

    received: int = 0
    senders: int = 0
    cents_received: int = 0

    first_minute: int | None = None
    recent: deque = field(default_factory=deque)  # (minute, sent, received, cents), oldest first

    def trim(self, minute: int) -> None:
        """Remove the window entries that are older than 24 hours before a minute."""
        while self.recent and self.recent[0][0] < minute - WINDOW_MINUTES:
            self.recent.popleft()

    def window(self, minute: int) -> tuple[int, int, int]:
        """Remove old entries, then sum the sent, received, and cents received in the window."""
        self.trim(minute)
        return tuple(sum(entry[k] for entry in self.recent) for k in (1, 2, 3))

    def add_to_window(self, minute: int, sent: int = 0, received: int = 0, cents: int = 0) -> None:
        """Add activity to the last entry of the window, or start a new entry."""
        if self.recent and self.recent[-1][0] == minute:
            _, old_sent, old_received, old_cents = self.recent[-1]
            self.recent[-1] = (minute, old_sent + sent, old_received + received, old_cents + cents)
        else:
            self.recent.append((minute, sent, received, cents))

    def hours_since_first_seen(self, minute: int) -> float:
        """Return the hours since the first activity, or zero for an account without history."""
        return 0.0 if self.first_minute is None else (minute - self.first_minute) / 60


EPOCH = datetime(1970, 1, 1)


def to_minute(timestamp: datetime) -> int:
    """Count the minutes since 1970. The dataset has no time zones."""
    return (timestamp - EPOCH) // timedelta(minutes=1)


def to_cents(amount: float) -> int:
    """Round an amount to whole cents, halves up, as DuckDB casts a double to DECIMAL(18, 2)."""
    return math.floor(amount * 100 + 0.5)


class AccountState:
    """Keeps the account histories and updates them one transaction at a time, in time order.

    The features of a transaction see only earlier minutes. Thus the state holds back the
    transactions of a minute until the stream moves on to a later minute.
    """

    def __init__(self) -> None:
        self.accounts: dict[int | str, Account] = {}
        self.pairs: dict[tuple, int] = {}
        self.minute: int | None = None
        self.pending: list[Transaction] = []

    def features(self, tx: Transaction) -> dict:
        """Compute the features of a transaction from the history before its minute.

        This moves the clock to the minute of the transaction.
        """
        minute = self._move_to(tx.timestamp)
        sender = self.accounts.get(tx.sender) or Account()
        receiver = self.accounts.get(tx.receiver) or Account()

        sender_sent_24h, _, sender_cents_24h = sender.window(minute)
        _, receiver_received_24h, _ = receiver.window(minute)
        mean_sent = sender.cents_sent / 100 / sender.sent if sender.sent else None

        return {
            "payment_format": tx.payment_format,
            "payment_currency": tx.payment_currency,
            "receiving_currency": tx.receiving_currency,
            "log_amount": np.log10(tx.amount_in_usd),  # As in batch, to the last bit
            "cross_currency": tx.payment_currency != tx.receiving_currency,
            "cross_bank": tx.from_bank != tx.to_bank,
            "self_transfer": tx.sender == tx.receiver,
            "hour": tx.timestamp.hour,
            "pair_count": self.pairs.get((tx.sender, tx.receiver), 0),
            "sender_sent": sender.sent,
            "sender_receivers": sender.receivers,
            "sender_received": sender.received,
            "sender_senders": sender.senders,
            "receiver_received": receiver.received,
            "receiver_senders": receiver.senders,
            "receiver_sent": receiver.sent,
            "receiver_receivers": receiver.receivers,
            "sender_age_hours": sender.hours_since_first_seen(minute),
            "receiver_age_hours": receiver.hours_since_first_seen(minute),
            "amount_to_sender_mean": tx.amount_in_usd / mean_sent if mean_sent else 1.0,
            "sender_sent_24h": sender_sent_24h,
            "sender_usd_received_24h": sender_cents_24h / 100,
            "receiver_received_24h": receiver_received_24h,
        }

    def preview(self, tx: Transaction) -> dict:
        """Compute the features of a transaction as `features` does, but keep the state unchanged.

        A later minute sees the pending transactions. Thus the preview applies the pending
        transactions of the two accounts to copies of these accounts. The features of the
        transaction depend only on these two accounts and their pairs.
        """
        involved = {tx.sender, tx.receiver}

        trial = AccountState()
        trial.minute = self.minute
        trial.pending = [p for p in self.pending if involved & {p.sender, p.receiver}]

        pairs = [(p.sender, p.receiver) for p in trial.pending] + [(tx.sender, tx.receiver)]
        trial.pairs = {pair: self.pairs[pair] for pair in pairs if pair in self.pairs}
        trial.accounts = {k: copy.deepcopy(self.accounts[k]) for k in involved if k in self.accounts}

        return trial.features(tx)

    def observe(self, tx: Transaction) -> dict:
        """Compute the features of a transaction, then record it in the history."""
        features = self.features(tx)
        self.pending.append(tx)
        return features

    def record(self, tx: Transaction) -> None:
        """Record a transaction in the history, but do not compute its features."""
        self._move_to(tx.timestamp)
        self.pending.append(tx)

    def _move_to(self, timestamp: datetime) -> int:
        """Move the clock to the minute of a transaction.

        When the minute changes, this first applies the pending transactions of the last minute.
        """
        minute = to_minute(timestamp)

        if self.minute is not None and minute < self.minute:
            raise ValueError(f"Transactions must arrive in time order, got {timestamp}")

        if minute != self.minute:
            self.flush()
            self.minute = minute

        return minute

    def flush(self) -> None:
        """Apply the transactions of the last minute to the history."""
        for tx in self.pending:
            pair = (tx.sender, tx.receiver)
            new_link = pair not in self.pairs
            self.pairs[pair] = self.pairs.get(pair, 0) + 1

            if tx.sender == tx.receiver:
                continue  # Self-transfers are not counterparties

            cents = to_cents(tx.amount_in_usd)

            sender = self._account(tx.sender)
            sender.sent += 1
            sender.receivers += new_link
            sender.cents_sent += cents
            sender.add_to_window(self.minute, sent=1)

            receiver = self._account(tx.receiver)
            receiver.received += 1
            receiver.senders += new_link
            receiver.cents_received += cents
            receiver.add_to_window(self.minute, received=1, cents=cents)

        self.pending = []

    def _account(self, key: int | str) -> Account:
        """Return the account of a key. Create the account at its first activity."""
        account = self.accounts.get(key)
        if account is None:
            account = self.accounts[key] = Account(first_minute=self.minute)
        return account


TRANSACTION_COLUMNS = [
    "timestamp",
    "sender",
    "receiver",
    "from_bank",
    "to_bank",
    "amount_in_usd",
    "payment_currency",
    "receiving_currency",
    "payment_format",
]


def transactions(rows: pd.DataFrame) -> Iterator[Transaction]:
    """Turn processed transactions into `Transaction` objects, in the order of the rows."""
    for values in rows[TRANSACTION_COLUMNS].itertuples(index=False):
        yield Transaction(*values)


def replay(rows: pd.DataFrame, state: AccountState) -> pd.DataFrame:
    """Feed processed transactions through an account state in order, and return their features."""
    observed = [state.observe(tx) for tx in transactions(rows)]
    return pd.DataFrame(observed, index=rows.index)[INPUTS]


def build_state(rows: pd.DataFrame) -> AccountState:
    """Record processed transactions in a new account state, in order.

    The last minute stays pending, as in a live stream. Thus a later transaction in the same
    minute does not see it. The windows keep only the 24 hours that later transactions can see.
    """
    state = AccountState()
    for tx in transactions(rows):
        state.record(tx)

    for account in state.accounts.values():
        account.trim(state.minute)

    return state


# ---------------------------------------------------------------------------------- Feature table

app = typer.Typer()

# Days of September 2022 in each period. The warm-up only builds the account histories, and the
# days after the test days are the tail.
PERIODS = {
    "warm-up": [1, 2, 3],
    "train": [4, 5, 6, 7],
    "validation": [8],
    "test": [9, 10],
}

KEYS = ["transaction_id", "timestamp", "day", "sender", "receiver", "is_laundering", "attempt_id", "typology"]


@app.command()
def main(
    input_dir: Path = PROCESSED_DATA_DIR / "hi-small",
    output_dir: Path = PROCESSED_DATA_DIR / "features" / "hi-small",
) -> None:
    """Compute the features of every transaction, and write them with their period, one folder per day."""
    con = duckdb.connect(config={"memory_limit": "2GB", "threads": 4})
    con.execute("SET enable_progress_bar = false")
    con.execute(f"""
        CREATE TABLE transactions AS
        FROM read_parquet('{input_dir}/*/day=*/*.parquet', hive_partitioning = true)
        ORDER BY timestamp, transaction_id
    """)

    rows = con.execute(f"SELECT {', '.join(KEYS)} FROM transactions").df()
    period_of_day = {day: name for name, days in PERIODS.items() for day in days}
    rows.insert(3, "period", rows["timestamp"].dt.day.map(period_of_day).fillna("tail"))

    table = rows.join(batch_features(con, "transactions"), on="transaction_id")
    con.register("feature_table", table)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        COPY (SELECT * REPLACE (day::DATE AS day) FROM feature_table ORDER BY timestamp, transaction_id)
        TO '{output_dir}' (FORMAT parquet, PARTITION_BY (day), COMPRESSION zstd, OVERWRITE)
    """)
    logger.success(f"Features of {len(table):,} transactions saved to {output_dir}")


if __name__ == "__main__":
    app()
