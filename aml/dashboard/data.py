"""Data access for the dashboard: small DuckDB queries over the Parquet outputs of the notebooks.

The dashboard never loads the full dataset. DuckDB reads only the rows and columns that a view
needs, and the app caches each result, so a rerun of the Streamlit script costs almost nothing.
"""

import json
from pathlib import Path
from typing import NamedTuple

import duckdb
import numpy as np
import pandas as pd

from aml.config import MODELS_DIR, PROCESSED_DATA_DIR
from aml.dashboard import wording

SCORES_DIR = PROCESSED_DATA_DIR / "scores" / "hi-small"
DATA_DIR = PROCESSED_DATA_DIR / "hi-small"
FEATURES_DIR = PROCESSED_DATA_DIR / "features" / "hi-small"

VALIDATION_DAY = 8  # The day of September 2022 that the threshold is fitted on
TEST_DAYS = (9, 10)  # The days that no step of training has seen
TEST_PERIOD = "Sep 9-10"
END = pd.Timestamp(2022, 9, max(TEST_DAYS) + 1)  # What happens from here on is unknown

# The team, as planned in the EDA
DESKS = 40  # One analyst per desk
ALERTS_PER_DESK = 25  # A day's work for one analyst
MINUTES_PER_ALERT = 20

# Plain-language names of the model's inputs, for the explanations
FEATURE_LABELS = {
    "payment_format": "Payment format",
    "payment_currency": "Payment currency",
    "receiving_currency": "Receiving currency",
    "log_amount": "Amount in USD",
    "cross_currency": "Changes currency",
    "cross_bank": "Crosses banks",
    "self_transfer": "Self-transfer",
    "hour": "Hour of the day",
    "pair_count": "Earlier payments from this sender to this receiver",
    "sender_sent": "Payments the sender made before",
    "sender_receivers": "Accounts the sender paid before",
    "sender_received": "Payments the sender received before",
    "sender_senders": "Accounts that paid the sender before",
    "receiver_received": "Payments the receiver received before",
    "receiver_senders": "Accounts that paid the receiver before",
    "receiver_sent": "Payments the receiver made before",
    "receiver_receivers": "Accounts the receiver paid before",
    "sender_age_hours": "Hours since the sender's first transaction",
    "receiver_age_hours": "Hours since the receiver's first transaction",
    "amount_to_sender_mean": "Amount against the sender's average payment",
    "sender_sent_24h": "Payments the sender made in the last 24 hours",
    "sender_usd_received_24h": "USD the sender received in the last 24 hours",
    "receiver_received_24h": "Payments the receiver received in the last 24 hours",
}

DAY = pd.Timedelta(hours=24)

# A laundering transaction's typology, e.g., "Fan-out", or "Untyped" outside the patterns file
TYPOLOGY = """
    CASE WHEN is_laundering
        THEN coalesce(upper(typology[1]) || lower(typology[2:]), 'Untyped')
    END
"""

# ------------------------------------------------------------------------------------- Loading


def missing_files() -> list[Path]:
    """The files that the app can't open without, and that the notebooks have not written yet."""
    needed = [
        DATA_DIR / "accounts.parquet",
        DATA_DIR / "transactions",
        FEATURES_DIR,
        SCORES_DIR / "scores.parquet",
        SCORES_DIR / "explanations.parquet",
        MODELS_DIR / "model.json",
    ]
    return [path for path in needed if not path.exists()]


def connect(
    scores_dir: Path = SCORES_DIR, data_dir: Path = DATA_DIR, features_dir: Path = FEATURES_DIR
) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB with views over the Parquet files. Views read nothing yet."""
    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")

    con.execute(f"CREATE VIEW scores AS FROM '{scores_dir}/scores.parquet'")
    con.execute(f"CREATE VIEW explanations AS FROM '{scores_dir}/explanations.parquet'")
    con.execute(f"CREATE VIEW accounts AS FROM '{data_dir}/accounts.parquet'")

    con.execute(f"""
        CREATE VIEW features AS
        FROM read_parquet('{features_dir}/*/*.parquet', hive_partitioning = false)
    """)

    # Every processed transaction with its account IDs, and its score if it has one
    con.execute(f"""
        CREATE VIEW transactions AS
        SELECT
            t.transaction_id, t.timestamp, day(t.timestamp) AS day,
            t.sender, t.from_bank, f.account AS from_account,
            t.receiver, t.to_bank, r.account AS to_account,
            t.amount_paid, t.payment_currency, t.amount_received, t.receiving_currency,
            t.amount_in_usd, t.payment_format, t.is_laundering, {TYPOLOGY} AS typology,
            s.score, s.alert
        FROM read_parquet('{data_dir}/transactions/*/*.parquet', hive_partitioning = false) AS t
        JOIN accounts AS f ON t.sender = f.account_id
        JOIN accounts AS r ON t.receiver = r.account_id
        LEFT JOIN (SELECT transaction_id, score, alert FROM scores) AS s USING (transaction_id)
    """)

    return con


def model_card(models_dir: Path = MODELS_DIR) -> dict:
    """Read the model card written by the training notebook (threshold, capacity, headroom)."""
    return json.loads((models_dir / "model.json").read_text())


# ---------------------------------------------------------------------------------- Alert queue


def alert_queue(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """List the alerts of the test days, riskiest first.

    Each alert also counts its linked alerts: the other ones that share its sender or receiver.
    """
    return con.execute(f"""
        WITH alerts AS MATERIALIZED (
            FROM transactions WHERE alert AND day IN {TEST_DAYS}
        )
        SELECT a.*, (
            SELECT count(*)
            FROM alerts AS b
            WHERE b.transaction_id <> a.transaction_id
                AND (b.sender IN (a.sender, a.receiver) OR b.receiver IN (a.sender, a.receiver))
        ) AS linked_alerts
        FROM alerts AS a
        ORDER BY score DESC, transaction_id
    """).df()


def assign_desks(alerts: pd.DataFrame, desks: int = DESKS, limit: int = ALERTS_PER_DESK) -> pd.DataFrame:
    """Split each day's alerts between the desks, and keep alerts that share accounts together.

    Adds the `group` of each alert and its `desk`. The groups go out from the riskiest down, each
    to the desk with the fewest alerts. Desk 0 means that no desk has room, so the alert waits.
    The alerts must come riskiest first.
    """
    parts = []
    for _, day in alerts.groupby("day", sort=False):
        group = _linked_groups(day["sender"].tolist(), day["receiver"].tolist())

        load, desk = np.zeros(desks, dtype=int), {}
        for name, size in group.value_counts(sort=False).items():
            room = np.flatnonzero(load + size <= limit)
            chosen = room[np.argmin(load[room])] if len(room) else -1
            if len(room):
                load[chosen] += size

            desk[name] = int(chosen) + 1

        group.index = day.index
        parts.append(pd.DataFrame({"group": group, "desk": group.map(desk)}))

    return alerts.join(pd.concat(parts))


def _linked_groups(senders: list, receivers: list) -> pd.Series:
    """Number the groups of payments that share accounts, directly or through each other."""
    group: dict = {}

    def root(account):
        while group.setdefault(account, account) != account:
            account = group[account]

        return account

    for sender, receiver in zip(senders, receivers):
        group[root(sender)] = root(receiver)

    roots = pd.Series([root(sender) for sender in senders])
    return pd.Series(pd.factorize(roots)[0])  # Numbered by first appearance


class Fact(NamedTuple):
    """Something that stands out about an alert. `detail.CHECKS` has an icon and a question for each kind."""

    kind: str
    text: str


def case_facts(alert: pd.Series, sender_history: pd.DataFrame, receiver_history: pd.DataFrame) -> list[Fact]:
    """State in plain words what stands out about an alert, from the accounts' transactions.

    The histories come from `account_transactions`. Transfers of an account to itself are left out.
    """
    time = alert["timestamp"]
    sender = sender_history[sender_history["counterparty"] != alert["sender"]]
    receiver = receiver_history[receiver_history["counterparty"] != alert["receiver"]]

    earlier = sender[sender["timestamp"] < time]
    sent = earlier[earlier["direction"] == "Out"]
    received = earlier[earlier["direction"] == "In"]

    facts = []

    if alert["sender"] != alert["receiver"] and alert["receiver"] not in sent["counterparty"].to_numpy():
        returned = received[received["counterparty"] == alert["receiver"]]
        text = "This is the sender's first payment to this receiver"
        kind = "return payment" if len(returned) else "first payment"

        if len(returned):
            last = returned["timestamp"].iloc[-1]
            total = returned["amount_in_usd"].sum()
            text += f", but the receiver paid the sender before: ${total:,.0f} in total, "
            text += f"most recently on {last:%b} {last.day}"

        facts.append(Fact(kind, f"{text}."))

    source = _money_in(received[received["timestamp"] >= time - DAY], alert)
    if source:
        facts.append(Fact("money in", source))

    onward = _paid_within_a_day(receiver, time)["amount_in_usd"]
    if 0.5 <= onward.sum() / alert["amount_in_usd"] <= 1.5:  # A busy account sends far more, which says nothing
        parts = f" in {len(onward)} payments" if len(onward) > 1 else ""
        text = f"The receiver sent out a similar amount of ${onward.sum():,.0f}{parts} within the next 24 hours."
        facts.append(Fact("money out", text))

    usual = sent["amount_in_usd"].mean()
    if len(sent) >= 3 and alert["amount_in_usd"] >= 5 * usual:  # Fewer payments have no meaningful average
        text = f"The amount is {alert['amount_in_usd'] / usual:,.0f} times the sender's average payment."
        facts.append(Fact("large amount", text))

    for kind, history, direction, payments, verb in (
        ("sender alerts", sender, "Out", "of the sender's payments", "went to"),
        ("receiver alerts", receiver, "In", "payments to the receiver", "came from"),
    ):
        alerts = history[on_test_alert(history) & (history["direction"] == direction)]
        if len(alerts) > 1:
            others = alerts["counterparty"].nunique()
            where = f"they {verb} {others} accounts" if others > 1 else f"they all {verb} one account"
            text = f"{len(alerts)} {payments} on {TEST_PERIOD} raised alerts, and {where}."
            facts.append(Fact(kind if others > 1 else "repeated alerts", text))

    return facts


def _money_in(incoming: pd.DataFrame, alert: pd.Series) -> str | None:
    """Say where a payment's money may come from: one similar payment before it, or else several together.

    A sum far below or far above the amount explains nothing, so it is left out.
    """
    time, amount = alert["timestamp"], alert["amount_in_usd"]
    similar = incoming[incoming["amount_in_usd"].between(0.8 * amount, 1.25 * amount)]

    if len(similar):
        closest = similar.loc[(similar["amount_in_usd"] - amount).abs().idxmin()]
        gap = wording.duration(time - closest["timestamp"])
        received = f"${closest['amount_in_usd']:,.0f}"
        return f"The sender received a similar amount of {received} and made this payment {gap} later."

    total = incoming["amount_in_usd"].sum()
    if not 0.5 <= total / amount <= 1.5:
        return None

    gap = wording.duration(time - incoming["timestamp"].iloc[-1])
    if len(incoming) == 1:
        return f"The sender received ${total:,.0f} and made this payment {gap} later."

    return (
        f"The sender received ${total:,.0f} in {len(incoming)} payments within 24 hours, "
        f"and made this payment {gap} after the last one."
    )


def _paid_within_a_day(history: pd.DataFrame, time: pd.Timestamp) -> pd.DataFrame:
    """Return the payments that an account made in the 24 hours after a time."""
    after = history["timestamp"] - time
    return history[(history["direction"] == "Out") & (after > pd.Timedelta(0)) & (after <= DAY)]


def money_map(alert: pd.Series, sender_history: pd.DataFrame, receiver_history: pd.DataFrame, limit: int = 4) -> dict:
    """Collect the payments around an alert, in the order in which money moves.

    `payers` paid the sender, and `payees` were paid by the receiver, in the 24 hours before and
    after the alert. `other_payees` and `other_payers` share an alert with the sender and the
    receiver. `repeats` counts the other alerts between the same two accounts. Together they hold
    every linked alert, except an account's transfer to itself. An alerted payment back from the
    receiver to the sender shows on both ends. `left_out` sums up what the drawing has no place for,
    within 24 hours and without alerts: payments `between` the two accounts like this one, others that
    the sender `sent`, and others that the receiver `received`.
    """
    time, sender, receiver = alert["timestamp"], alert["sender"], alert["receiver"]
    linked_out = sender_history[on_test_alert(sender_history) & (sender_history["direction"] == "Out")]
    linked_in = receiver_history[on_test_alert(receiver_history) & (receiver_history["direction"] == "In")]

    money_in = sender_history[(sender_history["direction"] == "In") & (sender_history["counterparty"] != sender)]
    before = money_in["timestamp"].between(time - DAY, time, inclusive="left")

    money_out = receiver_history[
        (receiver_history["direction"] == "Out") & (receiver_history["counterparty"] != receiver)
    ]
    after = money_out.index.isin(_paid_within_a_day(money_out, time).index)

    def left_out(history: pd.DataFrame, direction: str, chosen: pd.Series) -> dict:
        near = (history["timestamp"] - time).abs() <= DAY
        itself = history["transaction_id"] == alert["transaction_id"]
        rest = history[(history["direction"] == direction) & chosen & near & ~on_test_alert(history) & ~itself]
        return {"payments": len(rest), "usd": float(rest["amount_in_usd"].sum())}

    both = [sender, receiver]
    same_pair = linked_out["counterparty"] == receiver
    apart = sender != receiver  # A transfer of an account to itself has no other side

    return {
        "payers": _side(money_in[before | on_test_alert(money_in)], limit),
        "other_payers": _side(linked_in[~linked_in["counterparty"].isin([sender, receiver]) & apart], limit),
        "other_payees": _side(linked_out[~linked_out["counterparty"].isin([sender, receiver]) & apart], limit),
        "payees": _side(money_out[after | on_test_alert(money_out)], limit),
        "repeats": max(int(same_pair.sum()) - 1, 0),
        "left_out": {
            "between": left_out(sender_history, "Out", sender_history["counterparty"] == receiver),
            "sent": left_out(sender_history, "Out", ~sender_history["counterparty"].isin(both)),
            "received": left_out(receiver_history, "In", ~receiver_history["counterparty"].isin(both)),
        },
    }


def _side(payments: pd.DataFrame, limit: int) -> dict:
    """Sum up payments by counterparty, the ones with alerts first, then the largest."""
    accounts = (
        payments
        .assign(alerted=on_test_alert(payments).astype(int))
        .groupby(["counterparty", "counterparty_bank", "counterparty_account"], as_index=False)
        .agg(payments=("transaction_id", "size"), usd=("amount_in_usd", "sum"), alerts=("alerted", "sum"))
        .sort_values(["alerts", "usd"], ascending=False)
    )

    rest = accounts.iloc[limit:]
    return {
        "accounts": accounts.head(limit).to_dict("records"),
        "rest": {"accounts": len(rest), "usd": float(rest["usd"].sum()), "alerts": int(rest["alerts"].sum())},
    }


def on_test_alert(transactions: pd.DataFrame) -> pd.Series:
    """Tell which transactions raised an alert on the test days, as in the alert queue."""
    return transactions["alert"].astype("boolean").fillna(False) & transactions["day"].isin(TEST_DAYS)


def explanation(con: duckdb.DuckDBPyConnection, transaction_id: int) -> pd.DataFrame:
    """Return an alert's feature contributions with the feature values, largest first."""
    contributions = con.execute("FROM explanations WHERE transaction_id = ?", [transaction_id]).df()
    names = [column for column in contributions.columns if column != "transaction_id"]
    values = con.execute(f"SELECT {', '.join(names)} FROM features WHERE transaction_id = ?", [transaction_id]).df()

    table = pd.DataFrame({
        "feature": names,
        "value": values.iloc[0].to_numpy(),
        "contribution": contributions.iloc[0][names].to_numpy(dtype=float),
    })

    return describe(table)


def describe(contributions: pd.DataFrame) -> pd.DataFrame:
    """Add plain-language labels and values to contributions, and sort them by size.

    Works for both the stored explanations and the `contributions` list of `POST /explain`.
    """
    features = contributions["feature"]
    labels = features.map(FEATURE_LABELS).fillna(features)
    shown = [format_value(f, v) for f, v in zip(features, contributions["value"])]
    table = contributions.assign(label=labels, shown=shown)

    if 0 in table.loc[features == "sender_sent", "value"].tolist():  # The ratio is then only a fill value
        table.loc[features == "amount_to_sender_mean", "shown"] = "No earlier payment"

    order = table["contribution"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


def format_value(feature: str, value) -> str:
    """Show a feature value the way an analyst would read it."""
    if isinstance(value, str):
        return value
    if feature == "log_amount":
        return f"${10**value:,.0f}"
    if feature in ("cross_currency", "cross_bank", "self_transfer"):
        return "Yes" if value else "No"
    if feature == "hour":
        return f"{int(value):02d}:00"
    if feature == "amount_to_sender_mean":
        return f"{value:.1f}x"
    if feature == "sender_usd_received_24h":
        return f"${value:,.0f}"
    if feature.endswith("_age_hours"):
        return f"{value:,.1f}"
    return f"{value:,.0f}"


# ------------------------------------------------------------------------------------- Accounts


def account_transactions(con: duckdb.DuckDBPyConnection, account: int) -> pd.DataFrame:
    """Return every transaction an account sent or received, oldest first.

    `direction` is "Out" for payments the account made and "In" for payments it received, and
    `counterparty` is the account on the other side, also given by its bank and its ID.
    """
    return con.execute(
        """
        SELECT
            *,
            CASE WHEN sender = $account THEN 'Out' ELSE 'In' END AS direction,
            CASE WHEN sender = $account THEN receiver ELSE sender END AS counterparty,
            CASE WHEN sender = $account THEN to_bank ELSE from_bank END AS counterparty_bank,
            CASE WHEN sender = $account THEN to_account ELSE from_account END AS counterparty_account
        FROM transactions
        WHERE sender = $account OR receiver = $account
        ORDER BY timestamp, transaction_id
        """,
        {"account": account},
    ).df()


def counterparties(transactions: pd.DataFrame, account: int, limit: int = 8) -> dict:
    """Sum up the accounts that paid an account ("In") and that it paid ("Out").

    Each side lists its `limit` most suspicious accounts, those with alerts on the test days first,
    then the largest, and sums up the rest.
    """
    others = transactions[transactions["counterparty"] != account]
    return {direction: _side(others[others["direction"] == direction], limit) for direction in ("In", "Out")}


def daily_activity(transactions: pd.DataFrame, account: int) -> pd.DataFrame:
    """Count the payments that an account received and made on each day of Sep 1-10, with their USD and alerts.

    Transfers of the account to itself are not payments here, but their alerts count.
    """
    others = transactions[transactions["counterparty"] != account]
    days = range(1, max(TEST_DAYS) + 1)
    sides = others.groupby(["day", "direction"])["amount_in_usd"].agg(["size", "sum"]).unstack(fill_value=0)

    activity = pd.DataFrame(index=days)
    for side in ("In", "Out"):
        for name, column in (("size", side), ("sum", f"{side} USD")):
            activity[column] = sides[name, side].reindex(days, fill_value=0) if (name, side) in sides else 0

    alerts = transactions[on_test_alert(transactions)].groupby("day").size()
    return activity.assign(alerts=alerts.reindex(days, fill_value=0))


# ------------------------------------------------------------------------------------- Capacity


def alerts_by_hour(alerts: pd.DataFrame) -> pd.DataFrame:
    """Count the alerts of each hour of the day, with one column per day."""
    hours = alerts.groupby([alerts["timestamp"].dt.hour, "day"]).size().unstack(fill_value=0)
    return hours.reindex(range(24), fill_value=0)


def scores_by_day(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return the day, score, and label of every scored transaction (validation and test)."""
    return con.execute("SELECT day(timestamp) AS day, score, is_laundering FROM scores").df()


def fit_thresholds(scores: np.ndarray, budgets, headroom: float) -> np.ndarray:
    """Fit one alert threshold per daily budget, with the rule of the training notebook.

    The threshold is the lowest score at which the day stays within the budget minus the
    headroom. When even the top score alone breaks a tiny budget, the top score is used.
    """
    values, counts = np.unique(scores, return_counts=True)
    values, alerts = values[::-1], np.cumsum(counts[::-1])  # Alerts at each score, highest first

    allowed = np.asarray(budgets, dtype=float) * (1 - headroom)
    last = np.searchsorted(alerts, allowed, side="right") - 1
    return values[np.maximum(last, 0)]


def capacity(scores: pd.DataFrame, budgets, headroom: float) -> pd.DataFrame:
    """Fit a threshold per budget on the validation day and measure it on the test days.

    Returns the threshold, each test day's alerts, the laundering found, recall, and precision.
    """
    budgets = np.asarray(budgets)
    validation = scores.loc[scores["day"] == VALIDATION_DAY, "score"].to_numpy()
    thresholds = fit_thresholds(validation, budgets, headroom)

    daily_alerts = []
    for day in TEST_DAYS:
        ranked = np.sort(scores.loc[scores["day"] == day, "score"].to_numpy())
        daily_alerts.append(len(ranked) - np.searchsorted(ranked, thresholds, side="left"))

    daily_alerts = np.array(daily_alerts)

    test = scores[scores["day"].isin(TEST_DAYS)]
    laundering = np.sort(test.loc[test["is_laundering"], "score"].to_numpy())
    found = len(laundering) - np.searchsorted(laundering, thresholds, side="left")
    alerts = daily_alerts.sum(axis=0)

    return pd.DataFrame({
        "budget": budgets,
        "threshold": thresholds,
        "alerts_per_day": alerts / len(TEST_DAYS),
        "daily_alerts": list(daily_alerts.T),
        "found": found,
        "laundering": len(laundering),
        "recall": found / len(laundering),
        "precision": found / np.maximum(alerts, 1),
    })


def typology_recall(con: duckdb.DuckDBPyConnection, threshold: float) -> pd.DataFrame:
    """Laundering found and missed by typology, on the test days, least missed first.

    Laundering outside the dataset's patterns file is its own group, "Untyped".
    """
    return con.execute(
        f"""
        SELECT
            {TYPOLOGY} AS typology,
            count(*) AS laundering,
            count(*) FILTER (WHERE score >= $threshold) AS found,
            laundering - found AS missed,
            found / laundering AS recall
        FROM scores
        WHERE is_laundering AND day(timestamp) IN {TEST_DAYS}
        GROUP BY ALL
        ORDER BY missed, typology
        """,
        {"threshold": threshold},
    ).df()
