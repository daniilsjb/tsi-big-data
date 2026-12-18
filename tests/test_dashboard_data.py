"""Tests of the dashboard's data layer, on a small database and on made-up tables."""

from datetime import datetime

import numpy as np
import pandas as pd

import pytest

from aml.dashboard import data


def transaction(tid, day, sender, receiver, usd, laundering=False, typology=None):
    """One row of the processed transactions, paid in USD by ACH."""
    return {
        "transaction_id": tid,
        "timestamp": datetime(2022, 9, day, 12, tid % 60),
        "sender": sender,
        "receiver": receiver,
        "from_bank": f"{sender:03d}",
        "to_bank": f"{receiver:03d}",
        "amount_paid": usd,
        "payment_currency": "US Dollar",
        "amount_in_usd": usd,
        "amount_received": usd,
        "receiving_currency": "US Dollar",
        "payment_format": "ACH",
        "is_laundering": laundering,
        "typology": typology,
    }


# Account 1 pays 2 and 3 on the test days, and 4 pays 1; only 1's payments to 2 are laundering
TRANSACTIONS = pd.DataFrame([
    transaction(1, 8, 4, 1, 50.0),
    transaction(2, 8, 1, 2, 900.0, True, "FAN-OUT"),
    transaction(3, 9, 1, 2, 1000.0, True, "FAN-OUT"),
    transaction(4, 9, 1, 3, 20.0),
    transaction(5, 10, 4, 1, 300.0, True),
    transaction(6, 10, 1, 2, 700.0),
])
SCORES = {1: 0.1, 2: 0.9, 3: 0.8, 4: 0.6, 5: 0.3, 6: 0.7}
THRESHOLD = 0.5


@pytest.fixture
def con(tmp_path):
    """A database over small Parquet files laid out like the real ones."""
    data_dir, scores_dir, features_dir = tmp_path / "data", tmp_path / "scores", tmp_path / "f"
    for day, rows in TRANSACTIONS.groupby(TRANSACTIONS["timestamp"].dt.day):
        (data_dir / "transactions" / f"day=2022-09-{day:02d}").mkdir(parents=True)
        rows.to_parquet(data_dir / "transactions" / f"day=2022-09-{day:02d}" / "part-0.parquet")

    accounts = pd.DataFrame({"account_id": [1, 2, 3, 4], "bank": ["001", "002", "003", "004"]})
    accounts["account"] = ["80000A", "80000B", "80000C", "80000D"]
    accounts.to_parquet(data_dir / "accounts.parquet")

    scores_dir.mkdir()
    scores = TRANSACTIONS[["transaction_id", "timestamp", "sender", "receiver"]].assign(
        is_laundering=TRANSACTIONS["is_laundering"],
        typology=TRANSACTIONS["typology"],
        score=TRANSACTIONS["transaction_id"].map(SCORES),
    )
    scores["alert"] = scores["score"] >= THRESHOLD
    scores.to_parquet(scores_dir / "scores.parquet")

    pd.DataFrame({
        "payment_format": [0.5],
        "log_amount": [2.0],
        "cross_bank": [-0.1],
        "transaction_id": [3],
    }).to_parquet(scores_dir / "explanations.parquet")

    (features_dir / "day=2022-09-09").mkdir(parents=True)
    features = pd.DataFrame({
        "transaction_id": [3, 4],
        "payment_format": "ACH",
        "log_amount": [3.0, 1.3],
    })
    features.assign(cross_bank=True).to_parquet(features_dir / "day=2022-09-09" / "data_0.parquet")

    return data.connect(scores_dir, data_dir, features_dir)


def test_alert_queue_lists_test_day_alerts_riskiest_first(con):
    queue = data.alert_queue(con)

    assert queue["transaction_id"].tolist() == [3, 6, 4]  # Day 8's alert is not a test day
    assert queue["linked_alerts"].tolist() == [2, 2, 2]  # All three share account 1
    assert queue.loc[0, ["from_bank", "from_account", "to_account"]].tolist() == [
        "001",
        "80000A",
        "80000B",
    ]
    assert queue.loc[0, "typology"] == "Fan-out"


def test_case_facts_tell_the_story_of_an_alert(con):
    histories = {account: data.account_transactions(con, account) for account in (1, 2, 3)}
    queue = data.alert_queue(con).set_index("transaction_id", drop=False)

    to_a_known_account = data.case_facts(queue.loc[3], histories[1], histories[2])
    to_a_new_account = data.case_facts(queue.loc[4], histories[1], histories[3])

    assert [fact.kind for fact in to_a_known_account] == ["sender alerts", "repeated alerts"]

    assert [fact.text for fact in to_a_known_account] == [
        "3 of the sender's payments on Sep 9-10 raised alerts, and they went to 2 accounts.",
        "2 payments to the receiver on Sep 9-10 raised alerts, and they all came from one account.",
    ]
    assert to_a_new_account[0].text == "This is the sender's first payment to this receiver."


def test_case_facts_mention_money_that_went_the_other_way(con):
    alert = pd.Series({
        "sender": 1,
        "receiver": 4,
        "timestamp": pd.Timestamp("2022-09-10 23:00"),
        "amount_in_usd": 5000.0,
    })

    facts = [
        fact.text
        for fact in data.case_facts(alert, data.account_transactions(con, 1), data.account_transactions(con, 4))
    ]

    assert facts[0].endswith("but the receiver paid the sender before: $350 in total, most recently on Sep 10.")
    assert "The amount is 8 times the sender's average payment." in facts  # 5,000 against a mean of 655
    assert (
        data.case_facts(alert, data.account_transactions(con, 1), data.account_transactions(con, 4))[0].kind
        == "return payment"
    )  # It has its own question


def test_case_facts_compare_only_with_an_average_of_several_payments():
    time = pd.Timestamp("2022-09-10 12:00")
    alert = pd.Series({"sender": 1, "receiver": 2, "timestamp": time, "amount_in_usd": 9000.0})
    row = {"day": 5, "counterparty": 2, "direction": "Out", "alert": False, "amount_in_usd": 100.0}
    sender = pd.DataFrame([{**row, "timestamp": pd.Timestamp("2022-09-05")}] * 3)

    def kinds(history):
        return [fact.kind for fact in data.case_facts(alert, history, sender.iloc[:0])]

    assert kinds(sender) == ["large amount"]
    assert kinds(sender.head(2)) == []


@pytest.mark.parametrize(("sent", "told"), [(4500.0, True), (90_000.0, False)])
def test_case_facts_tell_only_of_similar_amounts_that_leave_the_receiver(sent, told):
    time = pd.Timestamp("2022-09-09 12:00")
    alert = pd.Series({"sender": 1, "receiver": 2, "timestamp": time, "amount_in_usd": 5000.0})
    row = {"timestamp": time + pd.Timedelta(hours=3), "day": 9, "counterparty": 3, "direction": "Out", "alert": False}
    receiver = pd.DataFrame([{**row, "amount_in_usd": sent}])

    facts = [fact.text for fact in data.case_facts(alert, receiver.iloc[:0], receiver)]

    assert ("The receiver sent out a similar amount of $4,500 within the next 24 hours." in facts) is told


@pytest.mark.parametrize(
    ("payments", "text"),
    [
        ([(180, 5000), (44, 1000)], "a similar amount of $1,000 and made this payment 44 minutes later."),
        ([(44, 500)], "The sender received $500 and made this payment 44 minutes later."),
        ([(44, 3000)], None),  # A busy account receives far more, which says nothing
        ([(1200, 600), (180, 500)], "$1,100 in 2 payments within 24 hours, and made this payment 3 hours after"),
        ([(44, 35)], None),  # It explains nothing about a payment of $900
    ],
)
def test_case_facts_tell_where_the_money_may_come_from(payments, text):
    time = pd.Timestamp("2022-09-10 12:00")
    alert = pd.Series({"sender": 1, "receiver": 2, "timestamp": time, "amount_in_usd": 900.0})
    row = {"day": 10, "counterparty": 3, "direction": "In", "alert": False}
    sender = pd.DataFrame([
        {**row, "timestamp": time - pd.Timedelta(minutes=gap), "amount_in_usd": float(usd)} for gap, usd in payments
    ])

    found = [fact.text for fact in data.case_facts(alert, sender, sender.iloc[:0]) if fact.kind == "money in"]

    assert len(found) == (0 if text is None else 1)
    assert text is None or text in found[0]


def test_explanation_sorts_contributions_by_size_with_readable_values(con):
    explanation = data.explanation(con, 3)

    assert explanation["feature"].tolist() == ["log_amount", "payment_format", "cross_bank"]
    assert explanation["shown"].tolist() == ["$1,000", "ACH", "Yes"]
    assert explanation["label"].iloc[0] == "Amount in USD"


def test_describe_accepts_the_contributions_of_the_api():
    contributions = [
        {"feature": "hour", "value": 7, "contribution": -0.2},
        {"feature": "self_transfer", "value": False, "contribution": 0.4},
    ]

    described = data.describe(pd.DataFrame(contributions))

    assert described[["label", "shown"]].values.tolist() == [
        ["Self-transfer", "No"],
        ["Hour of the day", "07:00"],
    ]


def test_describe_hides_a_ratio_to_payments_that_do_not_exist():
    contributions = pd.DataFrame({
        "feature": ["amount_to_sender_mean", "sender_sent"],
        "value": [1.0, 0.0],
        "contribution": [0.2, 0.1],
    })

    assert data.describe(contributions)["shown"].tolist() == ["No earlier payment", "0"]
    assert data.describe(contributions.assign(value=[1.0, 3.0]))["shown"].tolist() == ["1.0x", "3"]


@pytest.mark.parametrize(
    ("feature", "value", "shown"),
    [
        ("log_amount", 4.0, "$10,000"),
        ("amount_to_sender_mean", 2.345, "2.3x"),
        ("sender_usd_received_24h", 1234.5, "$1,234"),
        ("receiver_age_hours", 0.5, "0.5"),
        ("pair_count", 12.0, "12"),
        ("payment_currency", "Euro", "Euro"),
    ],
)
def test_format_value_reads_like_an_analyst_would(feature, value, shown):
    assert data.format_value(feature, value) == shown


def test_account_transactions_cover_both_directions(con):
    transactions = data.account_transactions(con, 1)

    assert transactions["transaction_id"].tolist() == [1, 2, 3, 4, 5, 6]
    assert transactions["direction"].tolist() == ["In", "Out", "Out", "Out", "In", "Out"]
    assert transactions[["counterparty_bank", "counterparty_account"]].iloc[0].tolist() == ["004", "80000D"]


def test_counterparties_list_the_most_suspicious_accounts_first(con):
    sides = data.counterparties(data.account_transactions(con, 1), 1, limit=1)

    [payer], [payee] = sides["In"]["accounts"], sides["Out"]["accounts"]
    assert (payer["counterparty"], payer["payments"], payer["usd"]) == (4, 2, 350.0)
    assert (payee["counterparty"], payee["alerts"]) == (2, 2)  # Day 8's alert to 2 is not a test day
    assert sides["Out"]["rest"] == {"accounts": 1, "usd": 20.0, "alerts": 1}


def test_daily_activity_counts_both_directions_and_every_day(con):
    activity = data.daily_activity(data.account_transactions(con, 1), 1)

    assert activity.index.tolist() == list(range(1, 11))
    assert activity.loc[9, ["In", "Out", "Out USD", "alerts"]].tolist() == [0, 2, 1020.0, 2]
    assert activity.loc[10, ["In", "In USD", "Out", "alerts"]].tolist() == [1, 300.0, 1, 1]


def test_money_map_holds_every_linked_alert(con):
    queue = data.alert_queue(con).set_index("transaction_id", drop=False)
    histories = {account: data.account_transactions(con, account) for account in (1, 2)}

    flow = data.money_map(queue.loc[3], histories[1], histories[2])  # 1 pays 2, as alert 6 does

    assert flow["repeats"] == 1
    assert [entry["counterparty"] for entry in flow["other_payees"]["accounts"]] == [3]  # Alert 4
    assert [entry["counterparty"] for entry in flow["payers"]["accounts"]] == []  # 4 paid over 24 hours before


def test_daily_activity_counts_the_alert_of_a_transfer_to_itself():
    itself = {"counterparty": 1, "direction": "Out", "amount_in_usd": 50.0, "day": 9, "alert": True}

    activity = data.daily_activity(pd.DataFrame([itself]), 1)

    assert activity.loc[9, ["Out", "alerts"]].tolist() == [0, 1]


def payment(direction, counterparty, hours, usd=100.0, alert=False):
    """A payment of an account, some hours after the alert at noon of Sep 9."""
    time = pd.Timestamp("2022-09-09 12:00") + pd.Timedelta(hours=hours)
    return {
        "transaction_id": hash((direction, counterparty, hours)),
        "timestamp": time,
        "day": time.day,
        "direction": direction,
        "counterparty": counterparty,
        "counterparty_bank": f"{counterparty:03d}",
        "counterparty_account": f"80000{counterparty}",
        "amount_in_usd": usd,
        "alert": alert,
    }


def made_up_alert(tid=0):
    """An alert at noon of Sep 9, from account 1 to account 2."""
    time = pd.Timestamp("2022-09-09 12:00")
    return pd.Series({"transaction_id": tid, "sender": 1, "receiver": 2, "timestamp": time})


def test_money_map_holds_the_payments_of_a_day_before_and_after_the_alert():
    alert = made_up_alert()
    sender = pd.DataFrame([payment("In", 3, -23), payment("In", 4, -25), payment("In", 5, 1), payment("Out", 2, 0)])
    receiver = pd.DataFrame([payment("In", 1, 0), payment("Out", 6, 23), payment("Out", 7, 25), payment("Out", 8, -1)])

    flow = data.money_map(alert, sender, receiver)

    assert [entry["counterparty"] for entry in flow["payers"]["accounts"]] == [3]
    assert [entry["counterparty"] for entry in flow["payees"]["accounts"]] == [6]


def test_money_map_counts_the_payments_that_it_does_not_draw():
    itself = payment("Out", 2, 0)
    alert = made_up_alert(itself["transaction_id"])
    again = payment("Out", 2, 1, 900.0)  # Between the same two accounts, but without an alert
    sender = pd.DataFrame([itself, again, payment("Out", 3, 2), payment("Out", 4, 30)])
    receiver = pd.DataFrame([payment("In", 1, 0), payment("In", 5, 1, 70.0), payment("In", 6, -1, 30.0, alert=True)])

    left_out = data.money_map(alert, sender, receiver)["left_out"]

    assert left_out == {
        "between": {"payments": 1, "usd": 900.0},
        "sent": {"payments": 1, "usd": 100.0},
        "received": {"payments": 1, "usd": 70.0},
    }


def payments_between(*pairs, day=9):
    """Alerts of a day between pairs of accounts, riskiest first."""
    return pd.DataFrame([{"day": day, "sender": sender, "receiver": receiver} for sender, receiver in pairs])


def test_assign_desks_keeps_linked_alerts_together_and_shares_the_work():
    alerts = payments_between((1, 2), (3, 4), (2, 5), (6, 7), (8, 9), (10, 11))

    assigned = data.assign_desks(alerts, desks=2, limit=3)

    assert assigned["group"].tolist() == [0, 1, 0, 2, 3, 4]  # 1-2 and 2-5 share account 2
    assert assigned["desk"].tolist() == [1, 2, 1, 2, 1, 2]


def test_assign_desks_leaves_the_least_risky_alerts_over_capacity_waiting():
    assigned = data.assign_desks(payments_between((1, 2), (3, 4), (5, 6)), desks=1, limit=2)

    assert assigned["desk"].tolist() == [1, 1, 0]


def test_assign_desks_splits_each_day_on_its_own():
    both = pd.concat([payments_between((1, 2)), payments_between((1, 2), day=10)], ignore_index=True)

    assert data.assign_desks(both, desks=1, limit=1)["desk"].tolist() == [1, 1]


def test_fit_thresholds_follows_the_rule_of_the_notebook():
    scores = np.random.default_rng(0).integers(0, 200, 5000) / 200  # Many ties
    budgets = [100, 1000, 4000]

    def notebook_rule(budget):
        alerts_at = pd.Series(scores).value_counts().sort_index(ascending=False).cumsum()
        return alerts_at[alerts_at <= budget * 0.9].index.min()

    expected = [notebook_rule(budget) for budget in budgets]

    assert data.fit_thresholds(scores, budgets, 0.1).tolist() == expected
    assert data.fit_thresholds(scores, [1], 0.1).tolist() == [scores.max()]  # Too small a budget


def test_capacity_fits_on_the_validation_day_and_measures_the_test_days(con):
    scores = data.scores_by_day(con)
    [result] = data.capacity(scores, [2], headroom=0.5).to_dict("records")

    # Day 8 allows one alert, so the threshold is its top score, 0.9, which no test score reaches
    assert result["threshold"] == 0.9
    assert result["recall"] == 0

    [result] = data.capacity(scores, [4], headroom=0.5).to_dict("records")
    assert result["threshold"] == 0.1  # Both of day 8's scores fit in two alerts
    assert result["alerts_per_day"] == 2  # All four test scores
    assert result["daily_alerts"].tolist() == [2, 2]
    assert (result["found"], result["laundering"]) == (2, 2)
    assert result["recall"] == 1
    assert result["precision"] == 0.5


def test_typology_recall_names_untyped_laundering(con):
    table = data.typology_recall(con, THRESHOLD)

    assert table.to_dict("list") == {
        "typology": ["Fan-out", "Untyped"],  # Least missed first
        "laundering": [1, 1],
        "found": [1, 0],
        "missed": [0, 1],
        "recall": [1.0, 0.0],
    }
