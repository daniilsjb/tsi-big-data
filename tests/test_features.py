from datetime import datetime, timedelta
import pickle

import duckdb
import numpy as np
import pandas as pd

import pytest

from aml.features import (
    AccountState,
    Transaction,
    batch_features,
    build_state,
    replay,
    to_cents,
    transactions,
)

START = datetime(2022, 9, 1)


def payment(minute: int, sender: str, receiver: str, amount: float = 100.0) -> Transaction:
    """A same-currency ACH payment between two banks, at a minute after the start."""
    return Transaction(
        timestamp=START + timedelta(minutes=minute),
        sender=sender,
        receiver=receiver,
        from_bank="001",
        to_bank="002",
        amount_in_usd=amount,
        payment_currency="US Dollar",
        receiving_currency="US Dollar",
        payment_format="ACH",
    )


def test_transactions_in_the_same_minute_do_not_see_each_other():
    state = AccountState()
    state.observe(payment(0, "a", "b"))
    second = state.observe(payment(0, "a", "b"))

    assert second["pair_count"] == 0
    assert second["sender_sent"] == 0
    assert second["receiver_senders"] == 0


def test_a_later_minute_sees_the_whole_earlier_minute():
    state = AccountState()
    state.observe(payment(0, "a", "b", 100.0))
    state.observe(payment(0, "a", "b", 300.0))
    later = state.observe(payment(5, "a", "b", 400.0))

    assert later["pair_count"] == 2
    assert later["sender_sent"] == 2
    assert later["sender_receivers"] == 1  # One distinct receiver
    assert later["receiver_received"] == 2
    assert later["receiver_senders"] == 1
    assert later["amount_to_sender_mean"] == pytest.approx(2.0)  # 400 against a mean of 200
    assert later["sender_age_hours"] == pytest.approx(5 / 60)


def test_the_window_holds_exactly_the_last_24_hours():
    state = AccountState()
    state.observe(payment(0, "a", "b"))

    at_24_hours = state.features(payment(24 * 60, "a", "c"))
    after_24_hours = state.features(payment(24 * 60 + 1, "a", "c"))

    assert at_24_hours["sender_sent_24h"] == 1
    assert after_24_hours["sender_sent_24h"] == 0
    assert after_24_hours["sender_sent"] == 1  # Still in the full history


def test_money_received_counts_for_the_next_payment_of_the_receiver():
    state = AccountState()
    state.observe(payment(0, "a", "b", 250.0))
    forward = state.observe(payment(1, "b", "c", 240.0))

    assert forward["sender_usd_received_24h"] == pytest.approx(250.0)
    assert forward["sender_senders"] == 1


def test_self_transfers_are_not_counterparties():
    state = AccountState()
    state.observe(payment(0, "a", "a"))
    repeat = state.observe(payment(1, "a", "a"))
    other = state.observe(payment(2, "a", "b"))

    assert repeat["pair_count"] == 1
    assert repeat["self_transfer"]
    assert other["sender_sent"] == 0
    assert other["sender_age_hours"] == 0.0  # No history without counterparties
    assert other["amount_to_sender_mean"] == 1.0


def test_a_preview_gives_the_features_without_changing_the_state():
    state = AccountState()
    state.observe(payment(0, "a", "b", 100.0))
    state.observe(payment(0, "c", "a", 50.0))
    state.observe(payment(0, "d", "e", 70.0))

    later = payment(30 * 60, "a", "b", 300.0)  # Past the 24-hour window of the first minute
    before = pickle.dumps(state)

    preview = state.preview(later)

    assert pickle.dumps(state) == before
    assert preview == state.features(later)


def test_transactions_out_of_time_order_are_rejected():
    state = AccountState()
    state.observe(payment(10, "a", "b"))

    with pytest.raises(ValueError, match="time order"):
        state.observe(payment(9, "a", "b"))


def test_amounts_round_to_cents_as_in_duckdb():
    amounts = [35.385, 0.125, 2.675, 1.005, 1e-6]
    expected = duckdb.execute("SELECT CAST(unnest(?) AS DECIMAL(18, 2))", [amounts]).fetchall()

    assert [to_cents(amount) for amount in amounts] == [int(row[0] * 100) for row in expected]


def random_transactions(n: int, accounts: int) -> pd.DataFrame:
    """A random stream over a few days, with repeats, shared minutes, and self-transfers."""
    rng = np.random.default_rng(0)
    minutes = np.sort(rng.integers(0, 3 * 24 * 60, n))
    senders = rng.integers(0, accounts, n)
    receivers = np.where(rng.random(n) < 0.1, senders, rng.integers(0, accounts, n))
    currencies = rng.choice(["US Dollar", "Euro"], n)

    return pd.DataFrame({
        "transaction_id": np.arange(1, n + 1),
        "timestamp": pd.Timestamp(START) + pd.to_timedelta(minutes // 5 * 5, unit="min"),
        "sender": senders,
        "receiver": receivers,
        "from_bank": rng.choice(["001", "002"], n),
        "to_bank": rng.choice(["001", "002"], n),
        "amount_in_usd": np.round(rng.lognormal(6, 2, n), 6),
        "payment_currency": currencies,
        "receiving_currency": currencies,
        "payment_format": rng.choice(["ACH", "Cheque", "Wire"], n),
    })


def test_online_features_match_the_batch_features():
    rows = random_transactions(3000, accounts=40)
    con = duckdb.connect()
    con.register("rows", rows)

    batch = batch_features(con, "rows").loc[rows["transaction_id"]].reset_index(drop=True)
    online = replay(rows, AccountState()).reset_index(drop=True)

    pd.testing.assert_frame_equal(online, batch, check_dtype=False, check_exact=True)


def test_pseudonyms_change_no_feature():
    rows = random_transactions(3000, accounts=40)
    pseudonyms = np.random.default_rng(1).permutation(40) + 1000
    hidden = rows.assign(sender=pseudonyms[rows["sender"]], receiver=pseudonyms[rows["receiver"]])

    features = replay(rows, AccountState())
    hidden_features = replay(hidden, AccountState())

    pd.testing.assert_frame_equal(hidden_features, features, check_exact=True)


def test_a_saved_state_continues_the_stream_exactly():
    rows = random_transactions(3000, accounts=40)
    split = 2001  # Inside a minute: the saved state must not show it to the rest of that minute
    assert rows["timestamp"].iloc[split - 1] == rows["timestamp"].iloc[split]

    saved = pickle.loads(pickle.dumps(build_state(rows.iloc[:split])))
    continued = replay(rows.iloc[split:], saved)
    full = replay(rows, AccountState()).iloc[split:]

    pd.testing.assert_frame_equal(continued, full, check_dtype=False, check_exact=True)


def test_a_preview_matches_the_real_update_on_a_random_stream():
    state = AccountState()
    for tx in transactions(random_transactions(3000, accounts=40)):
        assert state.preview(tx) == state.observe(tx)
