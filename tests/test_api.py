from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from fastapi.testclient import TestClient

import pytest

from aml.api.main import app
from aml.features import CATEGORIES, INPUTS, NUMBERS, AccountState
from aml.modeling.predict import RawTransaction, Scorer
from aml.modeling.train import build_pipeline

TRANSACTION = {
    "timestamp": "2022-09-09T12:00:00",
    "from_bank": "021174",
    "from_account": "800737690",
    "to_bank": "012",
    "to_account": "80011F990",
    "amount_paid": 12000.0,
    "payment_currency": "US Dollar",
    "amount_received": 12000.0,
    "receiving_currency": "US Dollar",
    "payment_format": "ACH",
}


def small_pipeline() -> Pipeline:
    """A pipeline of the same shape as the real one, trained on random features."""
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.random((500, len(NUMBERS))), columns=NUMBERS)
    rows["payment_format"] = rng.choice(["ACH", "Cheque", "Wire"], 500)
    rows["payment_currency"] = rng.choice(["US Dollar", "Euro"], 500)
    rows["receiving_currency"] = rows["payment_currency"]

    labels = rows["log_amount"] + rng.normal(0, 0.1, 500) > 0.7

    pipeline = build_pipeline(n_estimators=20, min_child_samples=5)
    return pipeline.fit(rows[INPUTS], labels, model__categorical_feature=CATEGORIES)


@pytest.fixture
def client():
    rates = {"US Dollar": 1.0, "Euro": 1.17, "Yen": 0.0095}
    app.state.scorer = Scorer(small_pipeline(), {"threshold": 0.5}, rates, AccountState())
    return TestClient(app)  # Without the lifespan, which would load the real model


def test_health_reports_the_threshold(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["threshold"] == 0.5


def test_a_valid_transaction_gets_a_score(client):
    response = client.post("/score", json=TRANSACTION)

    assert response.status_code == 200

    body = response.json()
    assert 0 <= body["score"] <= 1
    assert body["alert"] == (body["score"] >= 0.5)


@pytest.mark.parametrize(
    "change",
    [
        {"payment_currency": "Doubloon"},
        {"amount_paid": -5.0},
        {"amount_paid": 1e305},  # Above the bound of 1e13
        {"amount_paid": 1e-322, "payment_currency": "Yen"},  # Zero in USD
        {"timestamp": "2022-09-09T12:00:00Z"},  # The data has no time zones
        {"from_bank": "bank-1"},
        {"payment_format": "Barter"},
        {"unexpected": "field"},
    ],
)
def test_invalid_transactions_are_rejected(client, change):
    response = client.post("/score", json={**TRANSACTION, **change})

    assert response.status_code == 422


def test_transactions_out_of_time_order_are_a_conflict(client):
    client.post("/score", json=TRANSACTION)
    response = client.post("/score", json={**TRANSACTION, "timestamp": "2022-09-09T11:00:00"})

    assert response.status_code == 409


def test_a_transaction_far_after_the_clock_is_a_conflict(client):
    client.post("/score", json=TRANSACTION)
    response = client.post("/score", json={**TRANSACTION, "timestamp": "2999-01-01T00:00:00"})

    assert response.status_code == 409
    assert client.get("/health").json()["clock"] == TRANSACTION["timestamp"]


def test_a_batch_out_of_time_order_records_nothing(client):
    later = {**TRANSACTION, "timestamp": "2022-09-09T12:05:00"}
    response = client.post("/score/batch", json={"transactions": [TRANSACTION, later, TRANSACTION]})

    assert response.status_code == 409
    assert app.state.scorer.state.minute is None
    assert app.state.scorer.state.pending == []


def test_a_batch_gets_one_result_per_transaction(client):
    later = {**TRANSACTION, "timestamp": "2022-09-09T12:05:00", "payment_currency": "Euro"}
    response = client.post("/score/batch", json={"transactions": [TRANSACTION, later]})

    assert response.status_code == 200
    assert len(response.json()["results"]) == 2


def test_explaining_a_later_transaction_changes_nothing(client):
    client.post("/score", json=TRANSACTION)
    response = client.post("/explain", json={**TRANSACTION, "timestamp": "2022-09-10T13:00:00"})

    assert response.status_code == 200
    assert len(response.json()["contributions"]) == len(INPUTS)
    assert client.get("/health").json()["clock"] == TRANSACTION["timestamp"]
    assert client.post("/score", json=TRANSACTION).status_code == 200  # Same minute, still open


def test_amounts_are_converted_to_usd_and_new_accounts_numbered():
    scorer = Scorer(small_pipeline(), {"threshold": 0.5}, {"Euro": 1.17}, AccountState(), {})

    raw = RawTransaction(
        timestamp=datetime(2022, 9, 9, 12),
        from_bank="001",
        from_account="A",
        to_bank="002",
        to_account="B",
        amount_paid=100.0,
        payment_currency="Euro",
        amount_received=100.0,
        receiving_currency="Euro",
        payment_format="ACH",
    )

    first, again = scorer.to_transaction(raw), scorer.to_transaction(raw)

    assert first.amount_in_usd == pytest.approx(117.0)
    assert (first.sender, first.receiver) == (1, 2)
    assert (again.sender, again.receiver) == (1, 2)  # Numbers are kept


def test_the_fast_path_scores_like_the_pipeline():
    scorer = Scorer(small_pipeline(), {"threshold": 0.5}, {}, AccountState())

    rng = np.random.default_rng(1)
    rows = [
        {
            **dict(zip(NUMBERS, rng.random(len(NUMBERS)))),
            "payment_format": format_,
            "payment_currency": "Euro",
            "receiving_currency": "Yen",  # Unseen in training
        }
        for format_ in ["ACH", "Wire", "Cash"]  # Cash is unseen too
    ]

    np.testing.assert_array_equal(scorer.predict_fast(rows), scorer.predict(rows))
