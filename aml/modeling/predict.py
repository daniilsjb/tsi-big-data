"""Score transactions online with the trained pipeline."""

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import pickle
import threading

import numpy as np
import pandas as pd

import joblib

from loguru import logger

from aml.config import MODELS_DIR, PROCESSED_DATA_DIR
from aml.features import (
    CATEGORIES,
    INPUTS,
    WINDOW_MINUTES,
    AccountState,
    Transaction,
    to_minute,
)


@dataclass
class RawTransaction:
    """A transaction as it arrives, with both amounts in their own currencies."""

    timestamp: datetime
    from_bank: str
    from_account: str
    to_bank: str
    to_account: str
    amount_paid: float
    payment_currency: str
    amount_received: float
    receiving_currency: str
    payment_format: str


class Scorer:
    """Scores transactions as they arrive and keeps the account histories up to date.

    Transactions must arrive in time order. Scoring a transaction also adds it to the history.
    Explaining one leaves the account histories and the clock unchanged, so a what-if never blocks
    the stream. A new account gets a number in both cases. A lock applies concurrent requests one
    at a time.
    """

    def __init__(
        self,
        pipeline,
        card: dict,
        usd_rates: dict,
        state: AccountState,
        accounts: dict | None = None,
        fast: bool = True,
    ) -> None:
        self.pipeline = pipeline
        self.accounts = accounts or {}  # Account number of each (bank, account ID) pair
        self.fast = fast  # Score with the booster on NumPy rather than the full pipeline
        self.usd_rates = usd_rates
        self.state = state
        self.threshold = card["threshold"]
        self.lock = threading.Lock()

        encoder = pipeline["encode"].named_transformers_["categories"]
        self.codes = {
            name: {value: float(code) for code, value in enumerate(values)}
            for name, values in zip(CATEGORIES, encoder.categories_)
        }

        self.booster = pipeline["model"].booster_
        self.encoded_inputs = list(pipeline["encode"].get_feature_names_out())

    @classmethod
    def load(
        cls,
        models_dir: Path = MODELS_DIR,
        data_dir: Path = PROCESSED_DATA_DIR / "hi-small",
        fast: bool = True,
    ) -> "Scorer":
        """Load the pipeline, its card, the USD rates, and the account state."""
        pipeline = joblib.load(models_dir / "model.joblib")
        card = json.loads((models_dir / "model.json").read_text())
        rates = pd.read_parquet(data_dir / "usd_rates.parquet")
        numbers = pd.read_parquet(data_dir / "accounts.parquet")
        state = pickle.loads((models_dir / "account_state.pkl").read_bytes())
        logger.info(f"Loaded the model and the history of {len(state.accounts):,} accounts")

        usd_rates = dict(zip(rates["currency"], rates["usd_rate"]))
        accounts = dict(zip(zip(numbers["bank"], numbers["account"]), numbers["account_id"]))

        return cls(pipeline, card, usd_rates, state, accounts, fast)

    def account_number(self, bank: str, account: str) -> int:
        """Look up an account's number, giving a new account the next free one."""
        key = (bank, account)
        if key not in self.accounts:
            self.accounts[key] = len(self.accounts) + 1
        return self.accounts[key]

    def to_transaction(self, raw: RawTransaction) -> Transaction:
        """Convert the amount to USD and number both accounts, as the pipeline does."""
        return Transaction(
            timestamp=raw.timestamp,
            sender=self.account_number(raw.from_bank, raw.from_account),
            receiver=self.account_number(raw.to_bank, raw.to_account),
            from_bank=raw.from_bank,
            to_bank=raw.to_bank,
            amount_in_usd=raw.amount_paid * self.usd_rates[raw.payment_currency],
            payment_currency=raw.payment_currency,
            receiving_currency=raw.receiving_currency,
            payment_format=raw.payment_format,
        )

    def predict(self, rows: list[dict]) -> np.ndarray:
        """Score feature rows with the full pipeline."""
        return self.pipeline.predict_proba(pd.DataFrame(rows, columns=INPUTS))[:, 1]

    def predict_fast(self, rows: list[dict]) -> np.ndarray:
        """Score feature rows with the booster on a NumPy array, without pandas and the encoder."""
        matrix = np.array([self._encode(row) for row in rows], dtype=np.float64)
        return self.booster.predict(matrix)

    def _encode(self, row: dict) -> list[float]:
        """Put a feature row in the encoded column order, with categories as their codes."""
        return [
            self.codes[name].get(row[name], -1.0) if name in self.codes else float(row[name])
            for name in self.encoded_inputs
        ]

    def score(self, raws: list[RawTransaction]) -> list[tuple[float, bool]]:
        """Score transactions in time order, adding them to the history."""
        minutes = [to_minute(raw.timestamp) for raw in raws]

        if minutes != sorted(minutes):  # Checked first, so that a rejected batch records nothing
            raise ValueError("Transactions must arrive in time order")

        with self.lock:
            if self.state.minute is not None and minutes[-1] > self.state.minute + WINDOW_MINUTES:
                raise ValueError("Transactions must be at most 24 hours after the clock")
            rows = [self.state.observe(self.to_transaction(raw)) for raw in raws]

        scores = self.predict_fast(rows) if self.fast else self.predict(rows)
        return [(float(score), bool(score >= self.threshold)) for score in scores]

    def explain(self, raw: RawTransaction) -> tuple[float, bool, list[dict]]:
        """Score a transaction without recording it, with each feature's contribution."""
        with self.lock:
            row = self.state.preview(self.to_transaction(raw))

        matrix = np.array([self._encode(row)], dtype=np.float64)
        score = float(self.booster.predict(matrix)[0])
        contributions = self.booster.predict(matrix, pred_contrib=True)[0][:-1]

        ranked = sorted(zip(self.encoded_inputs, contributions), key=lambda pair: -abs(pair[1]))
        explanation = [
            {"feature": name, "value": row[name], "contribution": float(contribution)} for name, contribution in ranked
        ]

        return score, score >= self.threshold, explanation
