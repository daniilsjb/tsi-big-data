"""Request and response models of the scoring API."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime

Currency = Literal[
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
]

PaymentFormat = Literal["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]

# Within the range of the data (1e-6 to about 1e12), so that the amount in USD stays positive and
# finite in every currency
Amount = Annotated[float, Field(ge=1e-6, le=1e13)]


class TransactionIn(BaseModel):
    """One transaction, with the same fields as a row of the raw AMLworld files."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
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
            ]
        },
    )

    timestamp: NaiveDatetime = Field(description="Time of the transaction, to the minute")

    from_bank: str = Field(pattern=r"^[0-9]+$", description="Sending bank ID, with leading zeros")
    from_account: str = Field(pattern=r"^[0-9A-F]+$", description="Sending account ID")
    to_bank: str = Field(pattern=r"^[0-9]+$", description="Receiving bank ID, with leading zeros")
    to_account: str = Field(pattern=r"^[0-9A-F]+$", description="Receiving account ID")

    amount_paid: Amount = Field(description="Amount paid, in the payment currency")
    payment_currency: Currency
    amount_received: Amount = Field(description="Amount received, in the receiving currency")
    receiving_currency: Currency

    payment_format: PaymentFormat


class BatchIn(BaseModel):
    """Transactions to score together, in time order."""

    transactions: list[TransactionIn] = Field(min_length=1, max_length=10_000)


class ScoreOut(BaseModel):
    """The model's score of a transaction and whether it raises an alert."""

    score: float = Field(description="Risk score between 0 and 1, comparable with the threshold")
    alert: bool = Field(description="Whether the score reaches the alert threshold")


class BatchOut(BaseModel):
    """The results of a batch, in the order of its transactions."""

    threshold: float
    results: list[ScoreOut]


class Contribution(BaseModel):
    """The value of one feature and its contribution to the score."""

    feature: str
    value: str | float | bool
    contribution: float = Field(description="Contribution to the score in log-odds (SHAP value)")


class ExplanationOut(ScoreOut):
    """The score of a transaction, with the contribution of each feature."""

    threshold: float
    contributions: list[Contribution] = Field(description="Features, largest contribution first")


class HealthOut(BaseModel):
    """The state of the service: its alert threshold, account count, and clock."""

    status: Literal["ok"]
    threshold: float
    accounts: int = Field(description="Accounts with a history")
    clock: datetime | None = Field(description="Minute of the latest transaction seen")
