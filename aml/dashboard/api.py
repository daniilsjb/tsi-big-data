"""The client of the scoring API. It only asks: `/explain` scores a payment and records nothing."""

import os

import pandas as pd

import httpx2
import streamlit as st

from aml.dashboard import wording

URL = os.environ.get("AML_API_URL", "http://127.0.0.1:8000").rstrip("/")

# The address shown to people, for links and examples. It differs from URL when the dashboard
# reaches the API through a private network, as in compose.yaml
PUBLIC_URL = os.environ.get("AML_API_PUBLIC_URL", URL).rstrip("/")

# The values that the scoring API accepts, as in `aml/api/schemas.py`
CURRENCIES = [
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

PAYMENT_FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]

EXAMPLE = {  # The example of the API's documentation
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


@st.cache_data(ttl=10, show_spinner=False)
def health() -> dict | None:
    """Ask the API for its status, or return None if it can't be reached."""
    try:
        response = httpx2.get(f"{URL}/health", timeout=2)
        response.raise_for_status()
        return response.json()
    except (httpx2.HTTPError, ValueError):  # ValueError: something else answers there, and not in JSON
        return None


def explain(payment: dict) -> dict:
    """Score a payment without recording it, and turn every failure into a message for the user."""
    try:
        response = httpx2.post(f"{URL}/explain", json=payment, timeout=10)
    except httpx2.HTTPError:
        return {"error": f"The scoring API stopped answering at {URL}. Try again in a moment."}

    if response.status_code == 409:  # Another client moved the API's clock on meanwhile
        health.clear()
        clock = (health() or {}).get("clock")
        seen = wording.stamp(pd.Timestamp(clock)) if clock else "later payments"
        return {"error": f"The API has already seen {seen}. Use that time or later.", "clock": clock}

    if response.status_code == 422:  # Pydantic's reasons, e.g., amount paid: Input should be ...
        errors = response.json()["detail"]
        reasons = [f"- {str(e['loc'][-1]).replace('_', ' ')}: {e['msg']}" for e in errors]
        return {"error": "The API rejected these fields:\n" + "\n".join(reasons)}

    if response.is_error:
        return {"error": f"The API failed with status {response.status_code}. Try again later."}

    try:
        return response.json()
    except ValueError:
        return {"error": f"Something other than the scoring API answers at {URL}."}


def check(payment: dict) -> list[str]:
    """Catch the mistakes that the API would reject, with advice on how to fix them."""
    problems = []
    for side, owner in (("from", "sender"), ("to", "receiver")):
        bank = payment[f"{side}_bank"]
        if not bank or any(c not in "0123456789" for c in bank):
            problems.append(f"The {owner}'s bank ID must be digits only, e.g., 021174.")

        account = payment[f"{side}_account"]
        if not account or any(c not in "0123456789ABCDEF" for c in account):
            problems.append(f"The {owner}'s account ID must use 0-9 and A-F only, e.g., 80011F990.")

    for field in ("amount_paid", "amount_received"):
        if payment[field] <= 0:
            problems.append(f"The {field.replace('_', ' ')} must be more than 0.")

    return problems


def unknown_accounts(payment: dict, contributions: list[dict]) -> list[str]:
    """Name the accounts without any history, since a mistyped ID still gets a score."""
    values = {item["feature"]: item["value"] for item in contributions}
    return [
        f"{payment[f'{side}_bank']}/{payment[f'{side}_account']}"
        for side, role in (("from", "sender"), ("to", "receiver"))
        if values[f"{role}_sent"] + values[f"{role}_received"] == 0
    ]
