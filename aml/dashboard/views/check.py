"""Payment check: would a payment raise an alert, and would another way of paying change that?"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from html import escape
import math

import pandas as pd

import streamlit as st

from aml.dashboard import api, data, store, ui, wording
from aml.dashboard.views import parts

IDS = ("from_bank", "from_account", "to_bank", "to_account")


def start_from(alert_id: int) -> None:
    """Go to the page with an alert's payment in the form."""
    _fill(alert_id)
    store.go("check")


def _fill(alert_id: int) -> None:
    """Fill in the form with an alert's payment, and forget the last result."""
    alert = store.alerts().loc[alert_id]
    for field in api.EXAMPLE:
        st.session_state[f"form_{field}"] = alert[field]

    st.session_state.form_source = alert_id
    _forget()


def page() -> None:
    ui.page_header("Payment check", "Try a payment before it happens. Nothing is recorded.")
    status = api.health()
    if status is None:
        parts.offline("check")
        return

    clock = pd.Timestamp(status["clock"]).to_pydatetime() if status["clock"] else None

    if "form_from_bank" not in st.session_state and "open_alert" in st.session_state:
        _fill(st.session_state.open_alert)  # The payment that the analyst is looking at

    for field, value in api.EXAMPLE.items():
        st.session_state.setdefault(f"form_{field}", value)

    st.session_state.setdefault("form_timestamp", clock or datetime(2022, 9, data.VALIDATION_DAY, 23, 59))

    payment = _entered()
    source = _source(payment)

    form, result = st.columns([1, 1], gap="medium")
    with form:
        _form(clock, source)

    with result, st.container(key="check-result", gap="small"):
        if "checked" not in st.session_state:
            with st.spinner("Checking the payment..."):
                st.session_state.checked = _check(payment, clock)

        _result(payment, source, clock, *st.session_state.checked)


# ----------------------------------------------------------------------------------------- Form


def _form(clock: datetime | None, source: pd.Series | None) -> None:
    """Take the payment. Every change forgets the last answer, so that an old one never stands beside new input."""
    shared = {"on_change": _forget, "persist_state": "session"}

    def decimals(currency: str) -> str:
        return "%.6f" if st.session_state[f"form_{currency}"] == "Bitcoin" else "%.2f"

    with st.container(key="check-form", gap="small"):
        if source is not None:
            same = _same_payment(_entered(), source)
            text = "Filled in from alert {} except for its time." if same else "Between the two accounts of alert {}."
            st.html(f'<p class="quiet">{text.format(source["transaction_id"])}</p>')

        for side, title in (("from", "From"), ("to", "To")):
            bank, account = st.columns([2, 3], gap="small")
            bank.text_input(f"{title} bank", key=f"form_{side}_bank", **shared)
            account.text_input(f"{title} account", key=f"form_{side}_account", **shared)

        for amount, currency, title in (
            ("amount_paid", "payment_currency", "Amount paid"),
            ("amount_received", "receiving_currency", "Amount received"),
        ):
            left, right = st.columns([2, 3], gap="small")
            left.number_input(title, max_value=1e13, format=decimals(currency), key=f"form_{amount}", **shared)
            right.selectbox("Currency", api.CURRENCIES, key=f"form_{currency}", **shared)

        with st.container(key="format-time"):
            how, time = st.columns([2, 3], gap="small")
            how.selectbox("Format", api.PAYMENT_FORMATS, key="form_payment_format", **shared)
            time.datetime_input("Time", step=60, format="YYYY/MM/DD", key="form_timestamp", **shared)

    if clock:
        seen = wording.stamp(clock)
        text = f"The latest payment that the service has seen is from {seen}. The check can't see later ones."
        st.html(f'<p class="quiet">{text}</p>')


def _forget() -> None:
    """Forget the last answer, so that the page asks the service again."""
    st.session_state.pop("checked", None)


def _entered() -> dict:
    """The payment in the form, with its IDs as the service writes them."""
    payment = {field: st.session_state[f"form_{field}"] for field in api.EXAMPLE}
    for field in IDS:
        payment[field] = payment[field].strip().upper()

    return {**payment, "timestamp": st.session_state.form_timestamp.isoformat()}


def _source(payment: dict) -> pd.Series | None:
    """The alert that the form was filled in from, as long as its two accounts are still there."""
    source = st.session_state.get("form_source")
    if source is None:
        return None

    alert = store.alerts().loc[source]
    return alert if all(payment[field] == alert[field] for field in IDS) else None


def _same_payment(payment: dict, alert: pd.Series) -> bool:
    """Tell whether a payment is the one of an alert, apart from its time."""
    amounts = ("amount_paid", "amount_received")
    others = [field for field in api.EXAMPLE if field not in amounts]
    return all(payment[field] == alert[field] for field in others) and all(
        math.isclose(payment[field], alert[field]) for field in amounts
    )


# --------------------------------------------------------------------------------------- Result


def _check(payment: dict, clock: datetime | None) -> tuple[dict, dict]:
    """Score the payment in every format, so that the answer also says what a change would do.

    Returns the service's answer, and the score in each format, or None where it is missing.
    """
    problems = api.check(payment)
    if problems:
        lines = problems if len(problems) == 1 else [f"- {problem}" for problem in problems]
        return {"error": "\n".join(lines)}, {}

    if clock and datetime.fromisoformat(payment["timestamp"]) < clock:
        error = f"The service has already seen payments up to {wording.stamp(clock)}. Choose that time or a later one."
        return {"error": error, "clock": clock.isoformat()}, {}

    result = api.explain(payment)
    if "error" in result:
        return result, {}

    with ThreadPoolExecutor(max_workers=len(api.PAYMENT_FORMATS)) as pool:
        answers = pool.map(lambda name: api.explain({**payment, "payment_format": name}), api.PAYMENT_FORMATS)
        return result, {name: answer.get("score") for name, answer in zip(api.PAYMENT_FORMATS, answers)}


def _use_clock(clock: str) -> None:
    st.session_state.form_timestamp = pd.Timestamp(clock).to_pydatetime()
    _forget()


def _result(payment: dict, source: pd.Series | None, clock: datetime | None, result: dict, formats: dict) -> None:
    if "error" in result:
        st.error(result["error"], icon=":material/error:")
        if result.get("clock"):
            st.button("Use the service's time", on_click=_use_clock, args=(result["clock"],))
        return

    unknown = api.unknown_accounts(payment, result["contributions"])

    if source is not None:
        ui.view(answer(result, formats, _context(payment, source, unknown, clock)), "answer-view")
        return

    for account in unknown:
        advice = f"There is no history for {account}, so the answer takes it for a new account."
        st.warning(f"{advice} Check the ID, including its leading zeros.", icon=":material/search_off:")

    ui.view(answer(result, formats), "answer-view")


def _context(payment: dict, source: pd.Series, unknown: list[str], clock: datetime | None) -> str:
    """Say what the answer can't know about the two accounts, and how it compares with the alert."""
    parts = []
    if _same_payment(payment, source):
        parts.append(f"Alert {source['transaction_id']} scored {source['score']:.3f}.")

    if clock and clock < source["timestamp"]:
        parts.append(f"The service knows payments only up to {wording.stamp(clock)} and doesn't count the alert's own.")
        if unknown:
            parts.append(f"By then, {wording.listing(unknown)} had made and received none.")

    return " ".join(parts)


def answer(result: dict, formats: dict, context: str = "") -> str:
    """Say whether the payment raises an alert, how other formats compare, and why."""
    alerted = result["alert"]
    verdict = "Yes, it would raise an alert" if alerted else "No, it would not raise an alert"
    reasons = parts.reasons(data.describe(pd.DataFrame(result["contributions"])), "What moved the score")

    return f"""
    <section class="card answer {"alerted" if alerted else ""}">
      <h2>{ui.icon("flag" if alerted else "check")}{verdict}</h2>
      <p>Risk score <b>{wording.score(result["score"])}</b>. Alerts start at {result["threshold"]:.4f}.</p>
      {f'<p class="quiet">{context}</p>' if context else ""}
    </section>
    {_compare_formats(formats, result["threshold"])}
    {reasons}"""


def _compare_formats(formats: dict, threshold: float) -> str:
    """Show the score of the same payment in every format, and name the ones that raise an alert."""
    scores = {name: score for name, score in formats.items() if score is not None}
    missing = [name for name, score in formats.items() if score is None]
    raised = [name for name, score in scores.items() if score >= threshold]

    if missing:
        title = f"{wording.listing(raised) or 'No checked format'} would raise an alert"
    elif len(raised) in (0, len(scores)):
        title = f"{'Every' if raised else 'No'} format would raise an alert"
    else:
        title = f"{'Only ' if len(raised) == 1 else ''}{wording.listing(raised)} would raise an alert"

    note = f" The service did not answer for {wording.listing(missing)}." if missing else ""

    items = []
    for name, score in scores.items():
        kind = "alerted" if name in raised else ""
        items.append(f'<li class="{kind}"><b>{escape(name)}</b><small>{wording.score(score)}</small></li>')

    return f"""
    <section class="card">
      <h3>{title}</h3>
      <p class="quiet">The same payment in every format, with its risk score.{note}</p>
      <ul class="formats">{"".join(items)}</ul>
    </section>"""
