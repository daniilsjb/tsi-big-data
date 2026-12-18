"""One alert in full: what happened, what stands out, where the money moved, and why it was flagged."""

from html import escape

import numpy as np
import pandas as pd

from aml.dashboard import data, store, ui, wording
from aml.dashboard.views import money_map, parts

# An icon for each kind of fact in `data.case_facts`, and what to check about it
CHECKS = {
    "first payment": ("person_add", "Is there a reason for these two to start doing business now?"),
    "return payment": ("sync_alt", "Is this a refund, or is money going in a circle?"),
    "money in": ("south_west", "Does the money that came in explain this payment?"),
    "money out": ("north_east", "Compare the two payments: amount, time, and who received them."),
    "large amount": ("trending_up", "What does this account normally pay for?"),
    "sender alerts": ("call_split", "Do these payments follow one pattern?"),
    "receiver alerts": ("call_merge", "Do the senders have anything in common?"),
    "repeated alerts": ("repeat", "Why does the same account pay several times in two days?"),
}


def load(alert: pd.Series) -> dict:
    """Load everything that an alert's page shows, so that it never mixes two alerts."""
    sender = store.account_history(int(alert["sender"]))
    receiver = store.account_history(int(alert["receiver"]))
    return {
        "facts": data.case_facts(alert, sender, receiver),
        "map": data.money_map(alert, sender, receiver),
        "reasons": store.explanation(int(alert["transaction_id"])),
        "sender": sender,
        "receiver": receiver,
        "linked": linked_alerts(alert),
    }


def linked_alerts(alert: pd.Series) -> pd.DataFrame:
    """The other alerts that share an account with this one, riskiest first."""
    table = store.alerts()
    both = [alert["sender"], alert["receiver"]]
    shares = table["sender"].isin(both) | table["receiver"].isin(both)
    return table[shares & (table["transaction_id"] != alert["transaction_id"])]


def html(alert: pd.Series, loaded: dict) -> str:
    """Lay out the evidence. The stylesheet moves `aside` beside `main` where there is room."""
    main = facts(loaded["facts"]) + money_map.draw(alert, loaded["map"]) + accounts(alert, loaded)
    aside = linked(alert, loaded["linked"]) + parts.reasons(loaded["reasons"])
    return f"""
    <article class="alert" data-alert="{alert["transaction_id"]}">
      {headline(alert)}
      <div class="evidence"><div class="main">{main}</div><div class="aside">{aside}</div></div>
    </article>"""


# ------------------------------------------------------------------------------------- Headline


def headline(alert: pd.Series) -> str:
    """Say what happened in one glance: the amount, the two accounts, the time, and the risk."""
    share = int(np.floor(100 * alert["riskier_than"]))
    threshold = store.card()["threshold"]
    tip = f"The risk score runs from 0 to 1. A payment raises an alert at {threshold:.4f}."
    outcome = _outcome(alert) if store.show_outcomes() else ""
    how = f"by {escape(alert['payment_format'])}{_exact(alert)}"

    return f"""
    <header class="headline">
      <div class="what">
        <p class="quiet">Alert ID {alert["transaction_id"]} · {wording.when(alert["timestamp"])}{outcome}</p>
        <h2>{wording.usd(alert["amount_in_usd"])} <small>{how}</small></h2>
        <p class="pair">{ui.pair(alert)}</p>
      </div>
      <div class="risk" tabindex="0" data-tip="{tip}">
        <p>{ui.signal(alert["score"])} <strong>{ui.band(alert["score"])} risk</strong></p>
        <p class="quiet"><b>{alert["score"]:.3f}</b> · above {share}% of the day's alerts</p>
        {parts.strong_lead(alert["linked_alerts"])}
      </div>
    </header>"""


def _exact(alert: pd.Series) -> str:
    """The amounts in their own currencies, where the one in US dollars doesn't already say it."""
    paid = wording.money(alert["amount_paid"], alert["payment_currency"])
    received = wording.money(alert["amount_received"], alert["receiving_currency"])
    if received != paid:
        return f" ({paid} received as {received})"

    shortened = alert["amount_in_usd"] >= 1e6
    return f" ({paid})" if alert["payment_currency"] != "US Dollar" or shortened else ""


def _outcome(alert: pd.Series) -> str:
    """The truth that only a simulation knows. It is orange only if the payment is laundering."""
    if not alert["is_laundering"]:
        return f'<span class="tag outcome legitimate">{ui.icon("science")}True outcome: legitimate</span>'

    scheme = "no known scheme" if alert["typology"] == "Untyped" else alert["typology"]
    return f'<span class="tag outcome">{ui.icon("science")}True outcome: laundering, {escape(scheme)}</span>'


# ---------------------------------------------------------------------------------------- Facts


def facts(found: list[data.Fact]) -> str:
    """List what stands out, each with the question that it raises."""
    items = "".join(_fact(fact) for fact in found)
    nothing = "<li><p>Nothing unusual in the recent payments of the two accounts.</p></li>"
    return f'<section class="card facts"><h3>What stands out</h3><ul>{items or nothing}</ul></section>'


def _fact(fact: data.Fact) -> str:
    symbol, question = CHECKS[fact.kind]
    return f"""
    <li>
      {ui.icon(symbol)}
      <div><p>{escape(fact.text)}</p><p class="quiet">{question}</p></div>
    </li>"""


# -------------------------------------------------------------------------------- Linked alerts


def linked(alert: pd.Series, others: pd.DataFrame) -> str:
    """List the alerts that share an account with this one, and how each is related to it."""
    if others.empty:
        return f"""
        <section class="card">
          <h3>Linked alerts</h3>
          <p class="quiet">None. No other alert of {data.TEST_PERIOD} involves these two accounts.</p>
        </section>"""

    rows = "".join(_linked_row(alert, other) for _, other in others.iterrows())
    return f"""
    <section class="card">
      <h3>Linked alerts <span class="count">{len(others)}</span></h3>
      <ul class="links">{rows}</ul>
    </section>"""


def _linked_row(alert: pd.Series, other: pd.Series) -> str:
    usd, time = wording.usd(other["amount_in_usd"]), f"{other['timestamp']:%a %H:%M}"
    return f"""
    <li>
      <button data-act="alert" data-arg="{other["transaction_id"]}">
        {ui.signal(other["score"])}
        <span class="who"><b>{_relation(alert, other)}</b>{_other_side(alert, other)}</span>
        <span class="state">{parts.status(other["transaction_id"])}</span>
        <span class="sum"><b>{usd}</b><small>{time}</small></span>
        {ui.icon("chevron_right")}
      </button>
    </li>"""


def _relation(alert: pd.Series, other: pd.Series) -> str:
    """Name what another alert has in common with this one."""
    if other["sender"] == other["receiver"]:
        return "The sender paid itself" if other["sender"] == alert["sender"] else "The receiver paid itself"
    if other["sender"] == alert["sender"] and other["receiver"] == alert["receiver"]:
        return "Same two accounts"
    if other["sender"] == alert["receiver"] and other["receiver"] == alert["sender"]:
        return "The receiver paid the sender"
    if other["sender"] == alert["sender"]:
        return "The sender also paid"
    if other["receiver"] == alert["receiver"]:
        return "The receiver was also paid by"
    return "The sender was paid by" if other["receiver"] == alert["sender"] else "The receiver paid"


def _other_side(alert: pd.Series, other: pd.Series) -> str:
    """The account of a linked alert that the open alert doesn't have."""
    both = (alert["sender"], alert["receiver"])
    if other["sender"] not in both:
        return ui.account_id(other["from_bank"], other["from_account"])
    if other["receiver"] not in both:
        return ui.account_id(other["to_bank"], other["to_account"])
    return ""


# ------------------------------------------------------------------------------------- Accounts


def accounts(alert: pd.Series, loaded: dict) -> str:
    """Sum up the two accounts side by side, each with a way into its full history."""
    sides = [("Sender", "from", "sender"), ("Receiver", "to", "receiver")]
    cards = "".join(
        _account(role, alert[f"{side}_bank"], alert[f"{side}_account"], int(alert[key]), loaded[key])
        for role, side, key in sides
    )

    return f"""
    <section class="card">
      <h3>The two accounts <span class="count">Sep 1-{max(data.TEST_DAYS)}</span></h3>
      <div class="accounts">{cards}</div>
      <button class="next" data-act="check" data-arg="{alert["transaction_id"]}">
        {ui.icon("calculate")}Try it with another amount or format
      </button>
    </section>"""


def _account(role: str, bank: str, number: str, account: int, history: pd.DataFrame) -> str:
    others = history[history["counterparty"] != account]
    total = others.groupby("direction")["amount_in_usd"].sum()
    alerts = int(data.on_test_alert(history).sum())

    return f"""
    <button class="account" data-act="account" data-arg="{account}">
      <span><small>{role}</small>{ui.account_id(bank, number)}</span>
      <dl>
        <dt>Received</dt><dd>{wording.usd(total.get("In", 0))}</dd>
        <dt>Sent</dt><dd>{wording.usd(total.get("Out", 0))}</dd>
        <dt>Payments</dt><dd>{len(history):,}</dd>
        <dt>Alerts</dt><dd>{alerts}</dd>
      </dl>
      <span class="more">See its payments {ui.icon("arrow_forward")}</span>
    </button>"""
