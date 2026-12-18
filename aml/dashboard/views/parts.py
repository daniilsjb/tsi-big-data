"""Pieces that several pages draw: an alert's decision, the reasons for a score, and the offline note."""

from html import escape

import pandas as pd

import streamlit as st

from aml.dashboard import api, data, store, ui

BACKTEST = (
    f"These numbers come from a backtest on two days of simulated payments ({data.TEST_PERIOD}) for which the outcome "
    "of every payment is known. They assume that every alert is reviewed."
)
STATUS_ICONS = {"escalated": "flag", "dismissed": "check", "later": "schedule", "reopened": "undo", "undone": "undo"}


def status(transaction_id: int) -> str:
    """Show the decision about an alert, or nothing if it is open."""
    verdict = store.verdict(int(transaction_id))
    return verdict_tag(verdict) if verdict in STATUS_ICONS else ""


def verdict_tag(verdict: str) -> str:
    return f'<span class="status {verdict}">{ui.icon(STATUS_ICONS[verdict])}{verdict.capitalize()}</span>'


def strong_lead(linked_alerts: int) -> str:
    """Mark an alert that shares its accounts with several others, whatever its own risk is."""
    if linked_alerts < store.STRONG_LEAD:
        return ""

    tip = "Three or more alerts around the same accounts are often one scheme, even if the risk of each one is low."
    return f'<span class="tag" tabindex="0" data-tip="{tip}">Strong lead</span>'


def reasons(table: pd.DataFrame, title: str = "Why it was flagged", top: int = 6) -> str:
    """Show what moved the risk, strongest first, with the rest on request."""
    largest = table["contribution"].abs().max()
    rows = [_reason(row, largest) for row in table.itertuples()]
    lowered = f", and {ui.icon('arrow_downward')} lowered it" if (table["contribution"] < 0).any() else ""

    return f"""
    <section class="card reasons">
      <h3>{title}</h3>
      <p class="quiet">{ui.icon("arrow_upward")} raised the risk{lowered}. A longer bar did more.</p>
      <ul>{"".join(rows[:top])}</ul>
      <details>
        <summary>Show the other {len(rows) - top}</summary>
        <ul>{"".join(rows[top:])}</ul>
      </details>
    </section>"""


def _reason(row, largest: float) -> str:
    kind, arrow, effect = (
        ("up", "arrow_upward", "raised") if row.contribution > 0 else ("down", "arrow_downward", "lowered")
    )
    width = max(100 * abs(row.contribution) / largest, 1)
    return f"""
    <li class="{kind}">
      <span>{ui.icon(arrow)}{escape(row.label)}</span><b>{escape(row.shown)}</b>
      <i aria-hidden="true"><s style="width:{width:.1f}%"></s></i>
      <em class="sr">{effect} the risk</em>
    </li>"""


def offline(key: str) -> None:
    """Explain that the scoring API is down, and what still works."""
    text = f"Nothing runs at {api.URL}. The alerts and the reports work without it."
    ui.view(ui.empty("cloud_off", "The scoring service is not answering", text), f"offline-{key}")

    with st.container(key="empty-action"):
        st.button("Try again", icon=":material/refresh:", on_click=api.health.clear)
