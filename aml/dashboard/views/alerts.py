"""All alerts of the team: find one by account, bank, or number, and compare them."""

from html import escape

import numpy as np
import pandas as pd

import streamlit as st

from aml.dashboard import data, store, ui, wording
from aml.dashboard.views import controls, parts

ROWS = 25
RISKS = ["High", "Medium", "Low"]
STATES = {"open": "Open", "later": "Later", "escalated": "Escalated", "dismissed": "Dismissed"}
EXTRAS = {"strong": f"{store.STRONG_LEAD} or more linked", "unassigned": "Without a desk"}
COLUMNS = {  # The column of the data behind each sortable heading, and whether it starts with the smallest
    "score": ("Risk", False),
    "timestamp": ("Time", True),
    "amount_in_usd": ("Amount", False),
    "linked_alerts": ("Linked", False),
    "desk": ("Desk", True),
}


def page() -> None:
    table = store.alerts()
    with ui.page_header("All alerts", "Every alert of the team. Find one, or compare them."):
        controls.day_picker("list_days", both=True)

    days = st.session_state.list_days
    search, risk, state, extra = _filters()

    column, ascending = st.session_state.setdefault("order", ("score", False))
    found = find(table[table["day"].isin(days)], search, risk, state, extra)
    found = found.sort_values(column, ascending=ascending, kind="stable")

    if found.empty:
        _nothing_found(find(table[~table["day"].isin(days)], search, risk, state, extra))
        return

    pages = int(np.ceil(len(found) / ROWS))
    if st.session_state.get("list_page", 1) > pages:  # The last page can empty itself, e.g., after a decision
        st.session_state.list_page = pages

    start = (st.session_state.get("list_page", 1) - 1) * ROWS
    shown = found.iloc[start : start + ROWS]
    ui.view(alert_table(shown, len(found), (column, ascending), days), "list-view", on_action)

    if pages > 1:
        with st.container(key="pages", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.html(f'<p class="quiet">{start + 1:,} to {start + len(shown):,} of {len(found):,}</p>')
            st.pagination(pages, key="list_page", persist_state="session")


def _nothing_found(elsewhere: pd.DataFrame) -> None:
    """Say that the chosen day has no match, and offer the other one if it does."""
    if elsewhere.empty:
        ui.view(ui.empty("search_off", "No alerts match", "Try fewer filters."), "nothing")
        st.button("Clear the filters", on_click=clear, key="clear-filters")
        return

    day = wording.day_name(elsewhere["day"].iloc[0])
    title = f"No alerts match on {wording.day_name(st.session_state.list_days[0])}"
    ui.view(ui.empty("search_off", title, f"But {wording.plural(len(elsewhere), 'alert')} on {day}."), "nothing")
    st.button("Show both days", on_click=_both_days, key="clear-filters", type="primary")


def _both_days() -> None:
    st.session_state.list_days = data.TEST_DAYS


# -------------------------------------------------------------------------------------- Filters


def _filters() -> tuple[str, list, str | None, str | None]:
    with st.container(key="filters", horizontal=True, vertical_alignment="bottom", gap="small"):
        search = st.text_input(
            "Search",
            key="search",
            placeholder="Account, bank, or alert ID",
            icon=":material/search:",
            type="search",
            live=True,
            persist_state="session",
            on_change=_first_page,
        )

        risk = st.segmented_control(
            "Risk", RISKS, key="risk", selection_mode="multi", on_change=_first_page, persist_state="session"
        )

        state = st.selectbox(
            "Decision",
            list(STATES),
            index=None,
            format_func=STATES.get,
            key="state",
            placeholder="Any",
            on_change=_first_page,
            persist_state="session",
        )

        extra = st.selectbox(
            "Show",
            list(EXTRAS),
            index=None,
            format_func=EXTRAS.get,
            key="extra",
            placeholder="Everything",
            on_change=_first_page,
            persist_state="session",
        )

    return search or "", risk, state, extra


def find(table: pd.DataFrame, search: str, risk: list, state: str | None, extra: str | None) -> pd.DataFrame:
    """Apply the search and the filters. The search takes an account, a bank, both, or an alert's number."""
    keep = pd.Series(True, index=table.index)
    text = search.replace(" ", "").upper()

    if text:
        sender = table["from_bank"] + "/" + table["from_account"]
        receiver = table["to_bank"] + "/" + table["to_account"]
        number = table["transaction_id"].astype(str)

        keep &= (
            sender.str.contains(text, regex=False)
            | receiver.str.contains(text, regex=False)
            | number.str.startswith(text)
        )

    if risk:
        keep &= table["score"].map(ui.band).isin(risk)
    if state:
        keep &= np.array([store.verdict(i) == state for i in table.index])
    if extra == "strong":
        keep &= table["linked_alerts"] >= store.STRONG_LEAD
    if extra == "unassigned":
        keep &= table["desk"] == 0

    return table[keep]


def _first_page() -> None:
    st.session_state.list_page = 1


def clear() -> None:
    """Remove the search and every filter. The chosen days stay."""
    st.session_state.update(search="", risk=[], state=None, extra=None)
    _first_page()


def show_account(bank: str, number: str) -> None:
    """Prepare the page to list all alerts of one account, whatever was filtered before."""
    clear()
    st.session_state.search = f"{bank}/{number}"
    st.session_state.list_days = data.TEST_DAYS


# ---------------------------------------------------------------------------------------- Table


def on_action(act: str, arg: str) -> None:
    if act == "alert":
        store.visit(int(arg), back="alerts")
    else:
        column, ascending = st.session_state.order
        st.session_state.order = (arg, not ascending if arg == column else COLUMNS[arg][1])
        _first_page()


def alert_table(shown: pd.DataFrame, total: int, order: tuple, days: tuple) -> str:
    """Draw a page of alerts. The sender and the receiver share a cell, which keeps the table narrow."""
    outcomes = store.show_outcomes()
    when = "both days" if len(days) > 1 else wording.day_name(days[0])
    rows = "".join(_row(row, outcomes) for row in shown.itertuples())

    return f"""
    <div class="card flush">
      <p class="found"><strong>{wording.plural(total, "alert")}</strong> on {when}</p>
      <table class="table wide">
        <thead>
          <tr>
            {_heading("score", order)}
            {_heading("timestamp", order)}
            <th>From and to</th>
            {_heading("amount_in_usd", order, "number")}
            {_heading("linked_alerts", order, "number")}
            {_heading("desk", order, "number")}
            <th>Decision</th>
            {"<th>True outcome</th>" if outcomes else ""}
          </tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </div>"""


def _heading(column: str, order: tuple, kind: str = "") -> str:
    """A heading that sorts by its column, with an arrow if the table is sorted by it now."""
    sorted_by, ascending = order
    sort, arrow = "none", ""
    if column == sorted_by:
        sort = "ascending" if ascending else "descending"
        arrow = ui.icon("arrow_upward" if ascending else "arrow_downward")

    button = f'<button data-act="sort" data-arg="{column}">{COLUMNS[column][0]}{arrow}</button>'
    return f'<th class="{kind}" aria-sort="{sort}">{button}</th>'


def _row(row, outcomes: bool) -> str:
    link = f'data-act="alert" data-arg="{row.transaction_id}"'
    decision = parts.status(row.transaction_id) or '<span class="quiet">Open</span>'
    truth = f"<td>{escape(row.typology) if row.is_laundering else '-'}</td>" if outcomes else ""

    return f"""
    <tr {link}>
      <td><span class="risk-cell">{ui.signal(row.score)}{row.score:.3f}</span></td>
      <td>{row.timestamp:%a %H:%M}</td>
      <td><button class="pair" {link} aria-label="Open alert {row.transaction_id}">{ui.pair(row)}</button></td>
      <td class="number"><b>{wording.usd(row.amount_in_usd)}</b></td>
      <td class="number">{row.linked_alerts or "-"}</td>
      <td class="number">{row.desk or "None"}</td>
      <td>{decision}</td>
      {truth}
    </tr>"""
