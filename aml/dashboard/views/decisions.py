"""Decisions: what the team decided, why, and what changed, ready to export for an audit."""

from html import escape

import pandas as pd

import streamlit as st

from aml.dashboard import store, ui, wording
from aml.dashboard.views import parts

HISTORY = "History"  # Every step, also the ones that were taken back
TABS = ["All", "Escalated", "Dismissed", "Later", HISTORY]
TEAM = "Whole team"


def page() -> None:
    standing = decision_log(list(store.decisions().items()))  # Copies, since colleagues may decide meanwhile
    steps = decision_log(list(store.history()))

    if steps.empty:
        ui.page_header("Decisions", _progress())
        text = "Escalate or dismiss an alert in your queue, and it appears here with its reason."
        ui.view(ui.empty("fact_check", "No decisions yet", text), "no-decisions")

        with st.container(key="empty-action"):
            st.page_link(
                store.page("queue"), label="Go to my queue", icon=":material/arrow_forward:", icon_position="right"
            )
        return

    header = ui.page_header("Decisions", _progress())
    with st.container(key="decision-filters", horizontal=True, horizontal_alignment="distribute", gap="small"):
        desk = _desk()
        if desk:
            standing, steps = (_of_desk(table, desk) for table in (standing, steps))

        tab = _tab(standing, steps)

    shown = steps if tab == HISTORY else standing if tab == "All" else standing[standing["decision"] == tab.lower()]

    with header:
        st.download_button(
            "Export",
            export(shown),
            f"headwater-{tab.lower()}-{f'desk-{desk}' if desk else 'team'}.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
            help="Saves the rows below as a table for a spreadsheet.",
        )

    if shown.empty:
        ui.view(ui.empty("fact_check", "Nothing here", "No decision matches. Try the whole team, or All."), "nothing")
    else:
        ui.view(decision_table(shown), "decisions-view", on_action)


def _progress() -> str:
    """Say how far the team is today, and how long the app keeps the decisions."""
    today = store.alerts().query("day == @store.TODAY").index
    done = sum(not store.is_waiting(i) for i in today)
    return (
        f"{done:,} of {len(today):,} alerts of {wording.day_name(store.TODAY)} are reviewed. "
        "The app keeps decisions until it restarts, so export what you need."
    )


def _desk() -> int | None:
    """Choose between the whole team and the analyst's own desk. Returns the desk, or None for the team."""
    mine = st.session_state.desk
    choice = st.segmented_control(
        "Whose", [TEAM, f"Desk {mine}"], default=TEAM, required=True, key="decision_desk", label_visibility="collapsed"
    )
    return None if choice == TEAM else mine


def _of_desk(log: pd.DataFrame, desk: int) -> pd.DataFrame:
    """What a desk decided, and what others decided about the alerts of its queue."""
    return log[(log["decided_by_desk"] == desk) | (log["queue_of_desk"] == desk)]


def _tab(standing: pd.DataFrame, steps: pd.DataFrame) -> str:
    counts = {"All": len(standing), HISTORY: len(steps)}
    counts |= {verdict.capitalize(): n for verdict, n in standing["decision"].value_counts().items()}
    return st.segmented_control(
        "Show",
        TABS,
        default="All",
        required=True,
        key="decision_tab",
        label_visibility="collapsed",
        format_func=lambda tab: f"{tab}  {counts.get(tab, 0)}",
    )


# ------------------------------------------------------------------------------------------ Log


def decision_log(entries: list[tuple[int, store.Decision]]) -> pd.DataFrame:
    """List decisions, the latest first, with the payment that each is about."""
    table = store.alerts()

    columns = ["alert", "decision", "reason", "note", "decided_by_desk", "queue_of_desk", "decided_at"]
    columns += ["payment_time", "sender", "receiver", "amount_in_usd", "risk_score"]

    rows = []
    for alert_id, decision in entries:
        alert = table.loc[alert_id]
        rows.append((
            alert_id,
            decision.verdict,
            decision.reason,
            decision.note,
            decision.by,
            alert["desk"],
            decision.at.isoformat(timespec="seconds"),
            alert["timestamp"],
            f"{alert['from_bank']}/{alert['from_account']}",
            f"{alert['to_bank']}/{alert['to_account']}",
            round(alert["amount_in_usd"], 4),
            round(alert["score"], 4),
        ))

    return pd.DataFrame(rows[::-1], columns=columns).sort_values("decided_at", ascending=False, kind="stable")


def export(log: pd.DataFrame) -> str:
    """Write the log as CSV. A missing desk stays empty, and no note can run as a spreadsheet formula."""
    formula = log["note"].str.startswith(("=", "+", "-", "@"))
    desks = {name: log[name].astype("Int64").replace(0, pd.NA) for name in ("decided_by_desk", "queue_of_desk")}
    return log.assign(note=log["note"].mask(formula, "'" + log["note"]), **desks).to_csv(index=False)


# ---------------------------------------------------------------------------------------- Table


def on_action(act: str, arg: str) -> None:
    store.visit(int(arg), back="decisions")


def decision_table(shown: pd.DataFrame) -> str:
    table = store.alerts()
    rows = "".join(_row(row, table.loc[row.alert]) for row in shown.itertuples())
    return f"""
    <div class="card flush">
      <table class="table wide">
        <thead>
          <tr>
            <th>Decision</th><th>Reason</th><th>Alert</th>
            <th class="number">Amount</th><th>By</th><th>Decided</th>
          </tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </div>"""


def _row(row, alert: pd.Series) -> str:
    link = f'data-act="alert" data-arg="{row.alert}"'
    note = f"<small>{escape(row.note)}</small>" if row.note else ""
    by = f"Desk {row.decided_by_desk}" if row.decided_by_desk else "-"
    other = f"<small>for desk {row.queue_of_desk}</small>" if row.queue_of_desk not in (0, row.decided_by_desk) else ""

    return f"""
    <tr {link}>
      <td>{parts.verdict_tag(row.decision)}</td>
      <td class="reason">{escape(row.reason) or '<span class="quiet">-</span>'}{note}{_changed(row)}</td>
      <td>
        <button class="pair" {link} aria-label="Open alert {row.alert}">{ui.pair(alert)}</button>
        <small>{row.alert} · {alert["timestamp"]:%a %H:%M}</small>
      </td>
      <td class="number"><b>{wording.usd(row.amount_in_usd)}</b></td>
      <td>{by}{other}</td>
      <td>{wording.stamp(pd.Timestamp(row.decided_at))}</td>
    </tr>"""


def _changed(row) -> str:
    """Say that a decision replaced another one. The history has all steps in between."""
    now, before = store.decisions().get(row.alert), store.earlier_decision(row.alert)
    if not before or not now:
        return ""
    if (now.verdict, now.at.isoformat(timespec="seconds")) != (row.decision, row.decided_at):  # An earlier step
        return ""

    return f"<small>Changed, was {before.verdict} at {before.at:%H:%M}</small>"
