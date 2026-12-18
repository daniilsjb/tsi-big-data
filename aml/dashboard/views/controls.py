"""The controls that several pages share: the calendar, and the bar where an alert is decided."""

from html import escape

import pandas as pd

import streamlit as st

from aml.dashboard import data, store, ui, wording

# ------------------------------------------------------------------------------------- Calendar


def day_picker(key: str, both: bool = False) -> None:
    """Choose a day from a calendar. `st.session_state[key]` holds the chosen days as a tuple."""
    chosen = st.session_state.setdefault(key, (store.TODAY,))
    label = wording.day_name(chosen[0]) if len(chosen) == 1 else data.TEST_PERIOD

    def choose(act: str, arg: str) -> None:
        st.session_state[key] = tuple(int(day) for day in arg.split("-"))

    # The new key after a choice closes the popover
    with st.popover(label, icon=":material/calendar_today:", key=f"{key}-popover-{label}"):
        ui.view(calendar(chosen, both), f"{key}-calendar", choose)


def calendar(chosen: tuple, both: bool) -> str:
    """Draw September 2022. Only the days with alerts can be chosen."""
    counts = store.alerts()["day"].value_counts()
    heads = "".join(f"<th>{name}</th>" for name in ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"))

    first = pd.Timestamp(2022, 9, 1).weekday()
    slots = [0] * first + list(range(1, 31)) + [0] * (-(first + 30) % 7)  # 0 for a place without a day

    weeks = []
    for start in range(0, len(slots), 7):
        week = "".join(_day_cell(day, chosen, counts) for day in slots[start : start + 7])
        weeks.append(f"<tr>{week}</tr>")

    return f"""
    <div class="calendar">
      <p><strong>September 2022</strong></p>
      <table>
        <thead><tr>{heads}</tr></thead>
        <tbody>{"".join(weeks)}</tbody>
      </table>
      {_both_days(chosen, counts) if both else ""}
      <p class="quiet">The number is the day's alerts. Earlier days have payments, but no alerts to review.</p>
    </div>"""


def _both_days(chosen: tuple, counts: pd.Series) -> str:
    pressed = str(len(chosen) > 1).lower()
    days = "-".join(str(day) for day in data.TEST_DAYS)
    return f"""
    <button class="both" aria-pressed="{pressed}" data-act="day" data-arg="{days}">
      Both days with alerts<b>{counts.sum():,}</b>
    </button>"""


def _day_cell(day: int, chosen: tuple, counts: pd.Series) -> str:
    if not day:
        return "<td></td>"
    if day not in counts.index:
        return f"<td><span>{day}</span></td>"

    pressed = str(day in chosen).lower()
    label = f"{wording.day_name(day)}{', today' if day == store.TODAY else ''}, {counts[day]:,} alerts"
    return f"""
    <td>
      <button data-act="day" data-arg="{day}" aria-pressed="{pressed}" aria-label="{label}">
        {day}<small>{counts[day]:,}</small>
      </button>
    </td>"""


# --------------------------------------------------------------------------------- Decision bar


def decision_bar(alert: pd.Series, on_decided, steps=None) -> None:
    """Decide about the open alert. Choosing a reason is the confirmation.

    `on_decided` runs after a decision, e.g., to open the next alert. `steps` draws the way through
    a list of alerts at the start of the bar.
    """
    alert_id = int(alert["transaction_id"])
    decision = store.decisions().get(alert_id)

    with st.container(key="decide", horizontal=True, vertical_alignment="center", gap="small"):
        if steps:
            steps()

        with st.container(key="decide-text"):
            st.html(_decision_text(decision) if decision else _question(alert))

        if decision and decision.verdict != "later":
            st.button("Reopen", icon=":material/undo:", on_click=store.reopen, args=(alert_id,), key="hot-u-reopen")
            return

        st.button(
            "Later",
            icon=":material/schedule:",
            on_click=_decide,
            args=(alert, "later", "", on_decided),
            key=f"hot-l-later-{alert_id}",
            disabled=decision is not None,
        )

        _reason_menu("Dismiss", alert, store.DISMISS_REASONS, on_decided)
        _reason_menu("Escalate", alert, store.ESCALATE_REASONS, on_decided)


def _question(alert: pd.Series) -> str:
    """Ask for the decision, and say so if another desk has the alert."""
    if alert["desk"] in (0, st.session_state.get("desk", 0)):
        return '<p class="verdict open">Your decision</p>'
    return f'<p class="verdict open">Desk {alert["desk"]} has this alert</p>'


def _decision_text(decision: store.Decision) -> str:
    if decision.verdict == "later":
        return f'<p class="verdict later">{ui.icon("schedule")}Put aside for later</p>'

    symbol = {"escalated": "flag", "dismissed": "check"}[decision.verdict]
    note = f" “{escape(decision.note)}”" if decision.note else ""
    tip = f'data-tip="{escape(decision.note)}" tabindex="0"' if decision.note else ""  # The bar cuts a long one

    return f"""
    <p class="verdict {decision.verdict}">
      {ui.icon(symbol)}<span {tip}><b>{decision.verdict.capitalize()}</b> {escape(decision.reason)}.{note}</span>
    </p>"""


def _reason_menu(label: str, alert: pd.Series, reasons: list[str], on_decided) -> None:
    """Open the reasons for a decision. Each one decides with a single click or a number key."""
    alert_id = int(alert["transaction_id"])
    name = label.lower()
    verdict = {"dismiss": "dismissed", "escalate": "escalated"}[name]
    others = group_waiting(alert)
    symbol = {"dismiss": ":material/check:", "escalate": ":material/flag:"}[name]

    with (
        st.container(key=f"hot-{name[0]}-menu", width="content"),
        st.popover(label, icon=symbol, key=f"{name}-{alert_id}", type="primary" if name == "escalate" else "secondary"),
    ):
        st.html(f'<p class="ask"><b>Why {name} it?</b> A reason records the decision.</p>')
        st.text_area(
            "Note",
            key=f"note-{name}-{alert_id}",
            placeholder="Add a note first (optional). Enter finishes it.",
            label_visibility="collapsed",
            height=76,
        )

        if others:
            st.checkbox(
                f"Same for the {wording.plural(len(others), 'other open alert')} in this group",
                key=f"group-{name}-{alert_id}",
            )

        with st.container(gap=None, key=f"reasons-{name}"):
            for i, reason in enumerate(reasons, start=1):
                st.button(
                    reason,
                    key=f"hot-{i}-{name}-{alert_id}",  # A late click can't reach the next alert
                    on_click=_decide,
                    args=(alert, verdict, reason, on_decided),
                    type="tertiary",
                    width="stretch",
                )


def group_waiting(alert: pd.Series) -> list[int]:
    """The other alerts of the same day and group that still need a decision."""
    table = store.alerts()
    group = table[(table["day"] == alert["day"]) & (table["group"] == alert["group"])]
    return [i for i in group.index if i != alert["transaction_id"] and store.is_waiting(i)]


def _decide(alert: pd.Series, verdict: str, reason: str, on_decided) -> None:
    """Record a decision with its note, also for the rest of the group if that was ticked."""
    alert_id = int(alert["transaction_id"])
    if not store.is_waiting(alert_id):
        if alert_id in store.last_decisions():  # A double click, which may have stopped the first one on its way
            on_decided(alert_id)
        else:
            st.toast(f"A colleague has already {store.verdict(alert_id)} this alert.", icon=":material/group:")
        return

    ids, note = [alert_id], ""
    if reason:
        name = {"dismissed": "dismiss", "escalated": "escalate"}[verdict]
        note = st.session_state.get(f"note-{name}-{alert_id}", "")
        if st.session_state.get(f"group-{name}-{alert_id}"):
            ids += group_waiting(alert)

    store.decide(ids, verdict, reason, note)
    on_decided(alert_id)
