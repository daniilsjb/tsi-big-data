"""My queue: the alerts of one desk, with one open next to the list."""

from datetime import datetime, timedelta

import pandas as pd

import streamlit as st

from aml.dashboard import data, store, ui, wording
from aml.dashboard.views import account, check, controls, detail, parts

TOAST = timedelta(seconds=10)  # How long the confirmation of a decision stays, as in the stylesheet


def page() -> None:
    st.query_params.from_dict({"day": str(st.session_state.queue_day[0]), "desk": str(st.session_state.desk)})
    day, desk = st.session_state.queue_day[0], st.session_state.desk

    queue = desk_queue(day, desk)
    opened = open_alert(queue)
    alert = queue.loc[opened]
    loaded = detail.load(alert)  # Before anything is drawn, so that the page never mixes two alerts

    done = [i for i in queue.index if not store.is_waiting(i)]
    with ui.page_header("My queue", f"{wording.long_day_name(day)}. {_summary(queue, done)}"):
        controls.day_picker("queue_day")
        desk_picker(day, desk)

    with st.container(key="queue", gap=None):
        listed, shown = st.columns([1, 2], gap="medium")

        with listed, st.container(key="queue-list"):
            ui.view(queue_list(queue, opened, done), "queue-view", on_action)

        with shown, st.container(key="queue-detail", gap="small"):
            if len(done) == len(queue):
                _all_done(queue)

            ui.view(detail.html(alert, loaded), "detail-view", on_action)
            controls.decision_bar(alert, go_on, steps=lambda: _steps(queue, opened))

    account.drawer()


# ---------------------------------------------------------------------------- Place in the queue


def start_place() -> None:
    """Start at the desk and the day of the link, or else at the desk that this browser used last."""
    params = st.query_params
    if "desk" not in st.session_state:
        desk = params.get("desk") or st.context.cookies.get(store.DESK_COOKIE, "")
        st.session_state.desk = int(desk) if desk.isdecimal() and 1 <= int(desk) <= data.DESKS else 1

        day = params.get("day", "")
        st.session_state.queue_day = (int(day),) if day in map(str, data.TEST_DAYS) else (store.TODAY,)


def desk_queue(day: int, desk: int) -> pd.DataFrame:
    """The alerts of a desk, with linked ones next to each other, and the riskiest group first."""
    table = store.alerts()
    mine = table[(table["day"] == day) & (table["desk"] == desk)]
    top = mine.groupby("group")["score"].transform("max")
    return mine.assign(top=top).sort_values(["top", "group", "score"], ascending=[False, True, False], kind="stable")


def waiting() -> int:
    """Count the alerts of the chosen desk and day that still need a decision."""
    queue = desk_queue(st.session_state.queue_day[0], st.session_state.desk)
    return sum(store.is_waiting(i) for i in queue.index)


def open_alert(queue: pd.DataFrame) -> int:
    """The open alert, or the first one that still needs a decision."""
    opened = st.session_state.get("open_alert")
    if opened not in queue.index:
        opened = next_waiting(queue, None)
        st.session_state.open_alert = opened

    return opened


def next_waiting(queue: pd.DataFrame, current: int | None) -> int:
    """The next alert without a decision, then the next one put aside, or else the current one."""
    ids = queue.index.tolist()
    start = ids.index(current) + 1 if current in ids else 0
    ahead = ids[start:] + ids[:start]

    for wanted in ("open", "later"):
        for i in ahead:
            if i != current and store.verdict(i) == wanted:
                return i

    return current if current in ids else ids[0]


def go_on(decided: int) -> None:
    """Open the next alert after a decision."""
    queue = desk_queue(st.session_state.queue_day[0], st.session_state.desk)
    st.session_state.open_alert = next_waiting(queue, decided)


def on_action(act: str, arg: str) -> None:
    if act == "account":
        store.open_account(int(arg))
    elif act == "check":
        check.start_from(int(arg))
    elif act == "alert":
        queue = desk_queue(st.session_state.queue_day[0], st.session_state.desk)
        if int(arg) in queue.index:
            st.session_state.open_alert = int(arg)
        else:  # Another day's alert, or one that waits without a desk
            store.visit(int(arg), back="queue")


# --------------------------------------------------------------------------------------- Header


def _summary(queue: pd.DataFrame, done: list) -> str:
    """Say how many alerts are left, and about how long they take."""
    left = len(queue) - len(done)
    if not left:
        return f"All {len(queue)} alerts are reviewed."

    minutes = left * data.MINUTES_PER_ALERT
    if minutes >= 90:
        work = f"about {minutes / 60:.0f} hours"
    else:
        work = "about an hour" if minutes > 40 else f"about {minutes} minutes"

    return f"{wording.plural(left, 'alert')} to review, {work}."


def desk_picker(day: int, desk: int) -> None:
    """Choose whose queue to show. Each desk shows how far it is."""

    def choose(act: str, arg: str) -> None:
        st.session_state.desk = int(arg)

    table = store.alerts()
    today = table[(table["day"] == day) & (table["desk"] > 0)]
    total = today.groupby("desk").size()
    reviewed = today[[not store.is_waiting(i) for i in today.index]].groupby("desk").size()

    cells = "".join(_desk(n, reviewed.get(n, 0), total[n], chosen=n == desk) for n in total.index)
    waiting = int(((table["day"] == day) & (table["desk"] == 0)).sum())
    rest = f" {waiting} more are over the team's capacity and wait without a desk." if waiting else ""

    with st.popover(f"Desk {desk}", icon=":material/person:", key=f"desk-popover-{desk}"):
        ui.view(
            f"""
            <div class="desks">
              <p><strong>{len(total)} desks</strong></p>
              <div>{cells}</div>
              <p class="quiet">The day's alerts are split evenly, up to {data.ALERTS_PER_DESK} a desk,
                and linked alerts stay together.{rest}</p>
            </div>""",
            "desk-view",
            choose,
        )


def _desk(n: int, reviewed: int, total: int, chosen: bool) -> str:
    tip = f"Desk {n}: {reviewed} of {total} reviewed"
    return f"""
    <button data-act="desk" data-arg="{n}" aria-pressed="{str(chosen).lower()}" data-tip="{tip}">
      {n}<i style="width:{100 * reviewed / total:.0f}%"></i>
    </button>"""


def _all_done(queue: pd.DataFrame) -> None:
    verdicts = [store.verdict(i) for i in queue.index]
    counts = f"{verdicts.count('escalated')} escalated and {verdicts.count('dismissed')} dismissed."

    with st.container(key="all-done", horizontal=True, vertical_alignment="center"):
        st.html(f"""
        <div>
          {ui.icon("task_alt")}
          <div><h2>Your queue is clear</h2><p>{counts} You can still reopen any of them below.</p></div>
        </div>""")

        st.page_link(
            store.page("decisions"), label="See all decisions", icon=":material/arrow_forward:", icon_position="right"
        )


# -------------------------------------------------------------------------------- Decision bar


def _toast() -> None:
    """Confirm a decision just made, with a way to take it back. The stylesheet fades it out.

    Later on, an alert can still be reopened from the list or from the decisions.
    """
    made = store.last_decisions()
    if not made:
        return

    alert_id, decision = next(iter(made.items()))
    if datetime.now().astimezone() - decision.at > TOAST:
        return

    alert = store.alerts().loc[alert_id]
    what = (
        f"{wording.usd(alert['amount_in_usd'])} to {alert['to_account']}" if len(made) == 1 else f"{len(made)} alerts"
    )
    done = "put aside for later" if decision.verdict == "later" else decision.verdict

    # Two keys in turn, since the same key would not start the animation again
    with st.container(key=f"toast-{st.session_state.decided % 2}", horizontal=True, vertical_alignment="center"):
        st.html(f'<p role="status">{ui.icon("check_circle")}{what} {done}</p>')
        st.button("Undo", on_click=_undo, key="hot-z-undo", type="tertiary")


def _undo() -> None:
    """Take back the last decision, and return to its alert. A second click finds nothing to undo."""
    made = store.last_decisions()
    if made:
        st.session_state.open_alert = next(iter(made))
        undone = store.undo()
        st.toast(f"{wording.plural(len(undone), 'decision')} taken back.", icon=":material/undo:")


def _steps(queue: pd.DataFrame, opened: int) -> None:
    """Step through the queue from the decision bar, without going back to the list."""
    ids = queue.index.tolist()
    at = ids.index(opened)

    def go(i: int) -> None:
        st.session_state.open_alert = i

    _toast()

    with st.container(key="steps", horizontal=True, vertical_alignment="center", width="content", gap="xsmall"):
        st.button(
            "Previous",
            icon=":material/arrow_upward:",
            key="hot-k-step",
            on_click=go,
            args=(ids[max(at - 1, 0)],),
            disabled=at == 0,
            type="tertiary",
        )

        st.button(
            "Next",
            icon=":material/arrow_downward:",
            key="hot-j-step",
            on_click=go,
            args=(ids[min(at + 1, len(ids) - 1)],),
            disabled=at == len(ids) - 1,
            type="tertiary",
        )

        st.html(f'<p class="place"><span>Alert </span><b>{at + 1}</b> of {len(ids)}</p>')


# ----------------------------------------------------------------------------------------- List


def queue_list(queue: pd.DataFrame, opened: int, done: list) -> str:
    """Draw the shift bar, with one tick per alert, and the list, with linked alerts in one frame.

    The ticks are not stops of the Tab key, since the list has the same alerts.
    """
    ticks = "".join(_tick(n, row, opened) for n, row in enumerate(queue.itertuples(), start=1))
    groups = "".join(_group(group, opened) for _, group in queue.groupby("group", sort=False))
    return f"""
    <div class="shift" data-remember="{store.DESK_COOKIE}={queue["desk"].iloc[0]}">
      <p><strong>{len(done)}</strong> of {len(queue)} reviewed</p>
      <div class="ticks">{ticks}</div>
    </div>
    <details class="fold" open>
      <summary>All {len(queue)} alerts<span class="shut">Show</span><span class="opened">Hide</span></summary>
      <div class="rows" data-scroll>{groups}</div>
    </details>"""


def _tick(n: int, row, opened: int) -> str:
    verdict = store.verdict(row.transaction_id)
    tip = f"{n}. {wording.usd(row.amount_in_usd)} · {ui.band(row.score).lower()} risk · {verdict}"
    current = str(row.transaction_id == opened).lower()

    return f"""
    <button class="{verdict}" data-act="alert" data-arg="{row.transaction_id}" data-tip="{tip}"
      aria-current="{current}" aria-label="Alert {n}, {verdict}" tabindex="-1"></button>"""


def _group(group: pd.DataFrame, opened: int) -> str:
    """Draw alerts that share accounts in one frame, and name the account that most of them share."""
    rows = "".join(_row(row, opened) for row in group.itertuples())
    if len(group) == 1:
        return rows

    return f"""
    <div class="group">
      <p>{ui.icon("link")}<b>Group of {len(group)}</b> around {_hub(group)}</p>
      {rows}
    </div>"""


def _hub(group: pd.DataFrame) -> str:
    """The account that most alerts of a group share."""
    ends = pd.concat([
        group[["sender", "from_bank", "from_account"]].set_axis(["id", "bank", "account"], axis=1),
        group[["receiver", "to_bank", "to_account"]].set_axis(["id", "bank", "account"], axis=1),
    ])

    hub = ends[ends["id"] == ends["id"].mode().iloc[0]].iloc[0]
    return ui.account_id(hub["bank"], hub["account"])


def _row(row, opened: int) -> str:
    i, usd = row.transaction_id, wording.usd(row.amount_in_usd)
    return f"""
    <button class="row {store.verdict(i)}" data-act="alert" data-arg="{i}" aria-current="{str(i == opened).lower()}">
      {ui.signal(row.score)}
      <span class="top"><b>{usd}</b>{parts.status(i)}<time>{row.timestamp:%H:%M}</time></span>
      <span class="ids">{ui.pair(row)}</span>
    </button>"""
