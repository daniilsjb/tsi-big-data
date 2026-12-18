"""What the pages share: cached query results, the decisions, and the analyst's place in the app.

The functions below own the keys of `st.session_state` that more than one module uses:

- `desk`, `queue_day`: whose queue My queue shows, and its day, as a tuple of one
- `open_alert`: the alert that is open in My queue
- `trail`: the accounts that were opened in the drawer, the latest one last
- `pages`: the app's pages by name, as `app.py` builds them for this run
- `jump`: the page to open at the start of the next run, with its query parameters
- `came_from`: the page that an alert's own page leads back to
- `made`, `decided`: the decisions that this session made last, and how many times it has decided
- `outcomes`, `shortcuts`: what is switched on in the About dialog

Keys of widgets belong to the page that draws them.
"""

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

import streamlit as st

from aml.dashboard import data

TODAY = max(data.TEST_DAYS)  # The product's current day, Sep 10, 2022
STRONG_LEAD = 3  # Linked alerts that make an alert a strong lead

# Cookies that `view.js` sets from `data-remember`, so that the app opens as this browser left it
DESK_COOKIE = "headwater_desk"
SHORTCUTS_COOKIE = "headwater_shortcuts"

DISMISS_REASONS = [
    "Usual for these accounts",
    "Known counterparty",
    "Small, isolated payment",
    "Nothing beyond the risk score",
]

ESCALATE_REASONS = [
    "Spread to many accounts",
    "Collected from many accounts",
    "Similar amount left within a day",
    "Unusual amount for the sender",
    "First payment, no clear reason",
    "Part of a linked pattern",
]

# ---------------------------------------------------------------------------------- Cached data


@st.cache_resource
def database():
    """One DuckDB database with views over the Parquet files, shared by all sessions."""
    return data.connect()


def query():
    """A cursor of the shared database, since one connection can't serve two threads at once."""
    return database().cursor()


@st.cache_data
def card() -> dict:
    return data.model_card()


@st.cache_data
def alerts() -> pd.DataFrame:
    """Every alert of Sep 9-10 with its group and desk, riskiest first, indexed by its ID."""
    table = data.assign_desks(data.alert_queue(query()))
    by_day = table.groupby("day")["score"]
    table["riskier_than"] = (by_day.rank(method="min") - 1) / by_day.transform("size")  # Share of the day's alerts
    return table.set_index("transaction_id", drop=False)


@st.cache_data(max_entries=500)
def explanation(transaction_id: int) -> pd.DataFrame:
    return data.explanation(query(), transaction_id)


@st.cache_data(max_entries=200)
def account_history(account: int) -> pd.DataFrame:
    return data.account_transactions(query(), account)


@st.cache_resource
def scores() -> pd.DataFrame:
    """The validation and test scores, kept once in memory for the capacity page."""
    return data.scores_by_day(query())


@st.cache_data
def capacity(capacities: tuple, headroom: float) -> pd.DataFrame:
    return data.capacity(scores(), capacities, headroom)


@st.cache_data
def schemes(threshold: float) -> pd.DataFrame:
    return data.typology_recall(query(), threshold)


# ------------------------------------------------------------------------------------ Decisions
#
# A second click can stop the callback of the first one, at any access to `st.session_state`. So the
# functions below touch the session first and the shared decisions last, or the other way around where
# a repeated call finishes the work. No step then happens by half.


@dataclass
class Decision:
    """What an analyst decided about an alert, and why."""

    verdict: str  # "escalated", "dismissed", or "later", and in the history also "reopened" or "undone"
    reason: str = ""
    note: str = ""
    by: int = 0  # The desk that decided, which may not be the one that has the alert
    at: datetime = field(default_factory=lambda: datetime.now().astimezone())


@st.cache_resource
def decisions() -> dict[int, Decision]:
    """The team's decisions that stand now, by alert ID, shared by all sessions until the app restarts."""
    return {}


@st.cache_resource
def history() -> list[tuple[int, Decision]]:
    """Every step of every decision with its alert ID, oldest first. Nothing is ever removed, for an audit."""
    return []


def earlier_decision(alert_id: int) -> Decision | None:
    """The last decision about an alert that no longer stands, if there is one."""
    now = decisions().get(alert_id)
    past = [decision for i, decision in history() if i == alert_id and decision is not now]
    past = [decision for decision in past if decision.verdict in ("escalated", "dismissed")]
    return past[-1] if past else None


def _my_desk() -> int:
    return st.session_state.get("desk", 0)


def decide(ids: list[int], verdict: str, reason: str = "", note: str = "") -> None:
    """Record one decision for some alerts, and remember what it replaces for an undo."""
    book, desk = decisions(), _my_desk()
    new = {i: Decision(verdict, reason, note.strip(), desk) for i in ids}

    st.session_state.decided = st.session_state.get("decided", 0) + 1
    st.session_state.made = {i: (book.get(i), decision) for i, decision in new.items()}

    book.update(new)
    history().extend(new.items())


def last_decisions() -> dict[int, Decision]:
    """The decisions that this session made last, as far as no colleague has changed them since."""
    book = decisions()
    made = st.session_state.get("made", {})
    return {i: decision for i, (_, decision) in made.items() if book.get(i) is decision}


def undo() -> list[int]:
    """Take back the last decisions of this session, and return their alerts."""
    book, desk, made, standing = decisions(), _my_desk(), st.session_state.get("made", {}), last_decisions()

    for i in standing:
        before, _ = made[i]
        if before:
            book[i] = before
        else:
            book.pop(i, None)

        history().append((i, Decision("undone", by=desk)))

    st.session_state.pop("made", None)
    return list(standing)


def reopen(alert_id: int) -> None:
    """Take back the decision about one alert, whoever made it."""
    desk = _my_desk()
    if decisions().pop(alert_id, None):
        history().append((alert_id, Decision("reopened", by=desk)))

    st.session_state.pop("made", None)


def verdict(transaction_id: int) -> str:
    """The state of an alert: "open" or the verdict of its decision."""
    decision = decisions().get(transaction_id)
    return decision.verdict if decision else "open"


def is_waiting(transaction_id: int) -> bool:
    """Tell whether an alert still needs a decision. One put aside for later does."""
    return verdict(transaction_id) in ("open", "later")


# --------------------------------------------------------------------------- Place in the app


def page(name: str):
    """One of the app's pages. Each session has its own, since Streamlit compares them by identity."""
    return st.session_state.pages[name]


def go(name: str, **params: str) -> None:
    """Open a page at the start of the next run, for callbacks, which can't switch pages themselves."""
    st.session_state.jump = (name, params)


def visit(alert_id: int, back: str) -> None:
    """Open an alert on its own page, with a way back to the page that it was chosen on."""
    st.session_state.came_from = back
    go("alert", id=str(alert_id))


def open_account(account: int) -> None:
    """Open an account in the drawer, with a fresh trail."""
    st.session_state.trail = [account]


def close_account() -> None:
    st.session_state.trail = []


def use_shortcuts() -> bool:
    """Tell whether single keys work in the queue. Speech input and stray keys are reasons to turn them off."""
    return st.session_state.get("shortcuts", st.context.cookies.get(SHORTCUTS_COOKIE) != "off")


def show_outcomes() -> bool:
    """Tell whether the simulation's true outcomes are switched on in the About dialog."""
    return st.session_state.get("outcomes", False)
