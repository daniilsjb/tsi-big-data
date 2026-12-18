"""One account in a drawer over the page, so that closing it returns to the same place."""

from html import escape

import pandas as pd

import streamlit as st

from aml.dashboard import data, store, ui, wording
from aml.dashboard.views import alerts

PAYMENTS = 12  # Payments listed at first
MORE_PAYMENTS = 48  # And added with each "Show more"
BAR = 3.2  # Height of the tallest bar of a day, in rem


def drawer() -> None:
    """Open the drawer if an account was chosen."""
    if st.session_state.get("trail"):
        _drawer()


def _close() -> None:
    store.close_account()
    st.session_state.pop("payments_shown", None)


@st.dialog("Account", width=760, position="right", on_dismiss=_close)
def _drawer() -> None:
    trail = st.session_state.trail
    account = trail[-1]
    history = store.account_history(account)

    def follow(act: str, arg: str) -> None:
        st.session_state.trail = [*trail, int(arg)]
        st.session_state.payments_shown = PAYMENTS

    if len(trail) > 1:
        st.button("Back to the previous account", icon=":material/arrow_back:", on_click=_back, type="tertiary")

    ui.view(profile(account, history), "account-view", follow)

    found = int(data.on_test_alert(history).sum())
    label = f"List its {wording.plural(found, 'alert')}" if found > 1 else "Find its alert"
    if found and st.button(label, icon=":material/list:"):
        alerts.show_account(*_name(account, history))
        _close()
        st.switch_page(store.page("alerts"))

    shown = st.session_state.get("payments_shown", PAYMENTS)
    st.html(payments(history, account, shown))

    if len(history) > shown and st.button(f"Show more of {len(history):,}", type="tertiary"):
        st.session_state.payments_shown = shown + MORE_PAYMENTS
        st.rerun(scope="fragment")


def _back() -> None:
    st.session_state.trail = st.session_state.trail[:-1]


def _name(account: int, history: pd.DataFrame) -> tuple[str, str]:
    """The bank and the ID of an account, from its own payments."""
    first = history.iloc[0]
    side = "from" if first["sender"] == account else "to"
    return first[f"{side}_bank"], first[f"{side}_account"]


# -------------------------------------------------------------------------------------- Profile


def profile(account: int, history: pd.DataFrame) -> str:
    """Say who the account is: its totals, its days, and the accounts on both sides of it."""
    bank, number = _name(account, history)
    itself = history["counterparty"] == account
    others = history[~itself]
    total = others.groupby("direction")["amount_in_usd"].sum()

    figures = {
        "Received": wording.usd(total.get("In", 0)),
        "Sent": wording.usd(total.get("Out", 0)),
        "Payments": f"{len(history):,}",
        "Alerts": f"{data.on_test_alert(history).sum()}",
    }

    moved = wording.usd(history.loc[itself, "amount_in_usd"].sum())
    count = wording.plural(int(itself.sum()), "payment")
    own = f'<p class="quiet">The sums leave out {count} to itself ({moved}).</p>' if itself.any() else ""

    sides = data.counterparties(history, account)
    first_seen = wording.when(history["timestamp"].iloc[0])

    return f"""
    <div class="profile">
      <h2><span class="id">{escape(number)}</span><small>Bank {escape(bank)} · first seen {first_seen}</small></h2>
      {ui.figures(figures)}{own}
      <section><h3>Payments by day</h3>{_days(data.daily_activity(history, account))}</section>
      <section class="sides">{_side("Paid it", sides["In"])}{_side("It paid", sides["Out"])}</section>
    </div>"""


def _days(activity: pd.DataFrame) -> str:
    """Draw each day's payments, received above the line and made below it."""
    largest = max(activity[["In", "Out"]].to_numpy().max(), 1)
    columns = "".join(_day(day, row, largest) for day, row in activity.iterrows())
    tallest = wording.plural(int(largest), "payment")

    return f"""
    <ol class="days">{columns}</ol>
    <p class="quiet key"><i class="in"></i>Received <i class="out"></i>Sent <i class="dot"></i>Day with an alert.
      The tallest bar is {tallest}.</p>"""


def _day(day: int, row: pd.Series, largest: int) -> str:
    money_in, money_out = wording.usd(row["In USD"]), wording.usd(row["Out USD"])
    tip = f"Sep {day}: {row['In']:.0f} in ({money_in}) and {row['Out']:.0f} out ({money_out})"
    return f"""
    <li tabindex="0" data-tip="{tip}" aria-label="{tip}">
      <i class="in" style="height:{BAR * row["In"] / largest:.2f}rem"></i>
      <i class="out" style="height:{BAR * row["Out"] / largest:.2f}rem"></i>
      <small class="{"alerted" if row["alerts"] else ""}">{day}</small>
    </li>"""


def _side(title: str, side: dict) -> str:
    """List the accounts on one side, those with alerts first, then the largest."""
    accounts, rest = side["accounts"], side["rest"]
    if not accounts:
        return f'<div><h3>{title}</h3><p class="quiet">No one on Sep 1-{max(data.TEST_DAYS)}.</p></div>'

    rows = "".join(_counterparty(entry) for entry in accounts)
    others = f"{wording.plural(rest['accounts'], 'more account')} ({wording.usd(rest['usd'])})"
    more = f'<p class="quiet">And {others}.</p>' if rest["accounts"] else ""
    total = len(accounts) + rest["accounts"]

    return f"""
    <div>
      <h3>{title} <span class="count">{total:,}</span></h3>
      <ul class="others">{rows}</ul>{more}
    </div>"""


def _counterparty(entry: dict) -> str:
    tag = f'<span class="tag">{wording.plural(entry["alerts"], "alert")}</span>' if entry["alerts"] else ""
    return f"""
    <li>
      <button data-act="account" data-arg="{entry["counterparty"]}">
        {ui.account_id(entry["counterparty_bank"], entry["counterparty_account"])}<b>{wording.usd(entry["usd"])}</b>
        <small>{wording.plural(entry["payments"], "payment")}</small>{tag}
      </button>
    </li>"""


# ------------------------------------------------------------------------------------- Payments


def payments(history: pd.DataFrame, account: int, shown: int) -> str:
    """List an account's payments, newest first."""
    latest = history.iloc[::-1].head(shown)
    rows = "".join(
        _payment(row, alerted, itself=row.counterparty == account)
        for row, alerted in zip(latest.itertuples(), data.on_test_alert(latest))
    )

    return f"""
    <div class="payments">
      <h3>Payments <span class="count">{len(history):,}</span></h3>
      <table class="table">
        <thead><tr><th>Time</th><th>Account</th><th>Format</th><th class="number">Amount</th><th></th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>"""


def _payment(row, alerted: bool, itself: bool) -> str:
    other = ui.account_id(row.counterparty_bank, row.counterparty_account)
    where = "Itself" if itself else f"{'In from' if row.direction == 'In' else 'Out to'} {other}"

    tags = ["Alert"] if alerted else []
    if store.show_outcomes() and row.is_laundering:
        tags.append("Laundering")

    return f"""
    <tr>
      <td>{wording.stamp(row.timestamp)}</td>
      <td>{where}</td>
      <td>{escape(row.payment_format)}</td>
      <td class="number">{wording.usd(row.amount_in_usd)}</td>
      <td>{" ".join(f'<span class="tag">{tag}</span>' for tag in tags)}</td>
    </tr>"""
