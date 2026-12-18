"""Capacity: whether the team keeps up, and what another team would change."""

import numpy as np
import pandas as pd

import streamlit as st

from aml.dashboard import data, store, ui, wording
from aml.dashboard.views import parts

TODAY = (data.DESKS, data.ALERTS_PER_DESK)  # Today's team: its analysts, and the alerts that each can review
SMALLEST_TEAM, LARGEST_TEAM, STEP = 5, 100, 5
TOP = 0.8  # The end of the vertical axis, as a share of the laundering


def page() -> None:
    ui.page_header("Capacity", "Can the team review every alert, and what would another team change?")
    budget = store.card()["alert_budget"]
    ui.view(keeping_up(store.alerts(), budget), "keeping-up")

    with st.container(key="planner", gap="medium"):
        st.html(
            '<h2>Plan another team</h2><p class="quiet">'
            f"Move a slider to compare a team with today's {data.DESKS} analysts.</p>"
        )

        team = _sliders()
        curve = team_curve(*team)
        chosen = curve[curve["budget"] == team[0] * team[1]].iloc[0]
        today = curve[curve["budget"] == budget].iloc[0]

        text, chart = st.columns([2, 3], gap="large")
        with text:
            ui.view(outcome(team, chosen, today), "plan")

        with chart:
            ui.view(catch_curve(curve, team[1], chosen, today), "curve")

    with st.expander("How these numbers are made"):
        st.markdown(
            f"{parts.BACKTEST}\n\n"
            f"The alert threshold is set on Sep {data.VALIDATION_DAY}, so that the alerts of that day fill "
            f"{1 - store.card()['headroom']:.0%} of the team's capacity. "
            "A larger team gets a lower threshold and more alerts. "
            f"For the team above, the threshold is {chosen['threshold']:.4f}. "
            f"Busier days than Sep {data.VALIDATION_DAY} can still go over."
        )


def _sliders() -> tuple[int, int]:
    """Choose a team: the number of analysts, and the alerts that each can review in a day."""
    with st.container(key="sliders"):
        left, middle, right = st.columns([3, 3, 2], gap="large", vertical_alignment="center")

        people = left.slider(
            "Analysts", SMALLEST_TEAM, LARGEST_TEAM, data.DESKS, step=STEP, key="people", persist_state="session"
        )

        each = middle.slider(
            "Alerts per analyst a day",
            10,
            50,
            data.ALERTS_PER_DESK,
            step=5,
            key="each",
            persist_state="session",
            help=f"{data.ALERTS_PER_DESK} a day leaves about {data.MINUTES_PER_ALERT} minutes for each alert.",
        )

        right.button(
            "Back to today's team",
            icon=":material/undo:",
            on_click=_today,
            disabled=(people, each) == TODAY,
            type="tertiary",
        )

    return people, each


def _today() -> None:
    st.session_state.people, st.session_state.each = TODAY


# ----------------------------------------------------------------------------------- Keeping up


def keeping_up(alerts: pd.DataFrame, budget: int) -> str:
    """Answer the first question in a sentence, then show the days against the team's capacity."""
    days = alerts["day"].value_counts().reindex(data.TEST_DAYS)
    title, text = _verdict(days, budget)

    most = max(days.max(), budget) * 1.02  # Leaves some room at the end of the longest bar
    limit = f'style="--limit:{budget / most:.4f}"'

    hours = data.alerts_by_hour(alerts).mean(axis=1)
    busiest = int(hours.idxmax())
    columns = "".join(_hour_bar(hour, count, hours.max()) for hour, count in hours.items())

    return f"""
    <section class="card lead">
      <div class="answer-text">
        <h2>{title}</h2>
        <p>{text}</p>
        <p class="quiet">{data.DESKS} analysts with {data.ALERTS_PER_DESK} alerts each can review {budget:,} a day.
          The average day had {days.mean():,.0f}.</p>
      </div>
      <figure>
        <figcaption>Alerts against capacity</figcaption>
        <ul class="days-bars" {limit}>{"".join(_day_bar(day, count, budget, most) for day, count in days.items())}</ul>
        <p class="limit-label" {limit}><span>Capacity {budget:,}</span></p>
      </figure>
      <figure>
        <figcaption>When alerts arrive, average of both days</figcaption>
        <ol class="hours" role="img" aria-label="Alerts by hour: {_hour_values(hours)}">{columns}</ol>
        <div class="hour-axis" aria-hidden="true">
          <span>0:00</span><span>6:00</span><span>12:00</span><span>18:00</span>
        </div>
        <p class="quiet">Busiest from {busiest}:00 to {busiest + 1}:00 with {hours.max():.0f} alerts.</p>
      </figure>
    </section>"""


def _verdict(days: pd.Series, budget: int) -> tuple[str, str]:
    """Say in a title and a sentence whether the days fit the team's capacity."""
    over = days[days > budget] - budget
    if over.empty:
        return "The team can review every alert", "Both days fit its capacity."

    analysts = int(np.ceil(over.max() / data.ALERTS_PER_DESK))
    work = f"a day's work for {wording.plural(analysts, 'analyst')}"

    if len(over) == len(days):
        amounts = wording.listing([f"{wording.weekday(day)} by {extra:,}" for day, extra in over.items()])
        return "Both days went over what the team can review", f"{amounts}. The worse one is {work}."

    [(day, extra)] = over.items()
    [(other, count)] = days[days <= budget].items()
    title = f"{wording.weekday(day)} went {wording.plural(extra, 'alert')} over what the team can review"
    return title, f"The extra alerts are {work}. {wording.weekday(other)} fit, with {budget - count:,} to spare."


def _day_bar(day: int, count: int, budget: int, most: float) -> str:
    over = max(count - budget, 0)
    extra = f'<i class="over" style="width:{100 * over / most:.2f}%"></i>' if over else ""
    return f"""
    <li data-tip="{count:,} alerts ({over:,} over capacity)" tabindex="0">
      <span>{wording.day_name(day)}</span>
      <div><i style="width:{100 * min(count, budget) / most:.2f}%"></i>{extra}</div>
      <b>{count:,}</b>
    </li>"""


def _hour_values(hours: pd.Series) -> str:
    return ", ".join(f"{count:.0f} at {hour}" for hour, count in hours.items())


def _hour_bar(hour: int, count: float, largest: float) -> str:
    tip = f"{hour:02d}:00 to {hour:02d}:59 with {count:.0f} alerts on average"
    return f"""
    <li class="{"top" if count == largest else ""}" data-tip="{tip}">
      <i style="height:{100 * count / largest:.1f}%"></i>
    </li>"""


# -------------------------------------------------------------------------------------- Planner


def team_curve(people: int, each: int) -> pd.DataFrame:
    """The results of every team size, with the chosen one and today's."""
    teams = np.arange(SMALLEST_TEAM, LARGEST_TEAM + 1, STEP) * each
    budgets = np.unique(np.r_[teams, people * each, store.card()["alert_budget"]])
    return store.capacity(tuple(budgets.tolist()), store.card()["headroom"])


def outcome(team: tuple[int, int], chosen: pd.Series, today: pd.Series) -> str:
    """Say what the chosen team would catch and review, and compare it with today's."""
    budget, right = chosen["budget"], chosen["precision"]

    values = {
        "Laundering caught": f"{chosen['found']:,}",
        "Alerts a day": f"{chosen['alerts_per_day']:,.0f}",
        "Alerts that are right": f"{right:.0%}",
    }

    notes = {
        "Laundering caught": f"of {chosen['laundering']:,} payments in two days",
        "Alerts a day": f"capacity {budget:,}",
        "Alerts that are right": _ratio(right),
    }

    days = dict(zip(data.TEST_DAYS, chosen["daily_alerts"]))
    fits = ". ".join(
        f"{wording.day_name(day)} {f'over by {count - budget:,}' if count > budget else 'fits'}"
        for day, count in days.items()
    )
    lesson = " More capacity also brings more alerts, so it doesn't remove the overrun."

    return f"""
    <div class="outcome">
      <h3>{team[0]} analysts would catch {chosen["recall"]:.0%} of the laundering</h3>
      <p>{_comparison(team, chosen, today)}</p>
      {ui.figures(values, notes)}
      <p class="quiet">{fits}.{lesson if max(days.values()) > budget else ""}</p>
    </div>"""


def _ratio(share: float) -> str:
    """Put a share into words that are not far off, e.g., about 1 in 4, or about 4 in 10."""
    if share == 0:
        return "none"
    if share > 0.95:
        return "nearly all"
    return f"about 1 in {1 / share:.0f}" if share < 0.3 else f"about {10 * share:.0f} in 10"


def _comparison(team: tuple[int, int], chosen: pd.Series, today: pd.Series) -> str:
    """Compare a team with today's, per day, and name the price of a higher workload.

    Different teams can have the same capacity, e.g., 20 with 50 alerts each.
    """
    if team == TODAY:
        return "This is today's team."

    caught = (chosen["found"] - today["found"]) / len(data.TEST_DAYS)
    work = chosen["alerts_per_day"] - today["alerts_per_day"]

    if chosen["budget"] == today["budget"]:
        text = f"They have the same capacity as today's {data.DESKS} analysts, so they would catch the same."
    else:
        text = (
            f"A day, that is about {abs(caught):.0f} laundering payments {'more' if caught >= 0 else 'fewer'} "
            f"than today, for {abs(work):,.0f} {'more' if work >= 0 else 'fewer'} alerts."
        )

    each = team[1]
    if each != data.ALERTS_PER_DESK:
        minutes = data.MINUTES_PER_ALERT * data.ALERTS_PER_DESK / each
        text += f" Each alert gets about {minutes:.0f} minutes instead of {data.MINUTES_PER_ALERT}."

    return text


def catch_curve(curve: pd.DataFrame, each: int, chosen: pd.Series, today: pd.Series) -> str:
    """Draw the share of laundering caught against the size of the team."""
    shown = curve[curve["budget"] <= LARGEST_TEAM * each]
    points = [_spot(row, each) for _, row in shown.iterrows()]
    line = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    hits = "".join(_hit(row, each) for _, row in shown.iterrows())

    marks = ""
    if today["budget"] <= LARGEST_TEAM * each:  # At another workload, this is not today's number of analysts
        marks += _mark(today, each, "Today" if each == data.ALERTS_PER_DESK else "Today's capacity", "now")
    if chosen["budget"] != today["budget"]:
        marks += _mark(chosen, each, "Your team", "you")

    grid = "".join(
        f'<div class="grid" style="top:{100 * (1 - share / TOP):.0f}%"><span>{share:.0%}</span></div>'
        for share in (0, 0.2, 0.4, 0.6, 0.8)
    )
    axis = "".join(f'<span style="left:{n}%">{n}</span>' for n in range(0, LARGEST_TEAM + 1, 20))

    return f"""
    <figure class="curve">
      <figcaption>Share of laundering caught, by number of analysts</figcaption>
      <div class="plot">
        {grid}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <polygon points="{points[0][0]:.2f},100 {line} {points[-1][0]:.2f},100"/>
          <polyline points="{line}"/>
        </svg>
        {hits}{marks}
      </div>
      <div class="axis" aria-hidden="true">{axis}</div>
    </figure>"""


def _spot(result: pd.Series, each: int) -> tuple[float, float]:
    """Where a result sits in the chart, in percent from the top left."""
    return 100 * result["budget"] / each / LARGEST_TEAM, 100 * (1 - result["recall"] / TOP)


def _hit(result: pd.Series, each: int) -> str:
    """An invisible column of the chart that shows its numbers under the pointer."""
    x, _ = _spot(result, each)
    catch = f"{result['budget'] / each:.0f} analysts catch {result['recall']:.0%}"
    tip = f"{catch} and get {result['alerts_per_day']:,.0f} alerts a day"
    return f'<i class="hit" style="left:{x:.2f}%" data-tip="{tip}"></i>'


def _mark(result: pd.Series, each: int, name: str, kind: str) -> str:
    x, y = _spot(result, each)
    side = "left" if x > 75 else "start" if x < 20 else "right"  # Keeps the label off both edges
    return f"""
    <div class="mark {kind} {side}" style="left:{x:.2f}%;top:{y:.2f}%">
      <span>{name} <b>{result["recall"]:.0%}</b></span>
    </div>"""
