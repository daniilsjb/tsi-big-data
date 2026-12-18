"""Coverage: how much laundering the alerts catch, and what kind they miss."""

import pandas as pd

import streamlit as st

from aml.dashboard import data, store, ui
from aml.dashboard.views import parts

UNKNOWN = "No known scheme"
SCHEMES = {  # What each scheme looks like, and the links of its small drawing
    "Fan-out": ("One account pays many others.", "M6 16 34 5M6 16H34M6 16 34 27"),
    "Fan-in": ("Many accounts pay one account.", "M10 5 38 16M10 16H38M10 27 38 16"),
    "Gather-scatter": (
        "Many accounts pay one, which then pays many others.",
        "M6 5 22 16M6 27 22 16M22 16 38 5M22 16 38 27",
    ),
    "Scatter-gather": (
        "Money spreads over several accounts and meets again in one.",
        "M6 16 22 5M6 16 22 27M22 5 38 16M22 27 38 16",
    ),
    "Cycle": (
        "Money passes from account to account, back to where it started.",
        "M22 4 36 13M36 13 30 28M30 28H14M14 28 8 13M8 13 22 4",
    ),
    "Random": ("Money passes along a chain of accounts and does not return.", "M5 22 16 9M16 9 28 23M28 23 39 9"),
    "Bipartite": ("Separate payments between pairs of accounts.", "M8 5H36M8 16H36M8 27H36"),
    "Stack": ("Separate chains of two payments each.", "M6 8H22M22 8H38M6 24H22M22 24H38"),
    UNKNOWN: ("Laundering that fits none of the patterns below.", "M14 20 30 12"),
}


def page() -> None:
    ui.page_header("Coverage", "How much laundering do we catch, and what kind do we miss?")

    table = store.schemes(store.card()["threshold"]).replace({"typology": {"Untyped": UNKNOWN}})
    ui.view(summary(table), "coverage")
    ui.view(scheme_list(table), "schemes")

    sizes = table.loc[table["typology"] != UNKNOWN, "laundering"]
    with st.expander("How these numbers are made"):
        st.markdown(
            f"{parts.BACKTEST}\n\n"
            f"Caught means that the payment raised an alert for today's team of {data.DESKS} analysts. "
            "The schemes are the ones that the data names. "
            f"They have {sizes.min()} to {sizes.max()} payments each, so small differences between them mean little."
        )


def summary(table: pd.DataFrame) -> str:
    """Answer in a sentence, and show all laundering payments as one bar in three parts."""
    total, caught = int(table["laundering"].sum()), int(table["found"].sum())
    lone = int(table.loc[table["typology"] == UNKNOWN, "missed"].iloc[0])
    known = table[table["typology"] != UNKNOWN]
    known_share = known["found"].sum() / known["laundering"].sum()

    shares = (
        ("caught", caught, "Caught"),
        ("missed", int(known["missed"].sum()), "Missed, in a known scheme"),
        ("missed lone", lone, "Missed, in no known scheme"),
    )

    bar = "".join(
        f'<i class="{kind}" style="flex:{n}" data-tip="{label}: {n:,} ({n / total:.0%})"></i>'
        for kind, n, label in shares
    )
    legend = "".join(f'<li><i class="{kind}"></i><b>{n:,}</b><span>{label}</span></li>' for kind, n, label in shares)

    return f"""
    <section class="card lead cover">
      <div class="answer-text">
        <p class="hero">{caught / total:.0%}</p>
        <h2>of laundering payments raise an alert</h2>
        <p class="quiet">This assumes that every alert is reviewed, in a backtest on simulated data
          of {data.TEST_PERIOD}.</p>
      </div>
      <div class="split">
        <p>When laundering follows a known scheme, we catch <b>{known_share:.0%}</b>.
          Most of what we miss follows none: {lone} of {total - caught} payments.</p>
        <div class="whole" role="img" aria-label="{caught} of {total} laundering payments caught">{bar}</div>
        <ul class="legend">{legend}</ul>
      </div>
    </section>"""


def scheme_list(table: pd.DataFrame) -> str:
    """Compare the schemes, the most missed first, each with a drawing of its pattern."""
    largest = table["laundering"].max()
    rows = "".join(_scheme(row, largest) for row in table.iloc[::-1].itertuples())
    return f"""
    <section class="card schemes">
      <h2>What gets past us</h2>
      <p class="quiet">Laundering payments by scheme, the most missed first.
        <i class="caught"></i>Caught <i class="missed"></i>Missed</p>
      <ul>{rows}</ul>
    </section>"""


def _scheme(row, largest: int) -> str:
    text, drawing = SCHEMES[row.typology]
    width = 100 * row.laundering / largest
    tip = f"{row.typology}: {row.found} caught and {row.missed} missed"

    return f"""
    <li>
      <svg class="glyph" viewBox="0 0 44 32" aria-hidden="true">{glyph(drawing)}</svg>
      <div><b>{row.typology}</b><p class="quiet">{text}</p></div>
      <div class="whole" style="width:{width:.1f}%" data-tip="{tip}">
        <i class="caught" style="flex:{row.found}"></i><i class="missed" style="flex:{row.missed}"></i>
      </div>
      <span class="number"><b>{row.missed}</b> missed</span>
      <span class="number"><b>{row.recall:.0%}</b> caught</span>
    </li>"""


def glyph(path: str) -> str:
    """Draw a scheme: its links, with a dot for each account at their ends.

    Every link of the path is either "x y x y", or "x yHx" for a horizontal one.
    """
    ends = set()
    for link in path.split("M")[1:]:
        if "H" in link:
            start, x2 = link.split("H")
            x1, y1 = map(float, start.split())
            y2 = y1
        else:
            x1, y1, x2, y2 = map(float, link.split())

        ends |= {(x1, y1), (float(x2), y2)}

    dots = "".join(f'<circle cx="{x:g}" cy="{y:g}" r="3"/>' for x, y in sorted(ends))
    return f'<path d="{path}"/>{dots}'
