"""The money map: the payments around an alert, drawn from left to right in the order in which money moves."""

from dataclasses import dataclass
from html import escape
from typing import NamedTuple

import numpy as np
import pandas as pd

from aml.dashboard import data, wording

ROW = 3.25  # Height of one account, in rem
UNITS = 16  # The drawing's units for one rem


class Spot(NamedTuple):
    """Where the link to an account ends."""

    y: float  # In rem, from the line between the sender and the receiver
    alerted: bool
    usd: float


@dataclass
class Frame:
    """The size of the drawing, which its columns and the links between them share."""

    above: float  # From the top to the line between the sender and the receiver, in rem
    height: float
    largest: float  # The largest amount, which gets the thickest link

    @classmethod
    def around(cls, spots: list[Spot], amount: float) -> "Frame":
        heights = [spot.y for spot in spots] + [0.0]
        above = ROW / 2 - min(heights)
        return cls(above, above + max(heights) + ROW / 2, max([spot.usd for spot in spots] + [amount]))

    def links(self, left: list[Spot], right: list[Spot], label: str = "") -> str:
        """Draw the links of one gap: from the accounts on its left to the line, and from there to its right."""
        curves = [(spot.y, 0.0, spot) for spot in left] + [(0.0, spot.y, spot) for spot in right]
        curves.sort(key=lambda curve: curve[2].alerted)  # Alerts on top

        paths, tips = [], []
        for start, end, spot in curves:
            kind = "alerted" if spot.alerted else ""
            width = 1.5 + 3.5 * np.sqrt(spot.usd / self.largest)
            y1, y2 = UNITS * (self.above + start), UNITS * (self.above + end)
            curve = f"M0 {y1:.1f}C50 {y1:.1f} 50 {y2:.1f} 100 {y2:.1f}"

            paths.append(f'<path class="{kind}" stroke-width="{width:.1f}" d="{curve}"/>')
            tips.append(f'<i class="{kind}" style="top:{self.above + end:.3f}rem"></i>')

        box = f"0 0 100 {UNITS * self.height:.1f}"
        return f"""
        <div class="gap">
          <svg viewBox="{box}" preserveAspectRatio="none" aria-hidden="true">{"".join(paths)}</svg>
          {"".join(tips)}{label}
        </div>"""


def draw(alert: pd.Series, flow: dict) -> str:
    """Draw what `data.money_map` collected.

    Each column of accounts is centered on the line between the sender and the receiver. The
    columns have a fixed width, and the links between them stretch with the page.
    """
    names = {alert["sender"]: "the sender", alert["receiver"]: "the receiver"}

    payers, payer_spots = _column(flow["payers"], names)
    payees, payee_spots = _column(flow["payees"], names)
    senders, sender_spots = _around(flow["other_payers"], names)
    receivers, receiver_spots = _around(flow["other_payees"], names)

    frame = Frame.around(payer_spots + payee_spots + sender_spots + receiver_spots, alert["amount_in_usd"])

    sender = _party("Sender", alert["sender"], alert["from_bank"], alert["from_account"])
    receiver = _party("Receiver", alert["receiver"], alert["to_bank"], alert["to_account"])

    payment = Spot(0.0, True, alert["amount_in_usd"])
    middle = frame.links(sender_spots, [payment, *receiver_spots], _amount(alert, flow["repeats"], frame))
    note = " This account paid itself." if alert["sender"] == alert["receiver"] else ""

    return f"""
    <section class="card flow">
      <h3>Where the money moved</h3>
      <div class="heads">
        <span>Paid the sender</span>
        <span>{"Also paid the receiver" if senders else ""}</span>
        <span>{"Also paid by the sender" if receivers else ""}</span>
        <span>Paid by the receiver</span>
      </div>
      <div class="map" style="--axis:{frame.above:.3f}rem;height:{frame.height:.3f}rem">
        <div class="nodes">{payers or _nothing("No money in during", "the 24 hours before")}</div>
        {frame.links(payer_spots, [])}
        <div class="nodes">{sender}{senders}</div>
        {middle}
        <div class="nodes">{receiver}{receivers}</div>
        {frame.links([], payee_spots)}
        <div class="nodes">{payees or _nothing(*_no_money_out(alert["timestamp"]))}</div>
      </div>
      <p class="quiet key">
        <i class="alerted"></i>Alert on {data.TEST_PERIOD}
        <i></i>Other payment, up to 24 hours before on the left, or after on the right.{note}
      </p>
      {_left_out(flow["left_out"])}
    </section>"""


def _left_out(sides: dict) -> str:
    """Name the payments of the two accounts that the drawing has no place for."""
    names = {
        "between": ("more payment", "from the sender to the receiver"),
        "sent": ("other payment", "from the sender"),
        "received": ("other payment", "to the receiver"),
    }

    parts = [
        f"{wording.plural(sides[side]['payments'], noun)} {where} ({wording.usd(sides[side]['usd'])})"
        for side, (noun, where) in names.items()
        if sides[side]["payments"]
    ]

    return f'<p class="quiet">Not drawn, within 24 hours: {wording.listing(parts)}.</p>' if parts else ""


def _no_money_out(time: pd.Timestamp) -> tuple[str, str]:
    """Say how long the receiver kept the money, as far as the data can tell."""
    if time + data.DAY <= data.END:
        return "No money out in", "the 24 hours after"
    return "No money out by", f"the end of Sep {max(data.TEST_DAYS)}"


def _nothing(*lines: str) -> str:
    return f'<p class="nothing">{"<br>".join(lines)}</p>'


def _amount(alert: pd.Series, repeats: int, frame: Frame) -> str:
    """Label the alert's own link with its amount."""
    usd = wording.usd(alert["amount_in_usd"])
    more = f"<small>+{wording.plural(repeats, 'more alert')}</small>" if repeats else ""
    return f'<div class="amount" style="top:{frame.above:.3f}rem"><b>{usd}</b>{more}</div>'


def _party(role: str, account: int, bank: str, number: str) -> str:
    """Draw the sender or the receiver, always in the middle of its column."""
    return f"""
    <button class="node party" style="top:var(--axis)" data-act="account" data-arg="{account}"
      data-tip="Open account {escape(bank)}/{escape(number)}">
      <small>{role}</small><span class="id">{escape(number)}</span><small>Bank {escape(bank)}</small>
    </button>"""


def _column(side: dict, names: dict) -> tuple[str, list[Spot]]:
    """Stack accounts evenly around the middle, with the rest of them in the last place."""
    entries = _entries(side)
    top = -(len(entries) - 1) / 2
    return _place(entries, [(top + i) * ROW for i in range(len(entries))], names)


def _around(side: dict, names: dict) -> tuple[str, list[Spot]]:
    """Place accounts below and above the middle in turn, since the middle is taken."""
    entries = _entries(side)
    heights = [(i // 2 + 1.15) * (1 if i % 2 == 0 else -1) * ROW for i in range(len(entries))]
    return _place(entries, heights, names)


def _entries(side: dict) -> list[dict]:
    rest = side["rest"]
    return side["accounts"] + ([{**rest, "counterparty": None}] if rest["accounts"] else [])


def _place(entries: list[dict], heights: list[float], names: dict) -> tuple[str, list[Spot]]:
    """Draw accounts at their heights, and return where the links to them end."""
    nodes = [_node(entry, y, names) for entry, y in zip(entries, heights)]
    spots = [Spot(y, entry["alerts"] > 0, entry["usd"]) for entry, y in zip(entries, heights)]
    return "".join(nodes), spots


def _node(entry: dict, y: float, names: dict) -> str:
    style = f'style="top:calc(var(--axis) + {y:.3f}rem)"'
    usd = wording.usd(entry["usd"])
    if entry["counterparty"] is None:
        return f'<p class="node rest" {style}><b>{usd}</b><small>{entry["accounts"]:,} more</small></p>'

    bank, number = entry["counterparty_bank"], entry["counterparty_account"]
    who = f" ({names[entry['counterparty']]})" if entry["counterparty"] in names else ""
    what = f"{wording.plural(entry['payments'], 'payment')} with {wording.plural(entry['alerts'], 'alert')}"
    tip = escape(f"{bank}/{number}{who}. {what}. Click to open.")
    times = f" <small>in {entry['payments']}</small>" if entry["payments"] > 1 else ""

    return f"""
    <button class="node {"alerted" if entry["alerts"] else ""}" {style}
      data-act="account" data-arg="{entry["counterparty"]}" data-tip="{tip}">
      <b>{usd}{times}</b><span class="id">{escape(number)}</span>
    </button>"""
