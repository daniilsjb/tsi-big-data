"""How the app writes amounts, counts, and times. Nothing here knows about Streamlit.

No comma stands right next to a number, since it would blend with the ones inside, e.g., "$13,103, only".
"""

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------ Amounts and scores


def usd(amount: float) -> str:
    """An amount in US dollars, shortened from a million on, e.g., $30.6M."""
    if 0 < amount < 1:
        return "under $1"
    if amount >= 999_950_000:  # From here on, a millions figure would round to $1,000.0M
        return f"${amount / 1e9:,.2f}B"
    return f"${amount / 1e6:,.1f}M" if amount >= 1e6 else f"${amount:,.0f}"


def money(amount: float, currency: str) -> str:
    """An amount in its currency, with six decimals for Bitcoin, e.g., 0.051568 Bitcoin."""
    return f"{amount:,.{6 if currency == 'Bitcoin' else 2}f} {currency}"


def score(value: float) -> str:
    """A score to three significant digits, e.g., 0.0634. No alert comes near one below a thousandth."""
    if value < 0.001:
        return "under 0.001"
    return np.format_float_positional(value, precision=3, fractional=False, trim="-")


# --------------------------------------------------------------------------------- Counts and lists


def plural(n: int, noun: str) -> str:
    return f"{n:,} {noun}" if n == 1 else f"{n:,} {noun}s"


def listing(names: list[str]) -> str:
    """Join names the way a sentence does, e.g., ACH, Cash, and Wire."""
    if len(names) < 3:
        return " and ".join(names)
    return f"{', '.join(names[:-1])}, and {names[-1]}"


# -------------------------------------------------------------------------------------------- Times


def stamp(time: pd.Timestamp) -> str:
    """A time without its weekday, e.g., Sep 8 at 23:59."""
    return f"{time:%b} {time.day} at {time:%H:%M}"


def when(time: pd.Timestamp) -> str:
    """A time in full, e.g., Sat, Sep 10 at 15:05."""
    return f"{time:%a, %b} {time.day} at {time:%H:%M}"


def day_name(day: int) -> str:
    """Name a day of September 2022, e.g., Sat, Sep 10."""
    return f"{pd.Timestamp(2022, 9, day):%a, %b} {day}"


def long_day_name(day: int) -> str:
    """Name a day of September 2022 in full, e.g., Saturday, September 10."""
    return f"{pd.Timestamp(2022, 9, day):%A, %B} {day}"


def weekday(day: int) -> str:
    """The weekday of a day of September 2022, e.g., Saturday."""
    return f"{pd.Timestamp(2022, 9, day):%A}"


def duration(gap: pd.Timedelta) -> str:
    """A time span in minutes, or in hours from an hour and a half on, e.g., 44 minutes."""
    minutes = int(gap.total_seconds() // 60)
    return plural(minutes, "minute") if minutes < 90 else plural(round(minutes / 60), "hour")
