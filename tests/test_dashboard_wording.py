"""Tests of how the dashboard writes amounts, counts, and times."""

import pandas as pd

import pytest

from aml.dashboard import wording


@pytest.mark.parametrize(
    ("amount", "text"),
    [
        (0, "$0"),
        (0.5, "under $1"),
        (4831, "$4,831"),
        (30_574_192, "$30.6M"),
        (999_990_000, "$1.00B"),
        (1_340_000_000, "$1.34B"),
    ],
)
def test_usd_stays_short_and_never_rounds_a_payment_to_nothing(amount, text):
    assert wording.usd(amount) == text


def test_listing_uses_the_oxford_comma():
    assert wording.listing(["ACH"]) == "ACH"
    assert wording.listing(["ACH", "Wire"]) == "ACH and Wire"
    assert wording.listing(["ACH", "Cash", "Wire"]) == "ACH, Cash, and Wire"


@pytest.mark.parametrize(("minutes", "text"), [(1, "1 minute"), (89, "89 minutes"), (90, "2 hours"), (600, "10 hours")])
def test_duration_changes_to_hours_where_minutes_get_long(minutes, text):
    assert wording.duration(pd.Timedelta(minutes=minutes)) == text


def test_times_are_written_without_padding():
    time = pd.Timestamp("2022-09-08 23:59")

    assert wording.stamp(time) == "Sep 8 at 23:59"
    assert wording.when(time) == "Thu, Sep 8 at 23:59"
    assert (wording.day_name(8), wording.long_day_name(8)) == ("Thu, Sep 8", "Thursday, September 8")
