# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Data Value Chain of AMLworld Transactions
#
# This notebook builds a _data value chain_, a series of activities that turn data into value
# ([Curry, 2016](https://doi.org/10.1007/978-3-319-21569-3_3)), for an alert triage system. The chain follows IBM's AMLworld transactions from
# HI-Small, the smallest file with a higher share of laundering, to the alerts that anti-money
# laundering (AML) analysts review each day.
#
# The product and its targets come from the earlier exploratory analysis. A team of 40 analysts
# reviews 25 alerts each a day, so it can review 1,000 alerts a day. The chain succeeds if, on
# every test day:
#
# - the alerts stay within the 1,000 that the team can review,
# - they contain at least 50% of the laundering,
# - and each laundering transaction found costs at most 1.42 analyst-hours, the team's daily hours
#   divided by half of the laundering on a mean day.
#
# The chain has five stages, and each builds on the ones before it:
#
# | Stage          | Question                   | Output                    | Value         |
# | -------------- | -------------------------- | ------------------------- | ------------- |
# | Acquisition    | Do we have the right data? | Verified and typed table  | Provenance    |
# | Cleaning       | Can we trust it?           | Valid transactions        | Trust         |
# | Transformation | Can we use it?             | Enriched table            | Comparability |
# | Analysis       | What should we know?       | Risk table                | Knowledge     |
# | Decision       | What should we do?         | Threshold and alert queue | Action        |

# %% [markdown]
# ## Setup
#
# This notebook uses standard data processing libraries:

# %%
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# %% [markdown]
# We define shared visualization settings for consistent plots:

# %%
LAUNDERING_COLOR = "#eb6834"
NEUTRAL_COLOR = "#52514e"
SHADE_COLOR = "#f1f0ec"

plt.rcParams.update({
    "figure.dpi": 100,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e4e3df",
    "axes.axisbelow": True,
    "axes.titlepad": 12,
})

# %% [markdown]
# Selected plots are also saved as PDF files in `reports/figures`. The files carry no creation
# date, so that a file only changes when its plot does:

# %%
FIGURES_DIR = Path("../reports/figures")


def save_figure(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})


# %% [markdown]
# ## 1. Measuring value
#
# Each stage is judged by its _recall at capacity_: the share of the laundering that the analysts
# would find on two held-out test days by reviewing their 1,000 transactions a day. The test days
# are September 9 and 10, the last two days of normal activity: the file continues to day 18, but
# the cleaning removes the later days. Nothing in the chain learns from the test days.
#
# No stage before the analysis learns from the laundering labels, with two exceptions in the
# transformation: the edges of the amount bands and the length of the warm-up period. Both use
# rates from before the test days and are flagged where they're set.

# %%
# Number of analysts in the team.
ANALYSTS = 40

# Alerts that one analyst reviews in a day.
ALERTS_PER_ANALYST = 25

# Hours that one analyst works in a day.
HOURS_PER_ANALYST = 8

# Alerts that the team reviews in a day.
CAPACITY = ANALYSTS * ALERTS_PER_ANALYST

# Minimum share of the laundering that the team must find.
RECALL_TARGET = 0.5

# Maximum analyst-hours for each laundering transaction that the team finds.
HOURS_TARGET = 1.42

# Days of September 2022 that measure the result.
TEST_DAYS = [9, 10]

# %% [markdown]
# The test reviews the 1,000 highest-scored transactions of each test day and returns the share of
# the laundering they contain. Ties are broken at random with a fixed seed, so every run gives the
# same result:


# %%
def recall_at_capacity(rows: pd.DataFrame, scores: pd.Series) -> float:
    day = rows["timestamp"].dt.day
    in_test = day.isin(TEST_DAYS)
    tie = np.random.default_rng(2026).random(in_test.sum())

    ranked = rows.loc[in_test, ["is_laundering"]].assign(day=day, score=scores, tie=tie)
    ranked = ranked.sort_values(["score", "tie"], ascending=False)
    reviewed = ranked.groupby("day").head(CAPACITY)
    return reviewed["is_laundering"].sum() / ranked["is_laundering"].sum()


# %% [markdown]
# The recall of each rule goes on a _ladder_, a list of recalls that the final section compares:

# %%
ladder: dict[str, float] = {}


def record_recall(rows: pd.DataFrame, scores: pd.Series, rule: str) -> None:
    ladder[rule] = recall_at_capacity(rows, scores)
    print(f"{rule}: {ladder[rule]:.1%}")


# %% [markdown]
# ## 2. Acquisition
#
# Acquisition ensures that the chain always starts from the same data. The chain needs one file,
# the HI-Small transactions, which we download from version 8 of the Kaggle dataset:

# %%
os.environ.setdefault("KAGGLEHUB_CACHE", str(Path("../data/raw/kagglehub").resolve()))
import kagglehub

dataset = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/versions/8"
path = Path(kagglehub.dataset_download(dataset, path="HI-Small_Trans.csv"))

# %% [markdown]
# We verify the file against a SHA-256 checksum, so that every number refers to one exact file:

# %%
with open(path, "rb") as f:
    checksum = hashlib.file_digest(f, "sha256").hexdigest()

if checksum != "b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040":
    raise ValueError("HI-Small_Trans.csv isn't the version this notebook was written for")

size = path.stat().st_size / 1e6
print(f"File size: {size:,.0f} MB")

# %% [markdown]
# We load it with the explicit schema of the EDA, because the header repeats `Account` and bank
# IDs carry leading zeros:

# %%
column_names = [
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
]

dtypes = {
    "from_bank": str,
    "from_account": str,
    "to_bank": str,
    "to_account": str,
    "receiving_currency": "category",
    "payment_currency": "category",
    "payment_format": "category",
    "is_laundering": bool,
}

transactions = pd.read_csv(
    path,
    header=0,
    names=column_names,
    dtype=dtypes,
    parse_dates=["timestamp"],
    date_format="%Y/%m/%d %H:%M",
)

# %%
transactions.head(3)

# %%
transactions.info()

# %% [markdown]
# ### 2.1. Value: provenance
#
# Every later number traces back to a known file. The data is synthetic, so it contains no
# personal data, and its license, CDLA-Sharing 1.0, permits use and sharing. Recall can't show
# this value, because random review, the best that raw data allows, finds almost none of the
# laundering:

# %%
scores = pd.Series(1.0, index=transactions.index)
record_recall(transactions, scores, "Acquisition: random review")

# %% [markdown]
# ## 3. Cleaning
#
# Cleaning establishes whether the data can be trusted. We check the file for missing, invalid,
# and misplaced rows:

# %%
amounts = transactions[["amount_paid", "amount_received"]]
non_positive = (amounts <= 0).any(axis=1)

currencies = transactions[["payment_currency", "receiving_currency"]].astype(str)
same_currency = currencies["payment_currency"] == currencies["receiving_currency"]
amounts_differ = same_currency & (amounts["amount_paid"] != amounts["amount_received"])

out_of_order = transactions["timestamp"].diff() < pd.Timedelta(0)
in_tail = transactions["timestamp"].dt.day > 10

# %%
quality_checks = {
    "Missing values": (transactions.isna().sum().sum(), "None needed"),
    "Non-positive amounts": (non_positive.sum(), "None needed"),
    "Same currency, different amounts": (amounts_differ.sum(), "None needed"),
    "Exact duplicate rows": (transactions.duplicated().sum(), "Keep: plausible repeats"),
    "Out-of-order rows": (out_of_order.sum(), "Sort by time"),
    "Transactions after day 10": (in_tail.sum(), "Remove"),
}

pd.DataFrame.from_dict(quality_checks, orient="index", columns=["violations", "action"])

# %% [markdown]
# The file passes the basic checks, and its 9 exact duplicates are plausible repeats. However,
# almost half of the rows are out of order, and the transactions of days 11-18, the _tail_, are
# mostly laundering. The generator lets laundering schemes finish after normal activity has
# stopped, so the tail holds only their ends:

# %%
daily_rate = transactions.groupby(transactions["timestamp"].dt.day)["is_laundering"].mean()

fig, ax = plt.subplots(figsize=(6.3, 2.2), layout="constrained")
ax.plot(daily_rate.index, daily_rate, color=LAUNDERING_COLOR, marker="o", linewidth=2)

ax.axvspan(10.5, 18.5, color=SHADE_COLOR, zorder=0)
ax.text(11, 0.0015, "Days 11–18, removed")

ax.set_yscale("log")
ax.yaxis.set_major_formatter(lambda y, _: f"{y * 100:g}%")
ax.set_xticks(daily_rate.index)
ax.set_xlim(0.5, 18.5)

ax.set_xlabel("Day of September 2022")
ax.set_ylabel("Laundering rate")
ax.set_title("Laundering rate per day, before cleaning")

save_figure(fig, "p2-chain-daily-rate")
plt.show()

# %% [markdown]
# The dataset's creator considers only September 1-10 to be real data, as stated in a
# [Kaggle discussion](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/discussion/427517),
# so we remove the tail to avoid overly optimistic results. We also sort the rows by time,
# because the transformation computes account history in row order:

# %%
tail = transactions[in_tail]
clean = transactions[~in_tail].sort_values("timestamp", kind="stable").reset_index(drop=True)

# %%
removed_rows = len(tail) / len(transactions)
removed_laundering = tail["is_laundering"].sum() / transactions["is_laundering"].sum()

print(f"Total rows removed: {removed_rows:.2%}")
print(f"Laundering removed: {removed_laundering:.1%}")

# %% [markdown]
# ### 3.1. Value: trust
#
# Every later rate describes normal activity. The test days lose no rows, so random review stays
# just as weak, but the analysis shows how much the cleaning protects the final result:

# %%
scores = pd.Series(1.0, index=clean.index)
record_recall(clean, scores, "Cleaning: random review")

# %% [markdown]
# ## 4. Transformation
#
# Transformation makes transactions comparable and relates them through their accounts. It adds
# attributes to a shallow copy of the clean table, which stays as it is. Several steps need the
# day of each transaction and whether it comes before the test days:

# %%
enriched = clean.copy(deep=False)

day = enriched["timestamp"].dt.day.rename("day")
before_test = day < min(TEST_DAYS)

# %% [markdown]
# ### 4.1. Amounts and currencies
#
# A better strategy than random review might be to review the largest transactions first.
# However, amounts come in 15 currencies, so a large payment in yen can't be compared with one in
# US dollars:

# %%
payment_currency = enriched["payment_currency"].astype(str)
receiving_currency = enriched["receiving_currency"].astype(str)

all_currencies = set(payment_currency.unique()) | set(receiving_currency.unique())
sorted(all_currencies)

# %% [markdown]
# The dataset has no exchange rates, but its cross-currency transactions record both sides of an
# exchange. Each currency's rate is estimated as the median of its exchanges into US dollars
# before the test days:

# %%
into_usd = before_test & (receiving_currency == "US Dollar") & (payment_currency != "US Dollar")
quotes = enriched["amount_received"] / enriched["amount_paid"]

usd_rates = quotes[into_usd].groupby(payment_currency[into_usd]).median()
usd_rates["US Dollar"] = 1.0

# %%
usd_rates.sort_values(ascending=False).round(5)

# %% [markdown]
# These are the simulation's own rates, e.g., a euro costs 1.17 USD and a bitcoin about 11,900
# USD. We convert both sides of every transaction into USD:

# %%
paid_rates = payment_currency.map(usd_rates)
received_rates = receiving_currency.map(usd_rates)

enriched["amount_paid_in_usd"] = enriched["amount_paid"] * paid_rates
enriched["amount_received_in_usd"] = enriched["amount_received"] * received_rates
assert enriched[["amount_paid_in_usd", "amount_received_in_usd"]].notna().all(axis=None)

# %% [markdown]
# The two converted sides of a cross-currency transaction should now agree. We check their ratio
# on the test days, which the rates haven't seen:

# %%
cross_currency = (payment_currency != receiving_currency) & ~before_test
agreement = enriched["amount_received_in_usd"] / enriched["amount_paid_in_usd"]
agreement[cross_currency].quantile([0.01, 0.5, 0.99]).round(3)

# %% [markdown]
# The rates hold, since the two sides of 98% of cross-currency transactions agree to within 1.5%.
# Converted, the amounts of currencies with very different values fall on one scale, as shown for
# three of them:

# %%
currency_colors = {"Yen": "#6250d6", "US Dollar": "#eda100", "Bitcoin": "#008300"}
bins = np.geomspace(1e-6, 1e13, 90)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True, layout="constrained")

for currency, color in currency_colors.items():
    currency_rows = enriched[enriched["payment_currency"] == currency]
    original, _ = np.histogram(currency_rows["amount_paid"], bins)
    in_usd, _ = np.histogram(currency_rows["amount_paid_in_usd"], bins)

    axes[0].stairs(original / len(currency_rows), bins, color=color, linewidth=2, label=currency)
    axes[1].stairs(in_usd / len(currency_rows), bins, color=color, linewidth=2)

axes[0].set_xscale("log")
axes[1].set_xscale("log")
axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

axes[0].set_xlabel("Amount paid, in original currency")
axes[1].set_xlabel("Amount paid, in USD")
axes[0].set_ylabel("Share of the currency's transactions")
axes[0].legend(frameon=False)
fig.suptitle("Amounts before and after currency conversion")

plt.show()

# %% [markdown]
# In their own currencies, the amounts of bitcoin and yen payments lie about seven orders of
# magnitude apart. In USD, the three distributions almost coincide.

# %% [markdown]
# Amounts can now be compared across currencies, so we group the USD amounts into seven _amount
# bands_. The edges at 5K and 20K follow jumps in the laundering rate of the reference days,
# which the analysis shows. This is one of the two uses of labels before the analysis. The other
# edges are powers of ten:

# %%
band_edges = [0, 100, 1e3, 5e3, 2e4, 1e5, 1e7, np.inf]
band_labels = ["<100", "100–1K", "1K–5K", "5K–20K", "20K–100K", "100K–10M", ">10M"]
enriched["amount_band"] = pd.cut(enriched["amount_paid_in_usd"], band_edges, labels=band_labels)

# %% [markdown]
# Extreme amounts stay in the outer bands, so they need no separate treatment:

# %%
largest = enriched["amount_paid_in_usd"].max() / 1e9
print(f"Largest amount: {largest:.1f} billion USD")

enriched["amount_band"].value_counts(sort=False)

# %% [markdown]
# About three quarters of the transactions are under 5K USD, and 23,128 are over 10M.

# %% [markdown]
# ### 4.2. Account history
#
# Amounts describe each transaction in isolation, but laundering schemes span many transactions,
# so each transaction is also described by the past of its accounts. Account IDs are unique only
# within a bank, so we number the (bank, account ID) pairs. Senders and receivers are numbered
# together, so that an account has the same number on both sides:

# %%
sender_pairs = pd.MultiIndex.from_frame(enriched[["from_bank", "from_account"]])
receiver_pairs = pd.MultiIndex.from_frame(enriched[["to_bank", "to_account"]])
numbers, accounts = sender_pairs.append(receiver_pairs).factorize()

n = len(enriched)
enriched["sender"] = numbers[:n]
enriched["receiver"] = numbers[n:]
print(f"Accounts: {len(accounts):,}")

# %% [markdown]
# Three attributes follow from the past of the accounts:
#
# - **First payment:** the sender has never paid this receiver before.
# - **Receiver history:** how many distinct accounts have paid the receiver before.
# - **Sender history:** how many distinct accounts the sender has paid before.
#
# Timestamps have a resolution of one minute, so the order of transactions within a minute is
# unknown. Therefore, only earlier minutes count as history. We start by flagging the _first
# payments_:

# %%
first_minute = enriched.groupby(["sender", "receiver"])["timestamp"].transform("min")
enriched["first_payment"] = enriched["timestamp"] == first_minute

# %% [markdown]
# The following function counts the distinct counterparties of each account before each row and
# keeps the lowest count within each minute, so that only earlier minutes count. It groups the
# counts into levels of 0, 1, 2-5, 6-20, and over 20, which are finest at the low end, where a
# lack of history stands out. Self-transfers get a level of their own:


# %%
def history_level(rows: pd.DataFrame, side: str) -> pd.Series:
    links = rows.loc[rows["sender"] != rows["receiver"], ["timestamp", "sender", "receiver"]]
    new_link = ~links.duplicated(["sender", "receiver"])

    running = new_link.groupby(links[side]).cumsum() - new_link
    counts = running.groupby([links[side], links["timestamp"]]).transform("min")

    levels = [-1, 0, 1, 5, 20, np.inf]
    labels = ["0", "1", "2–5", "6–20", ">20"]
    history = pd.cut(counts.reindex(rows.index), levels, labels=labels)
    return history.cat.add_categories("self").fillna("self")


# %%
enriched["receiver_history"] = history_level(enriched, "receiver")
enriched["sender_history"] = history_level(enriched, "sender")

enriched[["receiver_history", "sender_history"]].apply(pd.Series.value_counts, sort=False)

# %% [markdown]
# Most transactions go to a receiver with 2-5 earlier senders, while sender histories spread wider.
# The 590,819 self-transfers form their own level.

# %% [markdown]
# ### 4.3. Periods
#
# Account history starts out empty, so many payments on the first days only look like first
# payments:

# %%
first_payments = enriched[enriched["first_payment"] & before_test]
first_payments.groupby(day)["is_laundering"].agg(["size", "mean"]).round(4)

# %% [markdown]
# First payments fall from about 690,000 on day 1 to about 20,000 a day from day 3. From day 4,
# their laundering rate stays near 2%, against 0.04-0.17% on days 1-2, so days 1-3 serve as a
# _warm-up_ that only builds history. This is the second use of labels before the analysis.
# The remaining days are split so that each period serves one purpose:
#
# - **Warm-up**, days 1-3: the account history is built here.
# - **Reference**, days 4-7: the laundering rates are measured here.
# - **Calibration**, day 8: the alert threshold is set here.
# - **Test**, days 9-10: the result is measured here.

# %%
period_names = ["warm-up", "reference", "calibration", "test"]
enriched["period"] = pd.cut(day, [0, 3, 7, 8, 10], labels=period_names)

# %%
enriched.groupby("period")["is_laundering"].agg(transactions="size", laundering="sum")

# %% [markdown]
# Each period keeps 539-1,906 laundering transactions, which is enough to measure the rates, the
# threshold, and the recall separately.

# %% [markdown]
# The account numbers replace the IDs, and the received side repeats the paid one once both are
# in USD, so dropping them leaves the enriched table:

# %%
id_columns = ["from_bank", "from_account", "to_bank", "to_account"]
unused = id_columns + ["amount_received", "receiving_currency", "amount_received_in_usd"]
enriched = enriched.drop(columns=unused)
enriched = enriched.rename(columns={"amount_paid_in_usd": "amount_in_usd"})

# %%
enriched.tail()

# %%
enriched.info()

# %% [markdown]
# ### 4.4. Value: comparability
#
# All amounts are in US dollars, every transaction carries the past of its accounts, and each
# belongs to a period. However, the chain still doesn't know what laundering looks like, so it
# can only apply the rule suggested at the start of the transformation and review the largest
# amounts first:

# %%
scores = enriched["amount_in_usd"]
record_recall(enriched, scores, "Transformation: largest USD amounts")

# %% [markdown]
# ## 5. Analysis
#
# Analysis learns what laundering looks like from the reference days, days 4-7:

# %%
reference = enriched[enriched["period"] == "reference"]
overall_rate = reference["is_laundering"].mean()
print(f"Laundering rate on the reference days: {overall_rate:.2%}")

# %% [markdown]
# ### 5.1. Segments
#
# We aggregate the transactions into _segments_ of similar transactions and measure the
# laundering rate of each. For a readable heatmap, these segments combine three factors, while
# the risk scores below use five. Segments with fewer than 100 transactions give unreliable rates,
# so we leave them out:

# %%
keys = ["first_payment", "payment_format", "amount_band"]
segments = reference.groupby(keys, observed=False)["is_laundering"].agg(["size", "mean"])
segment_rates = segments["mean"].where(segments["size"] >= 100)

# %% [markdown]
# The heatmap labels the rates of at least 0.5%, and its gray cells hold too few transactions to
# measure:

# %%
risk_colors = plt.get_cmap("Oranges").with_extremes(bad="#d9d8d3")
risk_norm = LogNorm(vmin=1e-4, vmax=0.5)

fig, axes = plt.subplots(2, 1, figsize=(6.3, 4.6), sharex=True, layout="constrained")

for ax, is_first, title in zip(axes, [False, True], ["Repeat payments", "First payments"]):
    grid = segment_rates.loc[is_first].unstack("amount_band")
    image = ax.imshow(grid.clip(lower=1e-4), cmap=risk_colors, norm=risk_norm, aspect="auto")

    ax.set_xticks(range(len(band_labels)), band_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(grid)), grid.index)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.set_title(title)

    for row, column in np.argwhere(grid >= 0.005):
        rate = grid.iloc[row, column]
        color = "white" if rate >= 0.02 else "black"
        ax.text(column, row, f"{rate:.1%}", ha="center", va="center", fontsize=8, color=color)

fig.colorbar(image, ax=axes, label="Laundering rate", format=lambda y, _: f"{y * 100:g}%")

axes[1].set_xlabel("Amount (USD)")
fig.suptitle("Laundering rate by payment format and amount, reference days")

save_figure(fig, "p2-chain-segment-rates")
plt.show()

# %% [markdown]
# Repeat payments stay under 0.5% in every measured segment, while first payments hold the hot
# spots. Among first payments, ACH payments of 5K-20K USD stand out, as 38.3% of them are
# laundering, which is over 300 times the overall rate.
#
# The amount bands have edges at 5K and 20K because the rate of first ACH payments changes the
# most there:

# %%
first_ach = reference[reference["first_payment"] & (reference["payment_format"] == "ACH")]
narrow_bands = pd.cut(first_ach["amount_in_usd"], [0, 1e3, 3e3, 5e3, 1e4, 2e4, 3e4, 1e5])
first_ach.groupby(narrow_bands, observed=False)["is_laundering"].agg(["size", "mean"]).round(3)

# %% [markdown]
# The rate jumps from under 2% to about 30% at 5K and falls back to about 3% above 20K. First
# payments make up a small share of the transactions but most of the laundering:

# %%
share_of_transactions = reference["first_payment"].mean()
share_of_laundering = reference.loc[reference["is_laundering"], "first_payment"].mean()

print(f"First payments, share of transactions: {share_of_transactions:.1%}")
print(f"First payments, share of laundering: {share_of_laundering:.1%}")

# %% [markdown]
# ### 5.2. Risk scores
#
# A transaction's _risk score_ is the laundering rate of its segment. Small segments give
# unreliable rates, so each rate is pulled toward the overall rate of the reference days, as if
# the segment also held 10 extra transactions that launder at that rate. A segment with $n$
# transactions, $k$ of them laundering, scores $(k + 10\bar{p}) / (n + 10)$, where $\bar{p}$ is the
# overall rate. This weight is fixed, and it keeps large segments near their measured rates. The
# segments combine five factors:

# %%
factors = ["payment_format", "amount_band", "first_payment", "receiver_history", "sender_history"]

# %% [markdown]
# The risk table measures the size, the laundering, and the score of each segment:


# %%
def risk_table(reference_rows: pd.DataFrame, factors: list[str], prior: int = 10) -> pd.DataFrame:
    groups = reference_rows.groupby(factors, observed=True)["is_laundering"]
    table = groups.agg(transactions="size", laundering="sum")
    prior_laundering = prior * reference_rows["is_laundering"].mean()
    table["score"] = (table["laundering"] + prior_laundering) / (table["transactions"] + prior)
    return table


# %% [markdown]
# Each transaction gets the score of its segment, and a segment without reference transactions
# gets the overall rate:


# %%
def score(rows: pd.DataFrame, factors: list[str]) -> pd.Series:
    reference_rows = rows[rows["period"] == "reference"]
    table = risk_table(reference_rows, factors)
    scores = rows[factors].join(table["score"], on=factors)["score"]
    return scores.fillna(reference_rows["is_laundering"].mean())


# %% [markdown]
# ### 5.3. Value: knowledge
#
# The analysts now know which transactions resemble past laundering. We add the factors one at a
# time to see what each contributes. Each factor's contribution depends on the ones before it, so
# a different order would split the recall differently:

# %%
for n, factor in enumerate(factors, start=1):
    scores = score(enriched, factors[:n])
    rule = "Analysis: + " + factor.replace("_", " ")
    record_recall(enriched, scores, rule)

# %% [markdown]
# Recall climbs from 1.5% to 51.7%. The final risk scores use all five factors, and their segments
# form a _risk table_, which anyone can read and audit, in place of 1.65 million reference
# transactions:

# %%
risk_scores = score(enriched, factors)
final_table = risk_table(reference, factors)
print(f"Rows reduced to segments: {len(reference):,} -> {len(final_table):,}")

# %% [markdown]
# These are its riskiest segments:

# %%
final_table.nlargest(5, "score").round(3)

# %% [markdown]
# ### 5.4. Dependence on earlier stages
#
# The risk table rests on the earlier stages, which find almost nothing by themselves. Without the
# USD conversion, the same scoring loses 12 points:

# %%
raw_bands = pd.cut(enriched["amount_paid"], band_edges, labels=band_labels)
without_usd = enriched.assign(amount_band=raw_bands)
raw_scores = score(without_usd, factors)

recall_without_usd = recall_at_capacity(without_usd, raw_scores)
print(f"The same score on raw amounts: {recall_without_usd:.1%}")

# %% [markdown]
# Without cleaning, a split by time would put the tail into the test days. Its 1,108 transactions
# fit within one day's capacity, so the analysts would review all of them and find all of their
# laundering. Added to the real test days, this makes the same scoring look better than it is:

# %%
test_laundering = enriched.loc[enriched["period"] == "test", "is_laundering"].sum()
tail_laundering = tail["is_laundering"].sum()
found = recall_at_capacity(enriched, risk_scores) * test_laundering

with_tail = (found + tail_laundering) / (test_laundering + tail_laundering)
print(f"The same score with the tail: {with_tail:.1%}")

# %% [markdown]
# ## 6. Decision
#
# The decision turns the risk scores into a daily instruction for the analysts. It concerns only
# the calibration and test days, so we score their transactions:

# %%
scored = enriched[enriched["period"].isin(["calibration", "test"])]
scored["score"] = risk_scores
scored["day"] = scored["timestamp"].dt.day

# %% [markdown]
# ### 6.1. Threshold
#
# Transactions are scored as they arrive, so the system can't wait to pick the day's top 1,000.
# Instead, it raises an alert whenever a score reaches the _alert threshold_. Alert volumes vary
# from day to day, so the threshold is set on the calibration day as the lowest score whose
# alerts fill at most 90% of the capacity, keeping 10% free:

# %%
# Share of the capacity that stays free.
HEADROOM = 0.10

# %% [markdown]
# We count the alerts and the laundering found at every possible threshold on the calibration day:

# %%
calibration = scored[scored["period"] == "calibration"]
curve = calibration.groupby("score")["is_laundering"].agg(alerts="size", found="sum")
curve = curve.sort_index(ascending=False).cumsum()

# %% [markdown]
# The following function finds that score:


# %%
def fit_threshold(curve: pd.DataFrame, capacity: int) -> float:
    within_capacity = curve[curve["alerts"] <= capacity * (1 - HEADROOM)]
    return within_capacity.index.min()


# %%
threshold = fit_threshold(curve, CAPACITY)
print(f"Threshold: {threshold:.4f}")

# %% [markdown]
# We apply it to the test days, with the calibration day for comparison:

# %%
scored["alert"] = scored["score"] >= threshold
scored["found"] = scored["alert"] & scored["is_laundering"]

# %%
outcome = scored.groupby("day")[["is_laundering", "alert", "found"]].sum()
outcome = outcome.rename(columns={"is_laundering": "laundering", "alert": "alerts"})

outcome["recall"] = outcome["found"] / outcome["laundering"]
outcome["precision"] = outcome["found"] / outcome["alerts"]
outcome["hours_per_found"] = ANALYSTS * HOURS_PER_ANALYST / outcome["found"]
outcome.round(3)

# %% [markdown]
# Both test days stay within the 1,000 alerts. Across the two days combined:

# %%
test = scored[scored["period"] == "test"]
test_laundering = test["is_laundering"].sum()

test_recall = test["found"].sum() / test_laundering
test_precision = test["found"].sum() / test["alert"].sum()
margin = 1.96 * np.sqrt(test_recall * (1 - test_recall) / test_laundering)

print(f"Recall on the test days: {test_recall:.1%} ± {margin:.1%}")
print(f"Precision on the test days: {test_precision:.1%}")

# %% [markdown]
# We check the three criteria set out at the start:

# %%
most_alerts = outcome.loc[TEST_DAYS, "alerts"].max()
worst_hours = outcome.loc[TEST_DAYS, "hours_per_found"].max().round(2)

criteria = {
    "Alerts on the busiest test day": (most_alerts, CAPACITY),
    "Analyst-hours per laundering found, worst test day": (worst_hours, HOURS_TARGET),
    "Recall on the test days": (round(test_recall, 3), RECALL_TARGET),
}

pd.DataFrame.from_dict(criteria, orient="index", columns=["value", "target"], dtype=object)

# %% [markdown]
# More than one alert in four is laundering, and each laundering transaction found costs
# 1.30-1.37 analyst-hours. All three criteria are met, but the recall target is met only narrowly,
# since day 9 alone reaches 47.9% and the 95% interval, a normal approximation, reaches below 50%.

# %% [markdown]
# ### 6.2. Alternative policies
#
# The same risk scores support other alerting policies. We compare the alert threshold with the
# threshold of 0.5 that the dataset's [paper](https://arxiv.org/abs/2306.16424) (Altman et al.,
# 2023) uses, the threshold with the best F1 on
# the calibration day, and a rule that flags every ACH payment. The best F1 comes from the same
# counts as the alert threshold:

# %%
calibration_laundering = calibration["is_laundering"].sum()
f1 = 2 * curve["found"] / (curve["alerts"] + calibration_laundering)
best_f1_threshold = f1.idxmax()

rules = {
    "Score of at least 0.5": test["score"] >= 0.5,
    "Best F1 on the calibration day": test["score"] >= best_f1_threshold,
    "Alert threshold (from capacity)": test["alert"],
    "Every ACH payment": test["payment_format"] == "ACH",
}

policies = pd.DataFrame(rules)

alerts = policies.sum()
laundering_found = policies[test["is_laundering"]].sum()

# %%
comparison = {
    "alerts_per_day": alerts / len(TEST_DAYS),
    "recall": laundering_found / test_laundering,
    "precision": laundering_found / alerts,
}

pd.DataFrame(comparison).round(3)

# %% [markdown]
# Capacity is what makes the alert threshold preferable. The threshold of 0.5 uses about a tenth
# of the capacity and finds under a fifth of the laundering, and the best F1 leaves over half of
# the capacity unused. Flagging every ACH payment instead raises 60 times what the team can
# review.

# %% [markdown]
# ### 6.3. Team size
#
# The same chain also shows what a team of a different size would catch:

# %%
team_sizes = [5, 10, 20, 40, 60, 80, 100, 160, 240]

team_results = {}
for team in team_sizes:
    capacity = team * ALERTS_PER_ANALYST
    team_alerts = test["score"] >= fit_threshold(curve, capacity)
    busiest_day = team_alerts.groupby(test["day"]).sum().max()
    recall = team_alerts[test["is_laundering"]].mean()
    team_results[team] = {"capacity": capacity, "busiest_day": busiest_day, "recall": recall}

teams = pd.DataFrame.from_dict(team_results, orient="index").rename_axis("analysts")
teams.round(3)

# %% [markdown]
# We can visualize how recall grows with the team:

# %%
fig, ax = plt.subplots(figsize=(5.0, 2.6), layout="constrained")
ax.plot(teams.index, teams["recall"], color=LAUNDERING_COLOR, marker="o", linewidth=2)

ax.axhline(RECALL_TARGET, color=NEUTRAL_COLOR, linestyle="--", linewidth=1)
ax.text(team_sizes[-1], RECALL_TARGET - 0.03, "Recall target", ha="right", va="top")

ax.axvline(ANALYSTS, color=NEUTRAL_COLOR, linestyle="--", linewidth=1)
ax.text(ANALYSTS + 4, 0.04, "Assumed team of 40", va="bottom")

ax.set_ylim(0)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

ax.set_xlabel("Analysts")
ax.set_ylabel("Recall on the test days")
ax.set_title("Recall by team size")

save_figure(fig, "p2-chain-capacity")
plt.show()

# %% [markdown]
# The assumed team of 40 just reaches the target. Doubling the team from 20 to 40 analysts adds 8
# points of recall, but doubling it again adds only 6, so each extra analyst finds less.

# %% [markdown]
# ### 6.4. Alert queue
#
# The decision reaches the analysts as a queue, in which each alert carries its segment as an
# explanation:

# %%
test_alerts = test[test["alert"]]
queue = clean.loc[test_alerts.index, id_columns].join(test_alerts)
queue = queue.sort_values(["score", "amount_in_usd"], ascending=False)

# %%
shown = id_columns + ["timestamp", "amount_in_usd"] + factors + ["score"]
queue[shown].head(5).round({"amount_in_usd": 2, "score": 3})

# %% [markdown]
# Grouping the alerts by sender shows a pattern. The following function counts the alerts and the
# laundering found by the number of alerts per sender, where 3 stands for 3 or more:


# %%
def alerts_by_sender(period: str) -> pd.DataFrame:
    period_alerts = scored[(scored["period"] == period) & scored["alert"]]
    senders = period_alerts.groupby("sender")["is_laundering"].agg(alerts="size", found="sum")
    alerts_per_sender = senders["alerts"].clip(upper=3).rename("alerts_per_sender")
    return senders.groupby(alerts_per_sender).sum()


# %%
by_period = {"calibration": alerts_by_sender("calibration"), "test": alerts_by_sender("test")}

pd.concat(by_period, axis=1)

# %% [markdown]
# On the test days, 122 of the 123 alerts from senders with three or more alerts are laundering,
# as are 58 of 59 on the calibration day. A sender's recent alerts could therefore add recall
# beyond the risk table. However, the count uses the whole period, so this pattern was found after
# the fact and remains untested.

# %% [markdown]
# ### 6.5. Value: action
#
# The team receives a threshold it can operate, a queue in which each alert carries its segment as
# an explanation, and an evidence-based size for the team. We record the recall of the threshold
# for the final comparison:

# %%
ladder["Decision: alert threshold"] = test_recall

# %% [markdown]
# ## 7. Value created
#
# The ladder brings together the recall of every stage, with the analysis split into its five
# factors. The bars are cumulative, so each adds one stage or factor to all the steps before it.
# The split between the factors also depends on their order:

# %%
recalls = pd.Series(ladder)
colors = [NEUTRAL_COLOR] * (len(recalls) - 1) + [LAUNDERING_COLOR]

fig, ax = plt.subplots(figsize=(6.3, 3.0), layout="constrained")
bars = ax.barh(recalls.index, recalls, color=colors, height=0.65)

label_background = {"facecolor": "white", "edgecolor": "none", "pad": 2}
ax.bar_label(bars, fmt=lambda r: f"{r:.1%}", padding=3, fontsize=9, bbox=label_background)

ax.axvline(RECALL_TARGET, color=NEUTRAL_COLOR, linestyle="--", linewidth=1)
ax.text(RECALL_TARGET - 0.006, 0, "Recall target", ha="right", va="center", fontsize=9)

ax.set_xlim(0, 0.6)
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.invert_yaxis()
ax.grid(axis="y", visible=False)

ax.set_xlabel("Recall on the test days")
fig.suptitle("Value along the chain, at most 1,000 alerts a day")

save_figure(fig, "p2-chain-value-ladder")
plt.show()

# %% [markdown]
# The early stages find under 1% by themselves, and their value shows in the analysis that
# depends on them. The largest step, from 12.0% to 44.5%, comes when the first-payment flag joins
# the amount band. The alert threshold ends 1.5 points below the top 1,000 picked with hindsight.
#
# Along the chain, five million rows become a table of 842 segments and about 830 alerts a day:

# %%
flow = {
    "Acquisition": (len(transactions), "raw transactions"),
    "Cleaning": (len(clean), "transactions of days 1-10"),
    "Transformation": (len(enriched), f"transactions with {enriched.shape[1]} attributes"),
    "Analysis": (len(final_table), "segments of the risk table"),
    "Decision": (len(test_alerts), "alerts on the test days"),
}

pd.DataFrame.from_dict(flow, orient="index", columns=["count", "contents"])

# %% [markdown]
# ## Conclusions
#
# The chain turns a 476 MB file into a daily instruction: review every transaction that scores at
# least 0.0441. On the test days, this finds 50.2% of the laundering within capacity, and each
# laundering transaction found costs 1.30-1.37 analyst-hours. All three criteria are met, but the
# recall target is met only narrowly. Two days of synthetic data limit the result:
#
# - **Noise.** The test days hold only 956 laundering transactions. The interval of ±3.2 points
#   assumes they're independent, but the transactions of one scheme share accounts, so the true
#   uncertainty is probably larger.
# - **Artifacts.** The band edges follow rate jumps at 5K and 20K USD that are probably artifacts
#   of the generator, so the gains from the bands and the USD conversion may be overstated.
# - **Staffing.** The test days are a Friday and a Saturday, so the capacity assumes that the team
#   works every day of the week.
#
# The risk table is the baseline that any scoring model must beat at the same capacity and on the
# same test days.
