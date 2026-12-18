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
# # Feature Engineering for AMLworld Transactions
#
# This notebook turns the transactions published by the data pipeline into features for the
# alert triage models. It measures what the features are worth with two classifiers, in five
# steps. Logistic regression gets one technique at a time, and LightGBM gets the raw columns and
# then the features:
#
# | Step                     | Technique                                                       | Question                             |
# | ------------------------ | --------------------------------------------------------------- | ------------------------------------ |
# | Baseline                 | Raw columns as numbers                                          | How far do the raw columns go?       |
# | Account history          | Earlier activity of both accounts, 24-hour windows              | What does a single row hide?         |
# | Feature set              | Encoding, flags and hour, history, 24-hour windows, interaction | Can a linear model read them?        |
# | Dimensionality reduction | PCA, with and without standardizing                             | Do fewer dimensions keep the signal? |
# | Gradient boosting        | LightGBM on the raw columns and on the features                 | Do trees need the same features?     |

# %% [markdown]
# ## Setup
#
# Only the account history is computed in DuckDB, as in the pipeline. The models come from
# scikit-learn and LightGBM:

# %%
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# %% [markdown]
# We define shared visualization settings for consistent plots:

# %%
LAUNDERING_COLOR = "#eb6834"
NEUTRAL_COLOR = "#52514e"
LINEAR_COLOR = "#6250d6"
TREE_COLOR = "#008300"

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
# All plots are saved as PDF figures to be included in the report:

# %%
FIGURES_DIR = Path("../reports/figures")


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save a figure to the reports folder as a PDF."""
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})


# %% [markdown]
# ## 1. Data
#
# The pipeline published HI-Small as Parquet tables, with amounts in USD, numbered accounts, and
# the days after normal activity in a separate `tail` table. We read both tables in time order.
# Features only look back, so the tail can't affect the features of earlier days.
# The modeling still needs the tail's features for the paper's split:

# %%
DATA_DIR = Path("../data/processed/hi-small")
THREADS = 4  # Threads for DuckDB and LightGBM
MEMORY_LIMIT = "2GB"  # DuckDB spills to disk beyond the limit

manifest = json.loads((DATA_DIR / "manifest.json").read_text())
assert manifest["last_normal_day"] == "2022-09-10"

con = duckdb.connect(config={"memory_limit": MEMORY_LIMIT, "threads": THREADS})
con.execute("SET enable_progress_bar = false")
con.execute(f"""
    CREATE TABLE transactions AS
    FROM read_parquet('{DATA_DIR}/*/day=*/*.parquet', hive_partitioning = true)
    ORDER BY timestamp, transaction_id
""")

rows = con.execute("FROM transactions").df()
rows.shape

# %% [markdown]
# The days are split into periods, on the same days as in the data value chain. Account
# history is empty at first, so days 1-3 are a warm-up that only builds it up. Models train on the
# training days (4-7), and features are compared on the validation day (8). The test days (9-10)
# stay untouched for the final test of the model:

# %%
PERIODS = {
    "warm-up": [1, 2, 3],
    "train": [4, 5, 6, 7],
    "validation": [8],
    "test": [9, 10],
}

period_of_day = {d: name for name, days in PERIODS.items() for d in days}
rows["period"] = rows["timestamp"].dt.day.map(period_of_day).fillna("tail")

rows.groupby("period", sort=False)["is_laundering"].agg(transactions="size", laundering="sum")

# %% [markdown]
# Every model is judged on the validation day by two numbers. PR-AUC, computed as average
# precision, measures how well the scores rank laundering above legitimate transactions overall.
# Recall at capacity is the share of the validation day's laundering that falls among its 1,000
# highest-scored transactions, as many as the analysts can review in a day. The product itself
# raises alerts at a threshold fixed in advance, so this ranking only compares feature sets. Ties
# in the scores are broken at random, with a fixed seed:

# %%
CAPACITY = 1000  # Alerts the analysts can review per day
SEED = 2026

train = (rows["period"] == "train").to_numpy()
validation = (rows["period"] == "validation").to_numpy()
y_train = rows.loc[train, "is_laundering"]
y_validation = rows.loc[validation, "is_laundering"]


def evaluate(model, inputs: pd.DataFrame) -> dict:
    """Measure PR-AUC and recall at capacity on the validation day."""
    scores = model.predict_proba(inputs[validation])[:, 1]
    tie = np.random.default_rng(SEED).random(len(scores))
    top = np.lexsort((tie, -scores))[:CAPACITY]

    recall = y_validation.iloc[top].sum() / y_validation.sum()
    pr_auc = average_precision_score(y_validation, scores)
    return {"pr_auc": pr_auc, "recall_at_capacity": float(recall)}


results = {}

# %% [markdown]
# ## 2. Baseline
#
# The baseline uses the raw columns as numbers, as a model would see them without any feature
# engineering: both amounts in their own currencies, the bank IDs, and each category by its
# position in the alphabet:

# %%
CATEGORIES = ["payment_format", "payment_currency", "receiving_currency"]

raw = rows[["amount_paid", "amount_received", "from_bank", "to_bank", *CATEGORIES]].copy()
raw[["from_bank", "to_bank"]] = raw[["from_bank", "to_bank"]].astype(int)
for column in CATEGORIES:
    raw[column] = raw[column].astype("category").cat.codes

raw.head(3)

# %% [markdown]
# Logistic regression is the basic classifier here: it can only learn what its inputs make
# linear, so it shows the value of each technique clearly. Laundering is rare, so both classes get
# equal total weight. Even the baseline is standardized, so that the results differ only in their
# inputs:


# %%
def logistic_regression(transform) -> Pipeline:
    """Chain the transform with a class-weighted logistic regression."""
    model = LogisticRegression(class_weight="balanced", max_iter=2000)
    return make_pipeline(transform, model)


baseline = logistic_regression(StandardScaler()).fit(raw[train], y_train)
results["Raw columns"] = evaluate(baseline, raw)
pd.Series(results["Raw columns"]).round(3)

# %% [markdown]
# The baseline finds no laundering at capacity. Its PR-AUC of 0.007 is above the 0.0011 that
# random scores would get, the validation day's laundering rate, but far too low to be useful.

# %% [markdown]
# ## 3. Account history
#
# A single row carries only part of the signal, but laundering schemes leave traces across
# accounts. We describe each transaction by what happened earlier on its two accounts. Timestamps
# have a resolution of one minute, so only earlier minutes count, as in the data value chain.
# Self-transfers are left out of the account totals, so the accounts' counts, amounts, and hours
# since first seen cover payments between different accounts. The pair count includes them, so a
# repeated self-transfer is not a first payment.
#
# The queries work in three steps. First, each account's activity is summed per minute, as a
# sender and as a receiver. USD amounts are summed in exact cents, so that windows computed as
# differences of totals come out exact:

# %%
ACTIVITY = """
    CREATE OR REPLACE TABLE activity AS
    WITH links AS (
        SELECT
            sender, receiver, timestamp, amount_in_usd::DECIMAL(18, 2) AS cents,
            row_number() OVER (
                PARTITION BY sender, receiver ORDER BY timestamp, transaction_id
            ) = 1 AS new_link
        FROM {source}
        WHERE sender != receiver
    )
    SELECT
        account, minute,
        sum(sent) AS sent, sum(new_receiver) AS new_receivers, sum(usd_sent) AS usd_sent,
        sum(received) AS received, sum(new_sender) AS new_senders,
        sum(usd_received) AS usd_received
    FROM (
        SELECT
            sender AS account, timestamp AS minute,
            1 AS sent, new_link::INT AS new_receiver, cents AS usd_sent,
            0 AS received, 0 AS new_sender, 0.00 AS usd_received
        FROM links
        UNION ALL
        SELECT receiver, timestamp, 0, 0, 0.00, 1, new_link::INT, cents FROM links
    )
    GROUP BY ALL
"""

# %% [markdown]
# Second, running totals turn the activity into each account's history up to every minute. The
# same is done for each pair of accounts:

# %%
TOTALS = """
    CREATE OR REPLACE TABLE totals AS
    SELECT
        account, minute,
        sum(sent) OVER history AS sent,
        sum(new_receivers) OVER history AS receivers,
        sum(usd_sent) OVER history AS usd_sent,
        sum(received) OVER history AS received,
        sum(new_senders) OVER history AS senders,
        sum(usd_received) OVER history AS usd_received,
        min(minute) OVER (PARTITION BY account) AS first_minute
    FROM activity
    WINDOW history AS (PARTITION BY account ORDER BY minute ROWS UNBOUNDED PRECEDING);

    CREATE OR REPLACE TABLE pair_totals AS
    SELECT
        sender, receiver, minute,
        sum(n) OVER (PARTITION BY sender, receiver ORDER BY minute ROWS UNBOUNDED PRECEDING) AS n
    FROM (SELECT sender, receiver, timestamp AS minute, count(*) AS n FROM {source} GROUP BY ALL)
"""

# %% [markdown]
# Third, each transaction looks up the latest totals before its minute, with an as-of join. A
# 24-hour window is the difference between the totals before the minute and the totals before the
# same minute a day earlier:

# %%
FEATURES = """
    CREATE OR REPLACE TABLE features AS
    SELECT
        t.transaction_id,
        coalesce(p.n, 0) AS pair_count,
        coalesce(s.sent, 0) AS sender_sent,
        coalesce(s.receivers, 0) AS sender_receivers,
        coalesce(s.received, 0) AS sender_received,
        coalesce(s.senders, 0) AS sender_senders,
        coalesce(s.sent, 0) - coalesce(s_day.sent, 0) AS sender_sent_24h,
        (coalesce(s.usd_received, 0) - coalesce(s_day.usd_received, 0))::DOUBLE
            AS sender_usd_received_24h,
        t.amount_in_usd / nullif(s.usd_sent::DOUBLE / s.sent, 0) AS amount_to_sender_mean,
        coalesce(date_diff('minute', s.first_minute, t.timestamp) / 60, 0) AS sender_age_hours,
        coalesce(r.received, 0) AS receiver_received,
        coalesce(r.senders, 0) AS receiver_senders,
        coalesce(r.sent, 0) AS receiver_sent,
        coalesce(r.receivers, 0) AS receiver_receivers,
        coalesce(r.received, 0) - coalesce(r_day.received, 0) AS receiver_received_24h,
        coalesce(date_diff('minute', r.first_minute, t.timestamp) / 60, 0) AS receiver_age_hours
    FROM {source} AS t
    ASOF LEFT JOIN pair_totals AS p
        ON t.sender = p.sender AND t.receiver = p.receiver AND t.timestamp > p.minute
    ASOF LEFT JOIN totals AS s
        ON t.sender = s.account AND t.timestamp > s.minute
    ASOF LEFT JOIN totals AS s_day
        ON t.sender = s_day.account AND t.timestamp - INTERVAL 1 DAY > s_day.minute
    ASOF LEFT JOIN totals AS r
        ON t.receiver = r.account AND t.timestamp > r.minute
    ASOF LEFT JOIN totals AS r_day
        ON t.receiver = r_day.account AND t.timestamp - INTERVAL 1 DAY > r_day.minute
"""


def build_history(source: str) -> pd.DataFrame:
    """Compute the history features of the given transactions, indexed by transaction ID."""
    for query in [ACTIVITY, TOTALS, FEATURES]:
        con.execute(query.format(source=source))

    history = con.execute("FROM features").df().set_index("transaction_id")

    con.execute("""
        DROP TABLE activity;
        DROP TABLE totals;
        DROP TABLE pair_totals;
        DROP TABLE features
    """)

    return history


# %% [markdown]
# We build the history of all 5.08 million transactions:

# %%
history = build_history("transactions").loc[rows["transaction_id"]].reset_index(drop=True)
history.describe().T[["mean", "50%", "max"]].map("{:,.1f}".format)

# %% [markdown]
# The counts are very skewed: in the median transaction, the sender has 15 earlier payments, the
# mean is 4,126, and the busiest sender has 168,665.
#
# A feature that peeks into the future would make every result below worthless. The strict `>` of
# the as-of joins keeps out a transaction's own minute and later minutes. The transaction ID only
# decides which row of a minute marks a pair's first payment. Every total is summed per minute
# before a transaction looks it up, so the order inside a minute can't change a feature. To check
# that later data don't leak, we rebuild the history from the transactions before noon on day 8
# only. The rows of that morning must come out exactly the same:

# %%
until_noon = build_history("(FROM transactions WHERE timestamp < TIMESTAMP '2022-09-08 12:00')")
morning = validation & (rows["timestamp"] < pd.Timestamp("2022-09-08 12:00")).to_numpy()
morning_ids = rows.loc[morning, "transaction_id"]

from_all_days = history[morning].reset_index(drop=True)
from_morning = until_noon.loc[morning_ids].reset_index(drop=True)
pd.testing.assert_frame_equal(from_all_days, from_morning, check_exact=True)
print(f"Identical features for the {len(from_morning):,} transactions before noon")

del until_noon, from_all_days, from_morning  # Free memory for the models

# %% [markdown]
# On the training days, laundering concentrates in first payments from a sender to a receiver, in
# receivers that nobody has paid before, and in amounts far above what the sender usually pays:

# %%
history_train = history[train]
pair_bins = pd.cut(history_train["pair_count"], [-1, 0, 1, 5, np.inf])
receiver_bins = pd.cut(history_train["receiver_senders"], [-1, 0, 1, 5, np.inf])
amount_bins = pd.cut(history_train["amount_to_sender_mean"], [0, 0.5, 2, 10, np.inf])

panels = {
    "Earlier payments,\nsender to receiver": (pair_bins, ["0", "1", "2–5", ">5"]),
    "Earlier senders\nof the receiver": (receiver_bins, ["0", "1", "2–5", ">5"]),
    "Amount against\nthe sender's mean": (amount_bins, ["<0.5×", "0.5–2×", "2–10×", ">10×"]),
}

rates = {}
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.4), sharey=True, width_ratios=[1, 1, 1.4], layout="constrained")
for ax, (label, (bins, names)) in zip(axes, panels.items()):
    rates[bins.name] = y_train.groupby(bins, observed=False).mean().set_axis(names)
    ax.bar(names, rates[bins.name], color=LAUNDERING_COLOR, width=0.65)
    ax.axhline(y_train.mean(), color="#262523", linestyle="--", linewidth=1.2)
    ax.set_xlabel(label)
    ax.grid(axis="x", visible=False)

axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
axes[0].set_ylabel("Laundering rate")
fig.suptitle("Laundering rate by account history, training days")
fig.get_layout_engine().set(h_pad=0.1)  # Keeps the top tick label clear of the title

save_figure(fig, "p4-features-history")
plt.show()

print(f"Overall rate on the training days: {y_train.mean():.3%}")
pd.concat(rates).mul(100).round(3)

# %% [markdown]
# A sender's first payment to a receiver launders at 1.92%, against 0.016% for pairs with more
# than five earlier payments. Receivers paid by more than five senders also launder more often
# (0.74%), which fits fan-in schemes, in which many accounts pay one hub. A sender without earlier
# payments has no mean, so its row falls in no bin, and the models use a ratio of 1 for it instead.
#
# The account totals only grow, and the hours since an account was first seen count from the
# start of the data, so these features drift with the calendar:

# %%
GROWING = ["sender_sent", "receiver_received", "sender_age_hours"]

history[GROWING].groupby(rows["timestamp"].dt.day.rename("day")).median().loc[4:8].round(1)

# %%
longest_in_training = history.loc[train, "sender_age_hours"].max()
longer_on_validation = (history.loc[validation, "sender_age_hours"] > longest_in_training).mean()
label = "Validation transactions whose sender was seen longer than any training sender"
print(f"{label}: {longer_on_validation:.0%}")

# %% [markdown]
# In the median transaction, the sender was first seen 79 hours earlier on day 4 and 176 hours
# earlier on day 8, and its earlier payments grow from 17 to 35. On the validation day, 83% of the
# transactions have a sender seen for longer than any on the training days.

# %% [markdown]
# ## 4. Feature set
#
# Next to its history, each transaction gets features of its own: the log of its USD amount, flags
# for cross-currency payments, cross-bank payments, and self-transfers, and flags for first
# payments and new receivers. The hour of the day is placed on a circle, so that 23:00 and 00:00
# are neighbors:

# %%
features = pd.concat([rows[CATEGORIES], history], axis=1)

features["log_amount"] = np.log10(rows["amount_in_usd"])
features["cross_currency"] = rows["payment_currency"] != rows["receiving_currency"]
features["cross_bank"] = rows["from_bank"] != rows["to_bank"]
features["self_transfer"] = rows["sender"] == rows["receiver"]
features["hour"] = rows["timestamp"].dt.hour
features["hour_sin"] = np.sin(2 * np.pi * features["hour"] / 24)
features["hour_cos"] = np.cos(2 * np.pi * features["hour"] / 24)
features["first_payment"] = features["pair_count"] == 0
features["new_receiver"] = features["receiver_senders"] == 0
features["amount_to_sender_mean"] = features["amount_to_sender_mean"].fillna(1)

# %% [markdown]
# For the interaction, we cross three of the five factors of the risk table from
# the data value chain: payment format, amount band, and first payment. Each combination is a
# category, so a linear model can give it its own weight, and the rare ones are merged into one.
# This many combinations occur on the training days:

# %%
BAND_EDGES = [0, 100, 1e3, 5e3, 2e4, 1e5, 1e7, np.inf]

amount_band = pd.cut(rows["amount_in_usd"], BAND_EDGES).astype(str)
first_or_repeat = np.where(features["first_payment"], "first", "repeat")
features["segment"] = rows["payment_format"].astype(str) + " " + amount_band + " " + first_or_repeat

features.loc[train, "segment"].nunique()

# %% [markdown]
# The riskiest segments with at least 100 training transactions:

# %%
segment_rates = y_train.groupby(features.loc[train, "segment"]).agg(["size", "mean"])
segment_rates[segment_rates["size"] >= 100].nlargest(3, "mean").round(3)

# %% [markdown]
# First ACH payments of 5,000-20,000 USD launder at 38%, against 0.115% for all transactions of
# the training days. In finer bands, the rate jumps at the band edges:

# %%
FINE_EDGES = [0, 4500, 5000, 5500, 18000, 20000, 22000, np.inf]

first_ach = rows[train & features["first_payment"] & (rows["payment_format"] == "ACH")]
fine_bands = pd.cut(first_ach["amount_in_usd"], FINE_EDGES)
first_ach.groupby(fine_bands, observed=False)["is_laundering"].agg(["size", "mean"]).round(3)

# %% [markdown]
# The rate rises from 1% just below 5,000 USD to 31% just above it, and falls from 40% to 6%
# across 20,000 USD. Edges this sharp probably come from the generator.

# %% [markdown]
# The features are grouped by technique. Each step of the comparison adds one group to those
# before it. The first, encoding, also replaces the two native-currency amounts with the log of
# the USD amount, and drops the bank IDs, which are labels rather than quantities:

# %%
STEPS = {
    "Encoding": {
        "categories": CATEGORIES,
        "numbers": ["log_amount"],
    },
    "+ Transaction flags and hour": {
        "flags": ["cross_currency", "cross_bank", "self_transfer"],
        "numbers": ["hour_sin", "hour_cos"],
    },
    "+ Account history": {
        "flags": ["first_payment", "new_receiver"],
        "counts": [
            "pair_count",
            "sender_sent",
            "sender_receivers",
            "sender_received",
            "sender_senders",
            "receiver_received",
            "receiver_senders",
            "receiver_sent",
            "receiver_receivers",
            "sender_age_hours",
            "receiver_age_hours",
            "amount_to_sender_mean",
        ],
    },
    "+ 24-hour windows": {
        "counts": ["sender_sent_24h", "sender_usd_received_24h", "receiver_received_24h"],
    },
    "+ Interaction": {
        "categories": ["segment"],
    },
}

# %% [markdown]
# Each kind of feature gets its own preprocessing. Categories are one-hot encoded, with the rare
# ones merged. Counts, hours, and ratios are log-transformed. Everything numeric is then
# standardized:


# %%
ONE_HOT = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100, sparse_output=False)
LOG = FunctionTransformer(np.log1p, feature_names_out="one-to-one")


def preprocessing(groups: dict) -> ColumnTransformer:
    """One-hot encode the categories, log-transform the counts, and standardize the numbers."""
    return ColumnTransformer([
        ("categories", ONE_HOT, groups["categories"]),
        ("counts", make_pipeline(LOG, StandardScaler()), groups["counts"]),
        ("numbers", StandardScaler(), groups["numbers"]),
        ("flags", "passthrough", groups["flags"]),
    ])


groups = {"categories": [], "counts": [], "numbers": [], "flags": []}
for step, added in STEPS.items():
    for kind, columns in added.items():
        groups[kind] = groups[kind] + columns

    model = logistic_regression(preprocessing(groups)).fit(features[train], y_train)
    results[step] = evaluate(model, features)
    print(f"{step}: {results[step]['recall_at_capacity']:.1%} recall at capacity")

# %% [markdown]
# Added in this order, encoding lifts recall only to 0.7%, and the flags and the hour to 4.6%.
# The account history gives the largest step, to 31.5%. The 24-hour windows add 1.7 points, within
# the margin of one day (see Results). The interaction then lifts recall to 51.6%, consistent with
# a linear model being unable to combine format, amount, and first payment by itself. The final
# model's inputs, and the segments among them:

# %%
full_model = model
full_inputs = full_model[0].transform(features[train])
n_inputs = full_inputs.shape[1]

encoder = full_model[0].named_transformers_["categories"]
n_segments = sum(name.startswith("segment_") for name in encoder.get_feature_names_out())
print(f"Input columns: {n_inputs}, of which segments: {n_segments}")

# %% [markdown]
# The segment columns are the 56 segments with at least 100 training transactions, plus one that
# merges the rest.

# %% [markdown]
# ## 5. Dimensionality reduction
#
# The inputs are correlated: a busy sender sends many payments to many receivers. PCA replaces them
# with uncorrelated components, ordered by how much of the variance they explain:

# %%
pca = PCA().fit(full_inputs)
explained = np.cumsum(pca.explained_variance_ratio_)
del full_inputs  # Free memory for the models

fig, ax = plt.subplots(figsize=(6.3, 2.6), layout="constrained")
ax.plot(np.arange(1, len(explained) + 1), explained, color=LINEAR_COLOR, linewidth=2)
ax.axhline(0.95, color=NEUTRAL_COLOR, linestyle="--", linewidth=1)
ax.text(len(explained) * 0.75, 0.9, "95% of the variance", fontsize=9)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_ylim(0, 1.02)
ax.set_xlabel("Principal components")
ax.set_ylabel("Variance explained")
ax.set_title("Cumulative variance explained by the principal components")
plt.show()

print(f"Variance in the first component: {explained[0]:.0%}")

# %% [markdown]
# The variance is spread out: the first component explains 22% of it. PCA also shows why the
# inputs are standardized. Without standardizing, the components follow whichever inputs vary the
# most, whatever their meaning:

# %%
unscaled = ColumnTransformer([
    ("categories", ONE_HOT, groups["categories"]),
    ("counts", LOG, groups["counts"]),
    ("numbers", "passthrough", groups["numbers"]),
    ("flags", "passthrough", groups["flags"]),
])

unscaled_pca = PCA(n_components=1).fit(unscaled.fit_transform(features[train]))
loadings = pd.Series(unscaled_pca.components_[0], index=unscaled.get_feature_names_out())

print(f"Variance in the first component: {unscaled_pca.explained_variance_ratio_[0]:.0%}")
loadings.abs().nlargest(3).round(2)

# %% [markdown]
# The first component now takes 47% of the variance, mostly from the log of the USD the sender
# received in 24 hours, with a loading of 0.76. Back with standardized inputs, we keep the
# components that explain 95% of the variance and train the same logistic regression on them:

# %%
reduced = make_pipeline(preprocessing(groups), PCA(n_components=0.95))
model = logistic_regression(reduced).fit(features[train], y_train)
results["PCA, 95% of the variance"] = evaluate(model, features)

n_components = model[0][1].n_components_
print(f"Components: {n_components} of {n_inputs}")
pd.Series(results["PCA, 95% of the variance"]).round(3)

# %% [markdown]
# PCA keeps 95% of the variance with 27 components, under a quarter of the 116 input columns. But
# recall falls from 51.6% to 32.7%, about where it was before the interaction (33.2%), so PCA
# loses about as much recall as the interaction added. The one-hot columns aren't standardized, so
# the rare segments carry little variance, which suggests that much of the interaction falls in
# the 5% that PCA drops.

# %% [markdown]
# ## 6. Gradient boosting
#
# Trees split on thresholds, so they need no scaling or log transforms, and LightGBM handles
# categories natively. Its settings are fixed and conservative, since tuning belongs to
# the modeling. It gets the history and the 24-hour windows, but not the interaction:

# %%
LIGHTGBM_SETTINGS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 200,  # Each leaf needs 200 rows or more, because laundering is rare
    "reg_lambda": 10,
    "colsample_bytree": 0.7,
    "random_state": SEED,
    "n_jobs": THREADS,
    "verbose": -1,
}

TREE_FEATURES = [
    *CATEGORIES,
    "log_amount",
    "cross_currency",
    "cross_bank",
    "self_transfer",
    "hour",
    *STEPS["+ Account history"]["counts"],
    *STEPS["+ 24-hour windows"]["counts"],
]

trees_on_features = features[TREE_FEATURES].astype(dict.fromkeys(CATEGORIES, "category"))
trees_on_raw = raw.astype(dict.fromkeys(CATEGORIES, "category"))

raw_trees = lgb.LGBMClassifier(**LIGHTGBM_SETTINGS).fit(trees_on_raw[train], y_train)
results["LightGBM, raw columns"] = evaluate(raw_trees, trees_on_raw)

trees = lgb.LGBMClassifier(**LIGHTGBM_SETTINGS).fit(trees_on_features[train], y_train)
results["LightGBM, features without the interaction"] = evaluate(trees, trees_on_features)

pd.DataFrame(results).T.tail(2).round(3)

# %% [markdown]
# The features more than double LightGBM's recall at capacity, to 60.3%, without the interaction.
# The features ranked by the total gain of their splits:

# %%
FEATURE_NAMES = {
    "payment_format": "Payment format",
    "payment_currency": "Payment currency",
    "receiving_currency": "Receiving currency",
    "log_amount": "Amount (log USD)",
    "cross_currency": "Cross-currency",
    "cross_bank": "Cross-bank",
    "self_transfer": "Self-transfer",
    "hour": "Hour of the day",
    "pair_count": "Pair: earlier payments",
    "sender_sent": "Sender: payments sent",
    "sender_receivers": "Sender: distinct receivers",
    "sender_received": "Sender: payments received",
    "sender_senders": "Sender: distinct senders",
    "receiver_received": "Receiver: payments received",
    "receiver_senders": "Receiver: distinct senders",
    "receiver_sent": "Receiver: payments sent",
    "receiver_receivers": "Receiver: distinct receivers",
    "sender_age_hours": "Sender: hours since first seen",
    "receiver_age_hours": "Receiver: hours since first seen",
    "amount_to_sender_mean": "Amount against the sender's mean",
    "sender_sent_24h": "Sender: payments sent in 24 hours",
    "sender_usd_received_24h": "Sender: USD received in 24 hours",
    "receiver_received_24h": "Receiver: payments received in 24 hours",
}

gain = pd.Series(trees.booster_.feature_importance("gain"), index=TREE_FEATURES)
gain = (gain / gain.sum()).sort_values()

fig, ax = plt.subplots(figsize=(6.3, 4.4), layout="constrained")
ax.barh(gain.index.map(FEATURE_NAMES), gain, color=TREE_COLOR, height=0.65)
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.grid(axis="y", visible=False)
ax.set_xlabel("Share of the total gain")
ax.set_title("Feature importance in LightGBM")

save_figure(fig, "p4-features-importance")
plt.show()

# %%
HISTORY_FEATURES = STEPS["+ Account history"]["counts"] + STEPS["+ 24-hour windows"]["counts"]

print(f"History and 24-hour windows: {gain[HISTORY_FEATURES].sum():.0%} of the gain")
gain.nlargest(3).round(3)

# %% [markdown]
# The pair's history leads with 27%, followed by the amount and the payment format: the same three
# factors that we crossed for the interaction. The history and 24-hour features together take 66%
# of the gain.

# %% [markdown]
# ## 7. Results
#
# Both models compared on the validation day, before and after feature engineering. The margin is
# the half-width of a 95% interval for the recall, with 539 laundering transactions on the day:

# %%
comparison = pd.DataFrame(results).T
recall = comparison["recall_at_capacity"]
comparison["margin"] = 1.96 * np.sqrt(recall * (1 - recall) / y_validation.sum())
comparison.round(3)

# %%
fig, ax = plt.subplots(figsize=(6.3, 3.2), layout="constrained")
colors = np.where(comparison.index.str.startswith("LightGBM"), TREE_COLOR, LINEAR_COLOR)
bars = ax.barh(comparison.index, comparison["recall_at_capacity"], color=colors, height=0.65)
ax.bar_label(bars, fmt=lambda r: f"{r:.1%}", padding=3, fontsize=9)
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_xlim(0, comparison["recall_at_capacity"].max() * 1.15)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlabel("Share of the day's laundering\nin its 1,000 highest scores")
fig.suptitle("Recall at capacity, logistic regression (purple) and LightGBM (green)")

save_figure(fig, "p4-features-comparison")
plt.show()

# %% [markdown]
# ## 8. Feature table
#
# The features are written for the modeling, one folder per day as in the pipeline,
# together with the columns it needs to split, weight, and analyze the results. The transaction
# ID, attempt, and typology columns are for analysis only, never features. Transforms such as
# one-hot encoding and scaling depend on the model, so they belong to the model's own pipeline
# and stay out of the table:

# %%
OUTPUT_DIR = Path("../data/processed/features/hi-small")
OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

table = pd.concat([rows[["transaction_id", "period"]], features[TREE_FEATURES]], axis=1)
con.register("feature_table", table)
con.execute(f"""
    COPY (
        SELECT
            t.transaction_id, t.timestamp, t.day, f.period,
            t.sender, t.receiver, t.is_laundering, t.attempt_id, t.typology,
            f.* EXCLUDE (transaction_id, period)
        FROM transactions AS t JOIN feature_table AS f USING (transaction_id)
        ORDER BY t.timestamp, t.transaction_id
    ) TO '{OUTPUT_DIR}' (FORMAT parquet, PARTITION_BY (day), COMPRESSION zstd, OVERWRITE)
""")

written = f"read_parquet('{OUTPUT_DIR}/day=*/*.parquet', hive_partitioning = true)"
written_rows = con.execute(f"SELECT period, count(*) AS n_rows FROM {written} GROUP BY ALL ORDER BY min(day)").df()
assert written_rows["n_rows"].sum() == len(rows)
written_rows

# %% [markdown]
# ## Conclusions
#
# Feature engineering lets both models find more than half of the laundering at capacity, where
# logistic regression on the raw columns finds none:
#
# | Model               | Inputs   | PR-AUC | Recall at capacity |
# | ------------------- | -------- | ------ | ------------------ |
# | Logistic regression | Raw      | 0.007  | 0.0%               |
# | Logistic regression | Features | 0.385  | 51.6%              |
# | LightGBM            | Raw      | 0.139  | 28.8%              |
# | LightGBM            | Features | 0.559  | 60.3%              |
#
# - **History carries the signal.** Added in this order, the account history adds 27 points of
#   recall to the linear model. The history and 24-hour features take 66% of LightGBM's gain, and
#   the pair's history is its most important feature.
# - **Linear models need the interaction.** Crossing format, amount band, and first payment adds
#   another 18 points. LightGBM reaches 60.3% without it.
# - **PCA doesn't pay here.** It keeps 95% of the variance with under a quarter as many components
#   as columns, but loses about as much recall as the interaction added. The rare one-hot
#   segments carry little variance, which suggests that much of the interaction falls in the 5%
#   that PCA drops.
# - **No leakage from later data.** Features rebuilt from the transactions before noon on day 8
#   are identical for that morning.
#
# The comparison rests on one validation day with 539 laundering transactions. As a rule of thumb,
# a difference within the margin printed in the Results table is not clear. The modeling
# tunes LightGBM on these features and tests it on days 9-10, on which none of these models was
# fitted or compared.
