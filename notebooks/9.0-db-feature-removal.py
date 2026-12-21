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
# # Currencies and Drifting Features in AML Alert Triage
#
# The error analysis found two weaknesses. Legitimate payments in Saudi riyals are flagged five times
# as often as those in US dollars, and six features drift because they grow with the calendar. This
# notebook retrains the deployed model on other features and answers three questions:
#
# 1. Does the model need the currencies, or can it do without them and flag customers more evenly?
# 2. Does it need the six drifting features?
# 3. Does a history of fixed length remove the drift without losing recall?

# %% [markdown]
# ## Setup
#
# Every model has the settings of the deployed one, so only the features differ:

# %%
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import lightgbm as lgb
from sklearn.metrics import average_precision_score

SEED = 2026
THREADS = 4
CAPACITY = 1000  # Alerts per day
HEADROOM = 0.10  # Share of the capacity kept free by the alert threshold
WINDOW_HOURS = 72

# %% [markdown]
# ## 1. Features
#
# The models train on days 4-7, get their alert threshold on day 8, and are tested on days 9-10. The
# warm-up (days 1-3) stays in the table because the histories need it:

# %%
card = json.loads(Path("../models/model.json").read_text())
inputs, categories = card["inputs"], card["categories"]

features = pd.read_parquet(
    "../data/processed/features/hi-small",
    columns=["transaction_id", "timestamp", "period", "sender", "receiver", "is_laundering", *inputs],
)
features = features[features["timestamp"] < "2022-09-11"]
features = features.sort_values(["timestamp", "transaction_id"], ignore_index=True)

day = features["timestamp"].dt.day
train = features["period"] == "train"
scored = features["period"].isin(["validation", "test"])
y = features["is_laundering"]

features.groupby("period", sort=False)["is_laundering"].agg(payments="size", laundering="sum")

# %% [markdown]
# For the third question, the four drifting counts become counts of the last 72 hours, and the hours
# since an account was first seen stop at 72. The warm-up lasts 72 hours, so every training payment
# has a full window. As in feature engineering, only earlier minutes count, and self-transfers count
# only for the pair:

# %%
minute = ((features["timestamp"] - pd.Timestamp("2022-09-01")) // pd.Timedelta(minutes=1)).to_numpy()
sender, receiver = features["sender"].to_numpy(np.int64), features["receiver"].to_numpy(np.int64)
pair = sender * (receiver.max() + 1) + receiver

everything = np.ones(len(features), dtype=bool)
counterparties = sender != receiver

COUNTS = {  # Whose history, where they appear in earlier payments, and which payments count
    "pair_count": (pair, pair, everything),
    "sender_sent": (sender, sender, counterparties),
    "sender_received": (sender, receiver, counterparties),
    "receiver_received": (receiver, receiver, counterparties),
}


def count_earlier(who: np.ndarray, where: np.ndarray, rows: np.ndarray, hours: float) -> np.ndarray:
    """Count the earlier payments of an account or pair within a number of hours."""
    scale = 100_000  # Above the largest minute, so that each account has its own range of keys
    start = np.maximum(minute - hours * 60, 0).astype(np.int64)
    keys = np.sort(where[rows] * scale + minute[rows])
    return np.searchsorted(keys, who * scale + minute) - np.searchsorted(keys, who * scale + start)


windowed = features[inputs].copy()
for name, history in COUNTS.items():
    assert (count_earlier(*history, hours=np.inf) == features[name]).all()  # The saved feature
    windowed[name] = count_earlier(*history, hours=WINDOW_HOURS)

AGES = ["sender_age_hours", "receiver_age_hours"]
windowed[AGES] = windowed[AGES].clip(upper=WINDOW_HOURS)

# %% [markdown]
# Without a limit, the same code gives exactly the saved features.

# %% [markdown]
# ## 2. Models
#
# The flag for a change of currency stays in every model, since it doesn't name a currency:

# %%
CURRENCIES = ["payment_currency", "receiving_currency"]
DRIFTING = [*COUNTS, *AGES]

variants = {
    "Deployed": (features, []),
    "No currencies": (features, CURRENCIES),
    "No drifting features": (features, DRIFTING),
    "72-hour histories": (windowed, []),
}


def score(table: pd.DataFrame, removed: list[str]) -> np.ndarray:
    """Train on the training days without some features, and score the later days."""
    X = table[[name for name in inputs if name not in removed]].copy()
    for name in set(categories) - set(removed):
        known = sorted(X.loc[train, name].unique())
        X[name] = pd.Categorical(X[name].where(X[name].isin(known)), categories=known)

    model = lgb.LGBMClassifier(random_state=SEED, n_jobs=THREADS, verbose=-1, **card["settings"])
    return model.fit(X[train], y[train]).predict_proba(X[scored])[:, 1]


result = features.loc[scored, ["transaction_id", "period", "sender", "receiver", "is_laundering", "payment_currency"]]
result["day"] = day[scored]
for name, variant in variants.items():
    result[name] = score(*variant)

# %% [markdown]
# The first model is the deployed one, trained again. It must give the saved scores:

# %%
saved = pd.read_parquet("../data/processed/scores/hi-small/scores.parquet", columns=["transaction_id", "score"])
saved = result[["transaction_id", "Deployed"]].merge(saved, on="transaction_id", validate="one_to_one")
assert len(saved) == len(result) and np.allclose(saved["Deployed"], saved["score"], rtol=0, atol=1e-12)

# %% [markdown]
# ## 3. Results
#
# Each model gets its own alert threshold by the rule of the ML pipeline, i.e., the lowest score with
# at most 900 alerts on the validation day:

# %%
validation = result[result["period"] == "validation"]
test = result[result["period"] == "test"]
laundering = test["is_laundering"]

alerts = pd.DataFrame(index=test.index)
rows = {}
for name in variants:
    ranked = validation.sort_values(name, ascending=False)
    alerts_at = validation[name].value_counts().sort_index(ascending=False).cumsum()
    alerts[name] = test[name] >= alerts_at[alerts_at <= CAPACITY * (1 - HEADROOM)].index.min()

    rows[name] = {
        "validation PR-AUC": average_precision_score(validation["is_laundering"], validation[name]),
        "test PR-AUC": average_precision_score(laundering, test[name]),
        "test recall": alerts.loc[laundering, name].mean(),
        "alerts on day 9": alerts.loc[test["day"] == 9, name].sum(),
        "alerts on day 10": alerts.loc[test["day"] == 10, name].sum(),
    }

pd.DataFrame.from_dict(rows, orient="index").round(3)

# %% [markdown]
# To compare the rankings alone, every model now gets the same number of alerts, i.e., the 1,000
# highest scores of each day. A bootstrap over whole schemes shows how much the difference from the
# deployed model could vary:

# %%
top = test.groupby("day")[list(variants)].rank(method="first", ascending=False) <= CAPACITY

graph = nx.Graph(zip(test.loc[laundering, "sender"], test.loc[laundering, "receiver"]))
schemes = enumerate(nx.connected_components(graph))
scheme_of = {account: number for number, accounts in schemes for account in accounts}

by_scheme = top[laundering].assign(laundering=1).groupby(test.loc[laundering, "sender"].map(scheme_of)).sum()
draws = np.random.default_rng(SEED).integers(0, len(by_scheme), (2000, len(by_scheme)))
sums = {column: by_scheme[column].to_numpy()[draws].sum(axis=1) for column in by_scheme}

rows = {}
for name in list(variants)[1:]:
    low, high = np.quantile((sums[name] - sums["Deployed"]) / sums["laundering"], [0.025, 0.975])
    difference = top.loc[laundering, name].mean() - top.loc[laundering, "Deployed"].mean()
    rows[name] = {"difference in recall": difference, "95% low": low, "95% high": high}

pd.DataFrame.from_dict(rows, orient="index").map("{:+.1%}".format)

# %% [markdown]
# Without currencies the recall falls by 0.6 points, which could be chance. The drifting features are
# worth 13 points, and shortening them to 72 hours costs 7.

# %% [markdown]
# ## 4. Currencies
#
# These are the share of legitimate payments that raise an alert, and the recall, in the currency with
# the most false alerts and in US dollars. The last column is the ratio of the two shares:

# %%
rows = {}
for name in ["Deployed", "No currencies"]:
    flagged = alerts.loc[~laundering, name].groupby(test["payment_currency"]).mean()
    recall = alerts.loc[laundering, name].groupby(test["payment_currency"]).mean()
    rows[name] = {
        "false alerts, riyals": flagged["Saudi Riyal"],
        "false alerts, dollars": flagged["US Dollar"],
        "recall, riyals": recall["Saudi Riyal"],
        "recall, dollars": recall["US Dollar"],
    }

currencies = pd.DataFrame.from_dict(rows, orient="index")
currencies["ratio"] = currencies["false alerts, riyals"] / currencies["false alerts, dollars"]
currencies.round(4)

# %% [markdown]
# Riyal payments also launder more often. These are the shares of laundering on the training days:

# %%
rates = y[train].groupby(features.loc[train, "payment_currency"]).mean()
rates.sort_values(ascending=False).map("{:.3%}".format)

# %% [markdown]
# Payments in riyals launder four times as often as those in US dollars, so the deployed model uses the
# currency as a sign of risk. Without it, legitimate riyal payments are flagged 1.3 times as often as
# dollar payments instead of 5.3 times. The model then finds 49 instead of 56 of the 78 laundering
# payments in riyals, but slightly more of those in dollars.

# %% [markdown]
# ## 5. Histories
#
# First, does the window remove the drift? The population stability index (PSI) is computed as in the
# error analysis, where values above 0.25 count as a significant change:


# %%
def psi(values: pd.Series) -> dict:
    edges = values[train].quantile(np.linspace(0, 1, 11)).unique()
    bins = pd.cut(values, [-np.inf, *edges[1:-1], np.inf])
    expected = bins[train].value_counts(normalize=True, sort=False) + 1e-6

    index = {}
    for number in (9, 10):
        actual = bins[day == number].value_counts(normalize=True, sort=False) + 1e-6
        index[f"day {number}"] = ((actual - expected) * np.log(actual / expected)).sum()
    return index


drift = {"Full history": features, "72-hour history": windowed}
drift = {name: pd.DataFrame({column: psi(table[column]) for column in DRIFTING}).T for name, table in drift.items()}
pd.concat(drift, axis=1).round(2)

# %% [markdown]
# Second, where do its alerts come from? The payments are split by the time since the same sender last
# paid the same receiver:

# %%
first = features.loc[test.index, "pair_count"] == 0
recent = windowed.loc[test.index, "pair_count"] > 0
last_paid = np.select([first, recent], ["1. Never", "2. Within 72 hours"], "3. Longer ago")

table = alerts[["Deployed", "72-hour histories"]].assign(payments=1, laundering=laundering)
table.groupby([test["day"], pd.Series(last_paid, index=test.index, name="last paid")]).sum()

# %%
minutes = features[["sender", "receiver", "timestamp"]].drop_duplicates()
gap = minutes["timestamp"] - minutes.groupby(["sender", "receiver"])["timestamp"].shift()
gap = features[["sender", "receiver", "timestamp"]].merge(minutes.assign(gap=gap))["gap"]

longer_ago = gap[(day == 9) & (gap > pd.Timedelta(hours=WINDOW_HOURS))]
weekly = longer_ago.dt.days.isin([6, 7])
print(f"Payments on day 9 that follow after 6-7 days: {weekly.sum():,} of {len(longer_ago):,}")

# %% [markdown]
# The window removes the drift, but it forgets payments that repeat every week. On Friday, September 9,
# many accounts pay the same receiver as a week before. These payments look like first payments, which
# are the strongest sign of laundering, and raise 1,908 alerts. The deployed model has a milder form of
# this problem, with 309 alerts for such payments.

# %% [markdown]
# ## Conclusions
#
# 1. **Currencies.** The model doesn't need them. At 1,000 alerts a day, its recall falls by 0.6 points
#    (95% interval -2.0 to +0.7), and legitimate riyal payments are flagged 1.3 instead of 5.3 times as
#    often as dollar payments. The currencies should be removed before a pilot.
# 2. **Drifting features.** The model needs them, since its recall falls by 13 points without them.
# 3. **Histories.** A window of 72 hours removes the drift but costs 7 points of recall and raises
#    2,740 alerts on day 9, because weekly payments look like first payments. A window must be longer
#    than the cycles of regular payments, and ten days of data are too few to test one. Until then, the
#    remedy is regular retraining.
