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
# # Error Analysis and Peak Load for AML Alert Triage
#
# This notebook looks for weaknesses of the deployed model that its overall results hide. It reads
# the saved scores of the test days and trains no model. It answers six questions:
#
# 1. Which payment formats does the model miss?
# 2. Does it do better on laundering attempts that it has partly seen in training?
# 3. Are legitimate payments flagged equally often in every currency?
# 4. How many payments a second would the scoring service have to handle at peak times?
# 5. Does the model find more than a simple baseline, or could its gain be chance?
# 6. Which features drift between the training days and the test days?

# %% [markdown]
# ## Setup
#
# DuckDB reads only the columns and days that each question needs, so the notebook runs in seconds:

# %%
import json
from pathlib import Path

import duckdb
import networkx as nx
import numpy as np
import pandas as pd

con = duckdb.connect()
con.execute("SET threads = 2")
con.execute("SET enable_progress_bar = false")

SMALL = "read_parquet('../data/processed/hi-small/transactions/day=*/*.parquet')"
LARGE = "read_parquet('../data/processed/hi-large/transactions/day=*/*.parquet')"
SCORES = "read_parquet('../data/processed/scores/hi-small/scores.parquet')"
FEATURES = "read_parquet('../data/processed/features/hi-small/day=*/*.parquet')"

# %% [markdown]
# ## 1. Test days
#
# The saved scores cover the validation day and the test days. We keep the test days (September 9
# and 10) and add the payment format, currency, and attempt of each payment:

# %%
con.execute(f"""
    CREATE TABLE test AS
    SELECT
        payment_format, payment_currency, attempt_id,
        payments.is_laundering, alert, alert AND payments.is_laundering AS found
    FROM {SMALL} AS payments
    JOIN {SCORES} AS scores USING (transaction_id)
    WHERE payments.timestamp >= '2022-09-09'
""")

con.execute("""
    SELECT
        count(*) AS payments,
        count(*) FILTER (is_laundering) AS laundering,
        count(*) FILTER (alert) AS alerts,
        count(*) FILTER (found) AS found
    FROM test
""").df()

# %% [markdown]
# These are the test results of the ML pipeline: 2,122 alerts find 558 of the 956 laundering
# payments.

# %% [markdown]
# ## 2. Payment formats
#
# Recall by typology does not show whether the model depends on a single signal. Payment format is
# the strongest one, so we count the laundering and the alerts of each format:

# %%
con.execute("""
    SELECT
        payment_format,
        count(*) AS payments,
        count(*) FILTER (is_laundering) AS laundering,
        count(*) FILTER (alert) AS alerts,
        count(*) FILTER (found) AS found
    FROM test
    GROUP BY payment_format
    ORDER BY laundering DESC
""").df()

# %% [markdown]
# Everything that the model finds is an ACH payment. It misses all 122 laundering payments in other
# formats, which are 13% of the laundering. The split by attempt shows where they belong:

# %%
con.execute("""
    SELECT
        attempt_id IS NOT NULL AS in_attempt,
        payment_format = 'ACH' AS ach,
        count(*) AS laundering,
        count(*) FILTER (found) AS found
    FROM test
    WHERE is_laundering
    GROUP BY ALL
    ORDER BY ALL DESC
""").df()

# %% [markdown]
# All but one of them are untyped. Format alone does not explain the low recall of untyped
# laundering, however, since the model finds only 34 of its 250 ACH payments.

# %% [markdown]
# ## 3. Attempts seen in training
#
# Some attempts last several days. The model may have learned from their earlier payments on the
# training days (4-7). We compare them with attempts that began on the validation day (8) and on the
# test days:

# %%
con.execute(f"""
    WITH attempts AS (
        SELECT
            attempt_id,
            min(timestamp) AS start,
            count(*) FILTER (timestamp >= '2022-09-04' AND timestamp < '2022-09-08') > 0 AS in_training
        FROM {SMALL}
        WHERE attempt_id IS NOT NULL
        GROUP BY attempt_id
    )
    SELECT
        CASE
            WHEN in_training THEN '1. Laundered on the training days'
            WHEN start < '2022-09-09' THEN '2. Began on the validation day'
            ELSE '3. Began on the test days'
        END AS attempt,
        count(DISTINCT attempt_id) AS attempts,
        count(*) AS laundering,
        count(*) FILTER (found) AS found,
        round(100 * count(*) FILTER (found) / count(*), 1) AS recall
    FROM test
    JOIN attempts USING (attempt_id)
    GROUP BY attempt
    ORDER BY attempt
""").df()

# %% [markdown]
# Of the 174 attempts on the test days, 72 (41%) also laundered on the training days. The model finds
# 95% of their laundering, but 82% of the laundering in attempts that began on the test days. It
# therefore generalizes to new attempts, but the overall recall is slightly optimistic.

# %% [markdown]
# ## 4. Currencies
#
# A legitimate customer bears the cost of a false alert. This is the share of legitimate payments
# that raise one, by the currency of the payment:

# %%
con.execute("""
    SELECT
        payment_currency,
        count(*) AS legitimate,
        count(*) FILTER (alert) AS flagged,
        round(100 * count(*) FILTER (alert) / count(*), 2) AS flagged_percent
    FROM test
    WHERE NOT is_laundering
    GROUP BY payment_currency
    ORDER BY flagged_percent DESC
""").df()

# %% [markdown]
# Legitimate payments in Saudi riyals are flagged 5.3 times as often as those in US dollars (0.80%
# against 0.15%). At a real bank, currency could stand in for nationality.

# %% [markdown]
# ## 5. Peak load
#
# The scoring service must keep up with the busiest minute. HI-Large has 35 times as many payments
# as HI-Small, so it shows what a larger bank would need:

# %%
con.execute(f"""
    WITH minutes AS (
        SELECT 'HI-Small' AS variant, timestamp, count(*) AS payments FROM {SMALL} GROUP BY ALL
        UNION ALL
        SELECT 'HI-Large', timestamp, count(*) FROM {LARGE} GROUP BY ALL
    )
    SELECT
        variant,
        round(avg(payments) / 60, 1) AS mean_per_second,
        round(max(payments) / 60, 1) AS peak_per_second,
        arg_max(timestamp, payments) AS busiest_minute
    FROM minutes
    GROUP BY variant
    ORDER BY peak_per_second
""").df()

# %% [markdown]
# The busiest minute of HI-Large has 1,383 payments a second. That is more than the 642 a second
# that one client reaches with single requests, but far below the 15,753 a second in batches of 100.

# %% [markdown]
# ## 6. Gain over the baseline
#
# The baseline is the risk table of the data value chain. It scores a payment by the past laundering
# rate of its segment: its format, amount band, whether it is a first payment, and how many
# counterparties both accounts had before. Self-transfers have no counterparties, so they get a
# level of their own. The saved features hold all five factors:

# %%
con.execute(f"""
    CREATE TABLE segments AS
    SELECT
        transaction_id, period, features.is_laundering,
        (
            features.payment_format,
            [amount_in_usd > edge FOR edge IN [100, 1e3, 5e3, 2e4, 1e5, 1e7]],
            pair_count = 0,
            CASE WHEN NOT self_transfer THEN [receiver_senders > level FOR level IN [0, 1, 5, 20]] END,
            CASE WHEN NOT self_transfer THEN [sender_receivers > level FOR level IN [0, 1, 5, 20]] END
        ) AS segment
    FROM {FEATURES} AS features
    JOIN {SMALL} AS payments USING (transaction_id)
    WHERE period IN ('train', 'validation', 'test')
""")

con.execute("""
    CREATE TABLE baseline AS
    WITH
        overall AS (SELECT avg(is_laundering::INT) AS rate FROM segments WHERE period = 'train'),
        rates AS (
            SELECT segment, (sum(is_laundering::INT) + 10 * any_value(rate)) / (count(*) + 10) AS score
            FROM segments, overall
            WHERE period = 'train'
            GROUP BY segment
        )
    SELECT transaction_id, period, coalesce(score, rate) AS score
    FROM segments
    LEFT JOIN rates USING (segment), overall
""")

con.execute("SELECT count(DISTINCT segment) AS segments FROM segments WHERE period = 'train'").df()

# %% [markdown]
# Its threshold follows the same rule as the model's: the lowest score with at most 900 alerts on the
# validation day. To compare only the rankings, the model then gets as many alerts on each test day as
# the baseline:

# %%
con.execute("""
    CREATE TABLE curve AS
    SELECT score, sum(count(*)) OVER (ORDER BY score DESC) AS alerts
    FROM baseline
    WHERE period = 'validation'
    GROUP BY score
""")

test = con.execute(f"""
    SELECT
        day(timestamp) AS day, sender, receiver, is_laundering,
        scores.score AS model_score, alert AS model,
        baseline.score >= (SELECT min(score) FROM curve WHERE alerts <= 900) AS baseline
    FROM {SCORES} AS scores
    JOIN baseline USING (transaction_id)
    WHERE baseline.period = 'test'
    ORDER BY transaction_id
""").df()

rank = test.groupby("day")["model_score"].rank(method="first", ascending=False)
test["model_same_alerts"] = rank <= test.groupby("day")["baseline"].transform("sum")

rules = ["baseline", "model_same_alerts", "model"]
laundering = test[test["is_laundering"]]
found = laundering[rules].sum()

found.to_frame("found").assign(alerts=test[rules].sum(), recall=(found / len(laundering)).round(3))

# %% [markdown]
# These are the results of the value chain and the ML pipeline. With as few alerts as the baseline, the
# model finds 53 more laundering payments, or 5.5 points of recall. As for the recall of the ML
# pipeline, a bootstrap over whole schemes shows how much this gain could vary:

# %%
graph = nx.Graph(zip(laundering["sender"], laundering["receiver"]))
schemes = enumerate(nx.connected_components(graph))
scheme_of = {account: number for number, accounts in schemes for account in accounts}

by_scheme = laundering.groupby(laundering["sender"].map(scheme_of))[[*rules, "is_laundering"]].sum()
draws = np.random.default_rng(2026).integers(0, len(by_scheme), (2000, len(by_scheme)))

sums = {column: by_scheme[column].to_numpy()[draws].sum(axis=1) for column in by_scheme}
gains = (sums["model_same_alerts"] - sums["baseline"]) / sums["is_laundering"]

low, high = np.quantile(gains, [0.025, 0.975])
print(f"{len(by_scheme)} schemes. Gain in recall: 95% interval {low:.1%} to {high:.1%}")

# %% [markdown]
# The whole interval lies above zero, so the gain is unlikely to be chance.

# %% [markdown]
# ## 7. Feature drift
#
# A monitoring system would compare the features of each day with those of the training days. The
# population stability index (PSI) does this in one number: the values are split into bins, and the
# index grows as the shares of the bins move apart. By a common rule of thumb, a PSI above 0.25 is a
# significant change. Numbers get ten bins with equal shares of the training days, while categories
# and flags are their own bins:

# %%
inputs = json.loads(Path("../models/model.json").read_text())["inputs"]

daily_features = con.execute(f"""
    SELECT day(timestamp) AS day, {", ".join(inputs)}
    FROM {FEATURES}
    WHERE period IN ('train', 'test')
""").df()

in_training = daily_features["day"] <= 7


def to_bins(values: pd.Series) -> pd.Series:
    if values.nunique() <= 24:
        return values.astype(str)

    edges = values[in_training].quantile(np.linspace(0, 1, 11)).unique()
    return pd.cut(values, [-np.inf, *edges[1:-1], np.inf]).astype(str)


def psi(expected: pd.Series, actual: pd.Series) -> float:
    shares = pd.concat([expected.value_counts(normalize=True), actual.value_counts(normalize=True)], axis=1)
    shares = shares.fillna(0) + 1e-6
    return ((shares.iloc[:, 1] - shares.iloc[:, 0]) * np.log(shares.iloc[:, 1] / shares.iloc[:, 0])).sum()


drift = {}
for name in inputs:
    bins = to_bins(daily_features[name])
    drift[name] = {f"day {day}": psi(bins[in_training], bins[daily_features["day"] == day]) for day in (9, 10)}

drift = pd.DataFrame.from_dict(drift, orient="index")
drift.sort_values("day 10", ascending=False).round(2)

# %%
print(f"Features above 0.25 on both days: {(drift > 0.25).all(axis=1).sum()} of {len(drift)}")

# %% [markdown]
# The features above the limit are the hours since both accounts were first seen and counts of all
# earlier payments. These grow with the calendar, while the attributes of the payment itself and the
# 24-hour totals stay stable. `9.0-db-feature-removal` tests what the model loses without this drift.

# %% [markdown]
# ## Conclusions
#
# 1. **Formats.** The model finds laundering only in ACH payments and misses all 122 laundering
#    payments in other formats. A real launderer could avoid ACH.
# 2. **Attempts.** It finds 95% of the laundering in attempts that also laundered on the training
#    days, but 82% in attempts that began on the test days. The test recall is slightly optimistic.
# 3. **Currencies.** Legitimate payments in Saudi riyals are flagged five times as often as those in
#    US dollars.
# 4. **Load.** A bank as busy as HI-Large would have to score its payments in batches at peak times.
# 5. **Gain.** With as few alerts as the baseline, the model finds 5.5 points more of the laundering
#    (95% interval 2.8-8.6).
# 6. **Drift.** Six of the 23 features drift beyond the common limit, and all of them grow with the
#    calendar.
