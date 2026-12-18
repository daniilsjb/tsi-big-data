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
# # Machine Learning Pipeline for AML Alert Triage
#
# This notebook trains the model behind the alert triage product. It starts from the feature table
# and ends with a saved pipeline that scores new transactions from those features. The model is
# checked against the success criteria of the EDA on test days that no model, setting, or threshold
# was fitted or tuned on. Each step answers one question:
#
# | Step       | Question                                         | Method                                         | Output                      |
# | ---------- | ------------------------------------------------ | ---------------------------------------------- | --------------------------- |
# | Pipeline   | Can one object score transactions from features? | Category encoding and LightGBM in one object   | An untrained pipeline       |
# | Imbalance  | Does rebalancing the classes help?               | No adjustment, class weights, or undersampling | A training set              |
# | Tuning     | How much does a hyperparameter search add?       | Optuna search on the validation day            | Hyperparameters             |
# | Decision   | Which threshold fits the analysts' capacity?     | Lowest score that leaves 10% of it free        | A threshold                 |
# | Evaluation | Does the model meet the success criteria?        | Test days, a bootstrap, and the risk table     | Test results                |
# | Saving     | What do deployment and the dashboard need?       | The fitted pipeline, its card, and scores      | Files for deployment and UI |

# %% [markdown]
# ## Setup
#
# The pipeline is built with scikit-learn and LightGBM, Optuna searches its hyperparameters, and
# joblib saves it. NetworkX groups the laundering of the test days into schemes:

# %%
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import joblib
import lightgbm as lgb
import optuna
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# %% [markdown]
# We define shared visualization settings for consistent plots:

# %%
LAUNDERING_COLOR = "#eb6834"
NEUTRAL_COLOR = "#52514e"
TREE_COLOR = "#008300"

plt.rcParams.update({
    "figure.dpi": 100,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e4e3df",
    "axes.axisbelow": True,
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
# The feature table has one row per HI-Small transaction, with its period, label, and typology. The
# warm-up (days 1-3) only builds account history. The model learns from the training days (4-7), is
# tuned and gets its threshold on the validation day (8), and is tested on the test days (9-10). The
# tail (days 11-18) is used only for a comparison with the
# [paper](https://arxiv.org/abs/2306.16424) that introduced the dataset (Altman et al., 2023):

# %%
features = pd.read_parquet("../data/processed/features/hi-small")
features = features.sort_values(["timestamp", "transaction_id"], ignore_index=True)

features.groupby("period", sort=False)["is_laundering"].agg(transactions="size", laundering="sum")

# %% [markdown]
# The model sees the payment format and both currencies, the log amount, the hour, three
# transaction flags, the pair's earlier payments, cumulative counts and hours since first seen for
# both accounts, the amount relative to the sender's mean, and three 24-hour windows. It never sees
# the IDs, the timestamp, or the day:

# %%
CATEGORIES = ["payment_format", "payment_currency", "receiving_currency"]
NUMBERS = [
    "log_amount",
    "cross_currency",
    "cross_bank",
    "self_transfer",
    "hour",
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
    "sender_sent_24h",
    "sender_usd_received_24h",
    "receiver_received_24h",
]
INPUTS = CATEGORIES + NUMBERS

period = features["period"]
train = (period == "train").to_numpy()
validation = (period == "validation").to_numpy()
test = (period == "test").to_numpy()

X = features[INPUTS]
y = features["is_laundering"]

# %% [markdown]
# Hours since first seen and the cumulative counts grow with the calendar, so the test days hold
# larger values than the training days:

# %%
longest_in_training = features.loc[train, "sender_age_hours"].max()
seen_longer = features.loc[test, "sender_age_hours"] > longest_in_training
print(f"Test-day senders seen for longer than any training-day sender: {seen_longer.mean():.0%}")

# %% [markdown]
# On the test days, 95% of the transactions have a sender seen for longer than any on the training
# days. Trees treat values above the training range like the largest values seen, so the effect is
# bounded, but the model still needs regular retraining.

# %% [markdown]
# ## 2. Pipeline
#
# The pipeline is a single scikit-learn object, so the same steps run in training and in the
# scoring service. It encodes the categories as integers, which LightGBM then treats as
# categories, and passes the numbers through. A category unseen in training becomes -1, which
# LightGBM reads as a missing value. The pipeline uses only library classes, so it loads wherever
# the same libraries are installed:

# %%
SEED = 2026
THREADS = 4  # Threads for LightGBM


def build_pipeline(**settings) -> Pipeline:
    """Chain the category encoding with a LightGBM classifier."""
    encode_categories = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encode = ColumnTransformer(
        [("categories", encode_categories, CATEGORIES)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = lgb.LGBMClassifier(random_state=SEED, n_jobs=THREADS, verbose=-1, **settings)
    return Pipeline([("encode", encode), ("model", model)])


def fit(pipeline: Pipeline, rows: np.ndarray) -> Pipeline:
    """Train a pipeline on the given rows, with the categories declared to LightGBM."""
    return pipeline.fit(X[rows], y[rows], model__categorical_feature=CATEGORIES)


build_pipeline()

# %% [markdown]
# Models are compared on the validation day by the two metrics of feature engineering. PR-AUC is
# computed as average precision, and recall at capacity is the share of the day's laundering among
# its 1,000 highest scores:

# %%
ANALYSTS = 40
ALERTS_PER_ANALYST = 25  # Per day
HOURS_PER_ANALYST = 8  # Per day
CAPACITY = ANALYSTS * ALERTS_PER_ANALYST  # Alerts per day
HOURS_TARGET = 1.42  # Analyst-hours per laundering transaction found

TEST_DAYS = [9, 10]
y_validation = y[validation]


def validate(pipeline: Pipeline) -> dict:
    """Measure the PR-AUC and the recall at capacity of a fitted pipeline on the validation day."""
    day_scores = pipeline.predict_proba(X[validation])[:, 1]
    top = np.argsort(-day_scores)[:CAPACITY]
    recall = y_validation.iloc[top].sum() / y_validation.sum()
    pr_auc = average_precision_score(y_validation, day_scores)
    return {"pr_auc": pr_auc, "recall_at_capacity": float(recall)}


# %% [markdown]
# ## 3. Imbalance
#
# Only 0.115% of the training transactions are laundering. With the fixed settings of feature
# engineering, we compare no adjustment with two common remedies. Class weights count each
# laundering transaction several times, at most until both classes have equal total weight.
# Undersampling keeps every laundering transaction but only a random 5% of the others:

# %%
FIXED_SETTINGS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 200,
    "reg_lambda": 10,
    "colsample_bytree": 0.7,
}

KEPT_SHARE = 0.05  # Share of legitimate training transactions kept by undersampling

legitimate_share = 1 - y[train].mean()
balanced_weight = legitimate_share / y[train].mean()

rng = np.random.default_rng(SEED)
undersampled = train & (y.to_numpy() | (rng.random(len(y)) < KEPT_SHARE))

strategies = {
    "No adjustment": (train, {}),
    "Class weights, 3 to 1": (train, {"scale_pos_weight": 3}),
    "Class weights, 30 to 1": (train, {"scale_pos_weight": 30}),
    f"Class weights, {balanced_weight:.0f} to 1": (train, {"scale_pos_weight": balanced_weight}),
    "Undersampling to 5%": (undersampled, {}),
}

imbalance = {}
for name, (rows, extra) in strategies.items():
    pipeline = fit(build_pipeline(**FIXED_SETTINGS, **extra), rows)
    imbalance[name] = {"training_rows": rows.sum(), **validate(pipeline)}

pd.DataFrame.from_dict(imbalance, orient="index").round(3)

# %% [markdown]
# No adjustment ranks best. Class weights of 3 to 1 change little, but larger ones lower the PR-AUC
# sharply. At 867 to 1, training is also numerically unstable: its PR-AUC varied between 0.011 and
# 0.035 across executions, always far below the rest. Undersampling keeps most of the PR-AUC with a
# twentieth of the rows, but it still ranks worse than training on all of them. The model therefore
# trains on all the rows without weights.

# %% [markdown]
# ## 4. Tuning
#
# Optuna searches the hyperparameters with a tree-structured Parzen estimator. After ten random
# trials, it proposes each new trial from the results of the earlier ones. Each trial trains on the
# training days and is scored by PR-AUC on the validation day, so the test days stay unseen. The
# search space covers the number and size of the trees, the learning rate, the regularization, and
# the sampling of rows and columns:

# %%
BAGGING = {"subsample_freq": 1}  # LightGBM ignores subsample unless this is above 0


def objective(trial: optuna.Trial) -> float:
    """Train a pipeline with the trial's settings and return its validation PR-AUC."""
    settings = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 2000, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 100, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        **BAGGING,
    }
    pipeline = fit(build_pipeline(**settings), train)
    return validate(pipeline)["pr_auc"]


# %% [markdown]
# We run 30 trials with a fixed seed and thread count, so the search can be repeated:

# %%
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=30)

print(f"Best validation PR-AUC: {study.best_value:.3f}, trial {study.best_trial.number}")
study.best_params

# %% [markdown]
# The search levels off within about ten trials and improves only slightly after that:

# %%
trials = study.trials_dataframe()
best_so_far = trials["value"].cummax()
fixed_pr_auc = imbalance["No adjustment"]["pr_auc"]

fig, ax = plt.subplots(figsize=(6.3, 2.6), layout="constrained")
ax.scatter(trials["number"], trials["value"], color=NEUTRAL_COLOR, s=14, label="Trial")
ax.plot(trials["number"], best_so_far, color=TREE_COLOR, linewidth=2, label="Best so far")
ax.axhline(fixed_pr_auc, color=NEUTRAL_COLOR, linestyle="--", linewidth=1, label="Fixed settings")
ax.set_xlabel("Trial")
ax.set_ylabel("Validation PR-AUC")
ax.legend(frameon=False, loc="lower right")
ax.set_title("Hyperparameter search")

save_figure(fig, "p5-pipeline-tuning")
plt.show()

# %% [markdown]
# The best trial grows three times as many trees as the fixed settings (900 against 300), with about
# half the leaves (15 against 31) and a lower learning rate (0.019 against 0.05). Its PR-AUC is only
# 0.004 higher.
#
# The final pipeline is trained once more with the best settings:

# %%
best_settings = {**study.best_params, **BAGGING}
pipeline = fit(build_pipeline(**best_settings), train)

scores = pipeline.predict_proba(X)[:, 1]
pd.Series(validate(pipeline)).round(3)

# %% [markdown]
# The retrained pipeline reproduces the best trial's PR-AUC. It finds 59.9% of the validation day's
# laundering at capacity, against 60.3% with the fixed settings. On one day with 539 laundering
# transactions, a recall is accurate to about ±4 points at best, so the two settings can't be told
# apart. The gain in PR-AUC is also optimistic because the same day selected the best of 30 trials.
# The tuned settings are kept because they maximize the tuning objective.

# %% [markdown]
# ## 5. Decision
#
# As in the value chain, transactions are scored as they arrive, so the alerts need a threshold that
# is fixed in advance. It's the lowest score at which the validation day stays within 90% of the
# capacity. The other 10% stays free because alert volumes vary from day to day:

# %%
HEADROOM = 0.10  # Share of the capacity kept free

alerts_at = pd.Series(scores[validation]).value_counts().sort_index(ascending=False).cumsum()
threshold = alerts_at[alerts_at <= CAPACITY * (1 - HEADROOM)].index.min()
alerted = scores >= threshold

print(f"Threshold: {threshold:.4f}")

# %% [markdown]
# Every transaction that scores at least 0.0634 becomes an alert.

# %% [markdown]
# ## 6. Evaluation
#
# The test days are evaluated here for the first time. After the success criteria, we look at how
# certain the recall is, why the alerts vary from day to day, what the model adds to the risk table,
# which laundering it misses, and what drives its alerts.
#
# ### 6.1. Success criteria
#
# These are the results of each test day, with the validation day for comparison. The analyst-hours
# are the team's 320 hours a day divided by the laundering found:

# %%
day = features["timestamp"].dt.day.rename("day")
flags = pd.DataFrame({"alerts": alerted, "laundering": y, "found": alerted & y})

daily = flags.groupby(day).sum().loc[[8, *TEST_DAYS]]
daily["recall"] = daily["found"] / daily["laundering"]
daily["precision"] = daily["found"] / daily["alerts"]
daily["hours_per_found"] = ANALYSTS * HOURS_PER_ANALYST / daily["found"]
daily["pr_auc"] = [average_precision_score(y[day == d], scores[day == d]) for d in daily.index]
daily.round(3)

# %% [markdown]
# Day 9 raises 1,147 alerts, 147 more than the analysts can review, while day 10 stays within
# capacity. Recall is 55.3% and 62.0% on the two days, and precision falls from 35.3% on the
# validation day to 24.8% and 28.1%. PR-AUC drops most on day 9, which has the lowest laundering
# rate of the three days:

# %%
laundering_rate = flags["laundering"].groupby(day).mean().loc[daily.index]
laundering_rate.map("{:.3%}".format)

# %% [markdown]
# The PR-AUC criterion compares the model with LightGBM on the raw attributes. As in feature
# engineering, this raw-attribute model uses the fixed settings, but it's now scored on the test
# days:

# %%
raw_attributes = ["amount_paid", "amount_received", "from_bank", "to_bank"]
tables = ["../data/processed/hi-small/transactions", "../data/processed/hi-small/tail"]
raw = pd.concat([pd.read_parquet(t, columns=["transaction_id", *raw_attributes]) for t in tables])
raw = features[["transaction_id", *CATEGORIES]].merge(raw, on="transaction_id", how="left")
raw[["from_bank", "to_bank"]] = raw[["from_bank", "to_bank"]].astype(int)
raw = raw.drop(columns="transaction_id").astype(dict.fromkeys(CATEGORIES, "category"))

raw_model = lgb.LGBMClassifier(**FIXED_SETTINGS, random_state=SEED, n_jobs=THREADS, verbose=-1)
raw_model.fit(raw[train], y[train])
raw_pr_auc = average_precision_score(y[test], raw_model.predict_proba(raw[test])[:, 1])

# %% [markdown]
# The F1 criterion uses the paper's split instead. It takes all transactions in time order,
# including the tail, and uses the first 60% for training and the last 20% for testing. F1 is
# measured on the laundering class at the paper's threshold of 0.5:

# %%
position = np.arange(len(features)) / len(features)
paper_train = position < 0.6
paper_test = position >= 0.8

paper_pipeline = fit(build_pipeline(**best_settings), paper_train)
paper_f1 = f1_score(y[paper_test], paper_pipeline.predict_proba(X[paper_test])[:, 1] >= 0.5)

tail_share = features.loc[paper_test & y.to_numpy(), "period"].eq("tail").mean()
print(f"F1 on the paper's split: {paper_f1:.1%}, {tail_share:.0%} of test laundering in the tail")
print(f"The paper's test starts on day {day[paper_test].min()}")

# %% [markdown]
# All five criteria of the EDA in one table:

# %%
test_recall = flags.loc[test, "found"].sum() / flags.loc[test, "laundering"].sum()
test_pr_auc = average_precision_score(y[test], scores[test])

most_alerts = daily.loc[TEST_DAYS, "alerts"].max()
worst_hours = daily.loc[TEST_DAYS, "hours_per_found"].max()

criteria = {
    "Alerts on the busiest test day, at most": (most_alerts, CAPACITY, most_alerts <= CAPACITY),
    "Analyst-hours per laundering found, at most": (
        round(worst_hours, 2),
        HOURS_TARGET,
        worst_hours <= HOURS_TARGET,
    ),
    "Recall, at least": (round(test_recall, 3), 0.5, test_recall >= 0.5),
    "PR-AUC, above the raw attributes": (
        round(test_pr_auc, 3),
        round(raw_pr_auc, 3),
        test_pr_auc > raw_pr_auc,
    ),
    "F1 on the paper's split, at least": (round(paper_f1, 3), 0.5, paper_f1 >= 0.5),
}
columns = ["result", "target", "met"]
pd.DataFrame.from_dict(criteria, orient="index", columns=columns, dtype=object)

# %% [markdown]
# The model meets four of the five criteria. Each laundering transaction found costs at most 1.17
# analyst-hours, within the target of 1.42. Recall clears its target by 8 points, and PR-AUC is four
# times that of the raw-attribute model. F1 is about 2 points below the paper's best of 62.9-63.2%.
# However, the paper's split is optimistic: its test starts on day 8, which guided the tuning, and
# 36% of its test laundering falls in the tail. The capacity criterion isn't met because the fixed
# threshold raises 1,147 alerts on day 9.

# %% [markdown]
# ### 6.2. Uncertainty
#
# The recall rests on fewer than a thousand laundering transactions. They aren't independent because
# the transactions of one scheme share accounts. The bootstrap below therefore resamples whole
# schemes, which are groups of laundering transactions linked by shared accounts:

# %%
is_test_laundering = test & y.to_numpy()
test_laundering = features[is_test_laundering].assign(caught=alerted[is_test_laundering])

graph = nx.Graph(zip(test_laundering["sender"], test_laundering["receiver"]))
components = nx.connected_components(graph)
scheme_of = {account: i for i, accounts in enumerate(components) for account in accounts}
scheme = test_laundering["sender"].map(scheme_of)
by_scheme = test_laundering.groupby(scheme)["caught"].agg(["sum", "size"])

draws = np.random.default_rng(SEED).integers(0, len(by_scheme), (2000, len(by_scheme)))
found_draws = by_scheme["sum"].to_numpy()[draws].sum(axis=1)
laundering_draws = by_scheme["size"].to_numpy()[draws].sum(axis=1)
low, high = np.quantile(found_draws / laundering_draws, [0.025, 0.975])

print(f"{len(by_scheme)} schemes. Recall: {test_recall:.1%}, 95% interval {low:.1%} to {high:.1%}")

# %% [markdown]
# The interval spans 16.5 points, and its lower end falls just below the 50% target. Two test days
# therefore can't confirm that the recall would stay above the target on other days.

# %% [markdown]
# ### 6.3. Alert volume
#
# Alerts and transactions per day, from the training days to the test days, show why day 9 fails:

# %%
weekday = features["timestamp"].dt.day_name().rename("weekday")
by_day = flags.groupby([day, weekday])

volume = by_day[["laundering", "found", "alerts"]].sum().loc[4:10]
volume.insert(0, "transactions", by_day.size())
volume["alerts_per_100k"] = volume["alerts"] / volume["transactions"] * 100_000
volume["false_per_100k"] = (volume["alerts"] - volume["found"]) / volume["transactions"] * 100_000
volume.round().astype(int)

# %% [markdown]
# On weekdays, the alerts follow the number of transactions: the threshold alerts 175-196 of every
# 100,000. Day 9 is a Friday and the only weekday outside the training and validation days. It
# alerts 175 per 100,000, no more than days 5-8, so its excess comes from volume. It has 36% more
# transactions than any training or validation day but less laundering than the validation day, so
# its extra alerts are false. The only earlier Friday is day 2:

# %%
print(f"Transactions on day 2: {day.value_counts()[2]:,}")

# %% [markdown]
# Day 2 was even busier, with 754,449 transactions. However, it falls in the warm-up, so neither the
# model nor the threshold was fitted on a Friday.
#
# Weekends have less than half the transactions but nearly as many alerts. They hold nearly as much
# laundering, and their legitimate transactions are alerted more than twice as often. This is why
# day 10, a Saturday, also comes within 25 alerts of the capacity.
#
# The analysts need a rule for busy days. One option is a _capped rule_: the threshold still raises
# alerts as transactions arrive, but the analysts review each day's alerts in score order, up to the
# capacity of 1,000:

# %%
test_alerts = test & alerted
queue = pd.DataFrame({"day": day, "score": scores, "laundering": y})[test_alerts]
reviewed = queue.sort_values("score", ascending=False).groupby("day").head(CAPACITY)
capped = reviewed.groupby("day")["laundering"].agg(reviewed="size", found="sum")
capped["recall"] = capped["found"] / daily["laundering"]
capped["hours_per_found"] = ANALYSTS * HOURS_PER_ANALYST / capped["found"]

capped_recall = capped["found"].sum() / y[test].sum()
capped_precision = capped["found"].sum() / capped["reviewed"].sum()
print(f"Reviewed on the test days: recall {capped_recall:.1%}, precision {capped_precision:.1%}")
capped.round(3)

# %% [markdown]
# On day 9, the 147 lowest alerts are left for later. Only 9 of them are laundering, so the recall
# falls only from 58.4% to 57.4%. However, the rule was devised after seeing the test days, so it's
# an untested proposal for the next iteration. The capacity criterion remains unmet.

# %% [markdown]
# ### 6.4. Against the risk table
#
# The model has to beat the risk table of the value chain, which scores transactions by the smoothed
# laundering rates of 842 segments. Both are tested on the same days, and their thresholds follow the
# same rule:

# %%
RISK_TABLE_ALERTS = {9: 838, 10: 823}  # Alerts per test day in the value chain
RISK_TABLE_FOUND = 480  # Laundering found on the test days in the value chain

risk_table = {
    "alerts": sum(RISK_TABLE_ALERTS.values()),
    "recall": RISK_TABLE_FOUND / y[test].sum(),
    "precision": RISK_TABLE_FOUND / sum(RISK_TABLE_ALERTS.values()),
}

model_found = flags.loc[test, "found"].sum()
model_result = {
    "alerts": flags.loc[test, "alerts"].sum(),
    "recall": test_recall,
    "precision": model_found / flags.loc[test, "alerts"].sum(),
}

print(f"Laundering found: {model_found}, {model_found - RISK_TABLE_FOUND} more than the table")
pd.DataFrame({"Risk table": risk_table, "LightGBM pipeline": model_result}).T.round(3)

# %% [markdown]
# The model finds 78 more laundering transactions, which adds 8.2 points of recall. However, it also
# raises 461 more alerts, so part of the gain may come from using more of the capacity. To compare
# only the rankings, we give the model as many alerts on each test day as the risk table:

# %%
ranked = queue.sort_values("score", ascending=False)
rank_in_day = ranked.groupby("day").cumcount()
same_workload = ranked[rank_in_day < ranked["day"].map(RISK_TABLE_ALERTS)]

same_found = same_workload["laundering"].sum()
same_recall = same_found / y[test].sum()
gain = (same_recall - risk_table["recall"]) * 100

print(f"Laundering found with the same alerts: {same_found}, {same_found - RISK_TABLE_FOUND} more")
print(f"Recall with the risk table's alerts: {same_recall:.1%}, {gain:.1f} points above it")

# %% [markdown]
# The model still finds 53 more laundering transactions than the risk table, or 5.5 points of recall.
# About two-thirds of the gain (53 of 78) therefore comes from a better ranking, and the rest from
# the extra alerts.

# %% [markdown]
# ### 6.5. Typologies
#
# Recall by laundering typology shows which schemes the model misses. Laundering outside the
# patterns file forms its own group, in gray:

# %%
typology = test_laundering["typology"].str.capitalize().fillna("Untyped")
by_typology = test_laundering.groupby(typology)["caught"].agg(laundering="size", recall="mean")
by_typology = by_typology.sort_values("recall")

fig, ax = plt.subplots(figsize=(6.3, 3.0), layout="constrained")
colors = np.where(by_typology.index == "Untyped", NEUTRAL_COLOR, LAUNDERING_COLOR)
bars = ax.barh(by_typology.index, by_typology["recall"], color=colors, height=0.65)
labels = [f"{r:.0%} of {n}" for r, n in zip(by_typology["recall"], by_typology["laundering"])]
ax.bar_label(bars, labels=labels, padding=3)
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_xlim(0, 1.15)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Recall on the test days")
ax.set_title("Recall by laundering typology")

save_figure(fig, "p5-pipeline-typologies")
plt.show()

# %% [markdown]
# The model catches at least 82% of every typology but only 9% of the untyped laundering. Untyped
# laundering makes up 39% of the test laundering and accounts for most of the misses. As the EDA
# found, it looks much like ordinary activity.
#
# Some attempts launder on both the training days and the test days, so the model may have learned
# from their earlier transactions:

# %%
train_attempts = features.loc[train & y.to_numpy(), "attempt_id"]
test_attempts = pd.Series(test_laundering["attempt_id"].dropna().unique())
seen = test_attempts.isin(train_attempts)
print(f"Test-day attempts also in training: {seen.sum()} of {len(seen)}, {seen.mean():.0%}")

# %% [markdown]
# In a bank, labels arrive only after an investigation, so the labels of the last days would still be
# missing. The recall on these 41% of the attempts is therefore likely optimistic.

# %% [markdown]
# ### 6.6. Explanations
#
# LightGBM splits each score into one contribution per feature (SHAP values, in log-odds), so every
# alert can say why it was raised. This is their mean absolute size over the test days' alerts:

# %%
encoded = pipeline["encode"].transform(X[test_alerts])
values = pipeline["model"].predict(encoded, pred_contrib=True)
contributions = pd.DataFrame(values[:, :-1], columns=encoded.columns, index=X.index[test_alerts])

mean_impact = contributions.abs().mean().sort_values(ascending=False)
mean_impact.head(10).round(2)

# %% [markdown]
# The pair's history leads by far, followed by the payment format and the amount. The same three
# factors led the feature importance in feature engineering.

# %% [markdown]
# ## 7. Saving
#
# The fitted pipeline is saved with joblib, together with a model card that records what the
# scoring service and the dashboard need to know about it:

# %%
MODELS_DIR = Path("../models")

joblib.dump(pipeline, MODELS_DIR / "model.joblib")

card = {
    "inputs": INPUTS,
    "categories": CATEGORIES,
    "threshold": float(threshold),
    "alert_budget": CAPACITY,
    "headroom": HEADROOM,
    "settings": best_settings,
    "training_days": "2022-09-04 to 2022-09-07",
    "test_results": {key: float(value) for key, value in model_result.items()},
    "versions": {"scikit-learn": sklearn.__version__, "lightgbm": lgb.__version__},
}
with open(MODELS_DIR / "model.json", "w") as f:
    json.dump(card, f, indent=2)

# %% [markdown]
# Loading the file back gives exactly the same scores:

# %%
reloaded = joblib.load(MODELS_DIR / "model.joblib")
assert np.array_equal(reloaded.predict_proba(X[test])[:, 1], scores[test])

# %% [markdown]
# Finally, the scores of the validation and test days are written for the dashboard, with the
# explanations of the test days' alerts:

# %%
SCORES_DIR = Path("../data/processed/scores/hi-small")
SCORES_DIR.mkdir(parents=True, exist_ok=True)

scored = validation | test
keys = ["transaction_id", "timestamp", "sender", "receiver", "is_laundering", "typology"]
scores_table = features.loc[scored, keys].assign(score=scores[scored], alert=alerted[scored])
scores_table.to_parquet(SCORES_DIR / "scores.parquet", index=False)

explanations = contributions.assign(transaction_id=features.loc[test_alerts, "transaction_id"])
explanations.to_parquet(SCORES_DIR / "explanations.parquet", index=False)
len(scores_table), len(contributions)

# %% [markdown]
# ## Conclusions
#
# The model meets four of the five success criteria of the EDA:
#
# | Criterion                          | Target        | Result                          | Met |
# | ---------------------------------- | ------------- | ------------------------------- | --- |
# | Alerts per test day                | At most 1,000 | 1,147 on day 9, 975 on day 10   | No  |
# | Analyst-hours per laundering found | At most 1.42  | 1.13 on day 9, 1.17 on day 10   | Yes |
# | Recall at the threshold            | At least 50%  | 58.4% (95% interval 49.8-66.3%) | Yes |
# | PR-AUC above the raw attributes    | Above 0.125   | 0.514                           | Yes |
# | F1 on the paper's split            | At least 50%  | 60.8% (paper: 62.9-63.2%)       | Yes |
#
# - **One pipeline.** A single scikit-learn object encodes the categories and scores the
#   transactions, and a reloaded copy gives exactly the same scores.
# - **Features over settings.** PR-AUC on the test days is four times that of LightGBM on the raw
#   attributes. In contrast, class weights and undersampling only lower the PR-AUC, and tuning adds
#   just 0.004 to it on the validation day.
# - **Capacity.** The threshold of 0.0634 leaves 10% of the capacity free on the validation day.
#   However, weekday alerts follow the number of transactions, so it fails on day 9, a Friday with
#   36% more transactions than any training or validation day. Reviewing only the 1,000 highest
#   alerts of each day would still find 57.4%, but that rule was devised after seeing the test days.
# - **Recall.** The model finds 58.4% of the test laundering, against 50.2% for the risk table, and
#   still 55.8% with the risk table's number of alerts. With only two test days, the lower end of its
#   95% interval falls just below the target.
# - **Typologies.** The model catches 82-95% of the laundering in each typology but only 9% of the
#   untyped laundering, which is 39% of the test laundering. A higher recall depends mainly on
#   catching it.
# - **Deployment.** The scoring service loads the saved pipeline and its threshold, and the dashboard
#   reads the scores and explanations saved here.
