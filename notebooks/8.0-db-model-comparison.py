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
# # LightGBM Against XGBoost for AML Alert Triage
#
# The deployed model uses LightGBM. XGBoost is its closest rival, and it has the best published result
# on HI-Small. This notebook tunes XGBoost with the same features, days, and number of trials, and
# answers two questions:
#
# 1. Does XGBoost rank the payments of the validation day better than LightGBM?
# 2. Would it have changed the results on the test days?

# %% [markdown]
# ## Setup
#
# Optuna tunes XGBoost as it tuned LightGBM, and NetworkX groups the laundering into schemes:

# %%
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import optuna
from sklearn.metrics import average_precision_score
import xgboost as xgb

SEED = 2026
THREADS = 4
CAPACITY = 1000  # Alerts per day
HEADROOM = 0.10  # Share of the capacity kept free by the alert threshold

# %% [markdown]
# ## 1. Data
#
# The model card names the 23 features and the three categories among them. The models train on days
# 4-7, are compared on day 8, and are tested on days 9-10:

# %%
card = json.loads(Path("../models/model.json").read_text())
inputs, categories = card["inputs"], card["categories"]

features = pd.read_parquet(
    "../data/processed/features/hi-small",
    columns=["transaction_id", "timestamp", "period", "sender", "receiver", "is_laundering", *inputs],
    filters=[("period", "in", ["train", "validation", "test"])],
)
features = features.sort_values(["timestamp", "transaction_id"], ignore_index=True)

train = features["period"] == "train"
validation = features["period"] == "validation"
test = features["period"] == "test"

features.groupby("period", sort=False)["is_laundering"].agg(payments="size", laundering="sum")

# %% [markdown]
# XGBoost reads pandas categories directly. A category that is missing from the training days becomes
# a missing value, as in the LightGBM pipeline:

# %%
X = features[inputs].copy()
for name in categories:
    X[name] = pd.Categorical(X[name], categories=sorted(X.loc[train, name].unique()))

y = features["is_laundering"]

# %% [markdown]
# ## 2. Tuning
#
# The trees grow leaf by leaf, as in LightGBM, and the search covers the same seven settings with the
# same ranges. The only exception is the smallest leaf. LightGBM counts its rows, while XGBoost sums
# their second derivatives, which are far below 1 for rare laundering, so this range is lower:


# %%
def train_model(**settings) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(
        tree_method="hist",
        grow_policy="lossguide",
        max_depth=0,  # No limit, since max_leaves sets the size
        enable_categorical=True,
        random_state=SEED,
        n_jobs=THREADS,
        **settings,
    )
    return model.fit(X[train], y[train])


def pr_auc(rows: pd.Series, scores: np.ndarray) -> float:
    return average_precision_score(y[rows], scores)


def objective(trial: optuna.Trial) -> float:
    model = train_model(
        n_estimators=trial.suggest_int("n_estimators", 100, 1000, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        max_leaves=trial.suggest_int("max_leaves", 7, 127, log=True),
        min_child_weight=trial.suggest_float("min_child_weight", 0.01, 100, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 0.01, 100, log=True),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
    )
    return pr_auc(validation, model.predict_proba(X[validation])[:, 1])


# %% [markdown]
# Both searches have 30 trials, the same seed, and the same goal, i.e., the PR-AUC of the validation
# day:

# %%
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=30)

print(f"Best validation PR-AUC: {study.best_value:.3f}, trial {study.best_trial.number}")
study.best_params

# %% [markdown]
# ## 3. Comparison
#
# LightGBM's scores were saved by the ML pipeline. Each model gets its own alert threshold by the same
# rule, i.e., the lowest score with at most 900 alerts on the validation day:

# %%
scores = pd.read_parquet("../data/processed/scores/hi-small/scores.parquet", columns=["transaction_id", "score"])
result = features.loc[~train, ["transaction_id", "timestamp", "period", "sender", "receiver", "is_laundering"]]
result = result.merge(scores.rename(columns={"score": "LightGBM"}), on="transaction_id", validate="one_to_one")

best_model = train_model(**study.best_params)
result["XGBoost"] = best_model.predict_proba(X[~train])[:, 1]
result["day"] = result["timestamp"].dt.day


def compare(name: str) -> dict:
    on_validation = result[result["period"] == "validation"]
    on_test = result[result["period"] == "test"]

    ranked = on_validation.sort_values(name, ascending=False)
    threshold = ranked[name].iloc[int(CAPACITY * (1 - HEADROOM)) - 1]
    alerts = on_test[on_test[name] >= threshold]

    return {
        "validation PR-AUC": average_precision_score(on_validation["is_laundering"], on_validation[name]),
        "validation recall at capacity": ranked["is_laundering"].head(CAPACITY).sum() / ranked["is_laundering"].sum(),
        "test PR-AUC": average_precision_score(on_test["is_laundering"], on_test[name]),
        "test recall": alerts["is_laundering"].sum() / on_test["is_laundering"].sum(),
        "alerts on day 9": (alerts["day"] == 9).sum(),
        "alerts on day 10": (alerts["day"] == 10).sum(),
    }


pd.DataFrame({name: compare(name) for name in ["LightGBM", "XGBoost"]}).round(3)

# %% [markdown]
# A bootstrap over whole schemes shows whether the difference on the test days could be chance. Both
# models get the same number of alerts, i.e., the 1,000 highest scores of each day:

# %%
on_test = result[result["period"] == "test"]
ranks = on_test.groupby("day")[["LightGBM", "XGBoost"]].rank(method="first", ascending=False)
found = (ranks <= CAPACITY)[on_test["is_laundering"]]
laundering = on_test[on_test["is_laundering"]]

graph = nx.Graph(zip(laundering["sender"], laundering["receiver"]))
schemes = enumerate(nx.connected_components(graph))
scheme_of = {account: number for number, accounts in schemes for account in accounts}

by_scheme = found.assign(laundering=1).groupby(laundering["sender"].map(scheme_of)).sum()
draws = np.random.default_rng(SEED).integers(0, len(by_scheme), (2000, len(by_scheme)))

sums = {column: by_scheme[column].to_numpy()[draws].sum(axis=1) for column in by_scheme}
differences = (sums["XGBoost"] - sums["LightGBM"]) / sums["laundering"]
low, high = np.quantile(differences, [0.025, 0.975])

print(found.mean().map("{:.1%}".format).to_string())
print(f"XGBoost minus LightGBM: 95% interval {low:+.1%} to {high:+.1%}")

# %% [markdown]
# The interval includes zero, so the test days don't show a real difference.

# %% [markdown]
# ## Conclusions
#
# 1. **Ranking.** XGBoost ranks the validation day slightly better, with a PR-AUC of 0.568 against
#    0.563. A gain of 0.005 is small beside the 0.4 that the features add to LightGBM.
# 2. **Test days.** At the capacity of each day, XGBoost finds 58.2% of the laundering and LightGBM
#    57.5%, which could be chance (95% interval of the difference: -0.5 to +1.9 points). XGBoost
#    also exceeds the capacity on day 9, with 1,186 alerts against 1,147. LightGBM therefore stays.
