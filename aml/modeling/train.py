"""Train the alert triage pipeline, set its alert threshold, and score the later days.

This follows `notebooks/5.0-db-ml-pipeline`, which also chose the settings and the threshold rule.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import joblib
import lightgbm as lgb
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

import typer

from loguru import logger

from aml.config import MODELS_DIR, PROCESSED_DATA_DIR
from aml.features import CATEGORIES, INPUTS

SEED = 2026
THREADS = 4  # The trees depend slightly on the number of threads

# The best of 30 Optuna trials on the validation day
SETTINGS = {
    "n_estimators": 900,
    "learning_rate": 0.01894544877524003,
    "num_leaves": 15,
    "min_child_samples": 1110,
    "reg_lambda": 3.9874057152138116,
    "colsample_bytree": 0.8731912556090956,
    "subsample": 0.8464604143995338,
    "subsample_freq": 1,
}

CAPACITY = 1000  # Alerts that the analysts can review per day
HEADROOM = 0.10  # Share of the capacity that the threshold keeps free for busier days

app = typer.Typer()


def build_pipeline(**settings) -> Pipeline:
    """Chain the category encoding with a LightGBM classifier."""
    encode_categories = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encode = ColumnTransformer(
        [("categories", encode_categories, CATEGORIES)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

    model = lgb.LGBMClassifier(random_state=SEED, verbose=-1, **settings)
    return Pipeline([("encode", encode.set_output(transform="pandas")), ("model", model)])


def alert_threshold(scores: np.ndarray) -> float:
    """Return the lowest score at which the validation day stays within the capacity minus the headroom."""
    alerts_at = pd.Series(scores).value_counts().sort_index(ascending=False).cumsum()
    return float(alerts_at[alerts_at <= CAPACITY * (1 - HEADROOM)].index.min())


def explain(pipeline: Pipeline, rows: pd.DataFrame) -> pd.DataFrame:
    """Split each score into one contribution per feature (SHAP values, in log-odds)."""
    encoded = pipeline["encode"].transform(rows[INPUTS])
    values = pipeline["model"].predict(encoded, pred_contrib=True)
    contributions = pd.DataFrame(values[:, :-1], columns=encoded.columns)
    return contributions.assign(transaction_id=rows["transaction_id"].to_numpy())


@app.command()
def main(
    features_dir: Path = PROCESSED_DATA_DIR / "features" / "hi-small",
    models_dir: Path = MODELS_DIR,
    scores_dir: Path = PROCESSED_DATA_DIR / "scores" / "hi-small",
) -> None:
    """Train on the training days, set the threshold on the validation day, and score both later periods."""
    periods = ["train", "validation", "test"]
    features = pd.read_parquet(features_dir, filters=[("period", "in", periods)])
    features = features.sort_values(["timestamp", "transaction_id"], ignore_index=True)

    train = features["period"] == "train"
    scored = features[~train].reset_index(drop=True)
    validation, test = scored["period"] == "validation", scored["period"] == "test"

    X, y = features.loc[train, INPUTS], features.loc[train, "is_laundering"]
    pipeline = build_pipeline(n_jobs=THREADS, **SETTINGS)
    pipeline.fit(X, y, model__categorical_feature=CATEGORIES)

    scored["score"] = pipeline.predict_proba(scored[INPUTS])[:, 1]
    threshold = alert_threshold(scored.loc[validation, "score"].to_numpy())
    scored["alert"] = scored["score"] >= threshold

    alerts = scored[test & scored["alert"]]
    found = alerts["is_laundering"].sum()

    card = {
        "inputs": INPUTS,
        "categories": CATEGORIES,
        "threshold": threshold,
        "alert_budget": CAPACITY,
        "headroom": HEADROOM,
        "settings": SETTINGS,
        "training_days": "2022-09-04 to 2022-09-07",
        "test_results": {
            "alerts": float(len(alerts)),
            "recall": float(found / scored.loc[test, "is_laundering"].sum()),
            "precision": float(found / len(alerts)),
        },
        "versions": {"scikit-learn": sklearn.__version__, "lightgbm": lgb.__version__},
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, models_dir / "model.joblib")
    (models_dir / "model.json").write_text(json.dumps(card, indent=2))

    scores_dir.mkdir(parents=True, exist_ok=True)
    keys = ["transaction_id", "timestamp", "sender", "receiver", "is_laundering", "typology", "score", "alert"]
    scored[keys].to_parquet(scores_dir / "scores.parquet", index=False)
    explain(pipeline, alerts).to_parquet(scores_dir / "explanations.parquet", index=False)

    recall = card["test_results"]["recall"]
    logger.success(f"Threshold {threshold:.4f}: {len(alerts):,} alerts on the test days, recall {recall:.1%}")


if __name__ == "__main__":
    app()
