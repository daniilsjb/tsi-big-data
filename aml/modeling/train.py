"""Train the alert triage pipeline with tuned settings."""

import json
from pathlib import Path

import pandas as pd

import joblib
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

import typer

from loguru import logger

from aml.config import MODELS_DIR, PROCESSED_DATA_DIR
from aml.features import CATEGORIES, INPUTS

SEED = 2026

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


@app.command()
def main(
    features_dir: Path = PROCESSED_DATA_DIR / "features" / "hi-small",
    card_path: Path = MODELS_DIR / "model.json",
    model_path: Path = MODELS_DIR / "model.joblib",
) -> None:
    """Train the pipeline on the training days, with the settings recorded in the model card."""
    card = json.loads(card_path.read_text())
    features = pd.read_parquet(features_dir, filters=[("period", "==", "train")])
    features = features.sort_values(["timestamp", "transaction_id"], ignore_index=True)

    pipeline = build_pipeline(**card["settings"])
    pipeline.fit(features[INPUTS], features["is_laundering"], model__categorical_feature=CATEGORIES)

    joblib.dump(pipeline, model_path)
    logger.success(f"Trained on {len(features):,} transactions and saved to {model_path}")


if __name__ == "__main__":
    app()
