"""Download the raw AMLworld files and check that they are the expected version."""

import hashlib
import os
from pathlib import Path

import typer

from loguru import logger

from aml.config import RAW_DATA_DIR

app = typer.Typer()

DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/versions/8"

CHECKSUMS = {
    "HI-Small_Trans.csv": "b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040",
    "HI-Small_Patterns.txt": "2c546b5ce6009e73851f0139af053cf845f08bf92f3bc82fe1eb937dec2ef39b",
    "HI-Medium_Trans.csv": "3126afb8155e7c8815d62bc5370549a7b5ae6bf7dfe872b3cd7813e66a3d7ff5",
    "HI-Medium_Patterns.txt": "d612cd7ed6f7761c0e36f3b788dfbae68aa0842c77145b192c777c22daba5c9f",
    "HI-Large_Trans.csv": "d13635e297c64673826217631fb88d635c4f506052e1bde833895eda2a65c3f2",
    "HI-Large_Patterns.txt": "bcf815a1931cfdcefd5d6d9feaa8f95dbc33cfd6ef8cd52d9a41e8d994c22820",
}


class ChecksumError(Exception):
    """Raised when a raw file is not the version that the pipeline was written for."""


def download(name: str, cache_dir: Path = RAW_DATA_DIR / "kagglehub") -> Path:
    """Download a file of the dataset, or find it in the cache, and check its checksum."""
    # kagglehub reads its cache location at import time, so set it first
    os.environ.setdefault("KAGGLEHUB_CACHE", str(cache_dir))
    import kagglehub

    path = Path(kagglehub.dataset_download(DATASET, path=name))
    with open(path, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()

    if digest != CHECKSUMS[name]:
        raise ChecksumError(f"{name} is not the version that the pipeline was written for")

    logger.info(f"{name}: {path.stat().st_size / 1e6:,.1f} MB, checksum verified")
    return path


@app.command()
def main(variant: str = "HI-Small") -> None:
    """Download the transactions and the patterns of a variant into data/raw."""
    for kind in ["Trans.csv", "Patterns.txt"]:
        download(f"{variant}_{kind}")

    logger.success(f"The raw files of {variant} are in place")


if __name__ == "__main__":
    app()
