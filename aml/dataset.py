import hashlib
import os
from pathlib import Path

import typer

from loguru import logger

from aml.config import RAW_DATA_DIR

app = typer.Typer()

DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/versions/8"
FILES = ["HI-Small_Trans.csv", "HI-Small_Patterns.txt"]


@app.command()
def main(cache_dir: Path = RAW_DATA_DIR / "kagglehub") -> None:
    """Download the HI-Small files into data/raw and log their sizes and checksums."""
    # kagglehub reads its cache location at import time, so set it first
    os.environ.setdefault("KAGGLEHUB_CACHE", str(cache_dir))
    import kagglehub

    for name in FILES:
        path = Path(kagglehub.dataset_download(DATASET, path=name))
        with open(path, "rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        logger.info(f"{name}: {path.stat().st_size / 1e6:.1f} MB, sha256={digest}")
    logger.success("Raw data is in place.")


if __name__ == "__main__":
    app()
