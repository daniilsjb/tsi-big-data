import hashlib
import os
from pathlib import Path

from loguru import logger
import typer

from aml.config import RAW_DATA_DIR

app = typer.Typer()

DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/versions/8"
FILES = ["HI-Small_Trans.csv", "HI-Small_Patterns.txt"]


def download(name: str, cache_dir: Path = RAW_DATA_DIR / "kagglehub") -> Path:
    """Download one file of the public Kaggle dataset (cached) and return its local path."""
    # kagglehub reads its cache location at import time, so set it first
    os.environ.setdefault("KAGGLEHUB_CACHE", str(cache_dir))
    import kagglehub

    return Path(kagglehub.dataset_download(DATASET, path=name))


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@app.command()
def main(cache_dir: Path = RAW_DATA_DIR / "kagglehub") -> None:
    """Download the HI-Small files into data/raw and log their checksums."""
    for name in FILES:
        path = download(name, cache_dir)
        logger.info(f"{name}: {path.stat().st_size / 1e6:.1f} MB, sha256={sha256(path)}")
    logger.success("Raw data is in place.")


if __name__ == "__main__":
    app()
