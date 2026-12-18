"""Save the account state that the scoring service starts from.

The classes of the state are in `aml.features`, so any process that can import the package can
unpickle the state. A class in a script that runs as `__main__` cannot do this. This module saves
the state with plain pickle, because pickle loads it much faster than joblib. The unpickler of
joblib is written in Python.
"""

from pathlib import Path
import pickle

import duckdb

import typer

from loguru import logger

from aml.config import MODELS_DIR, PROCESSED_DATA_DIR
from aml.features import build_state

app = typer.Typer()


@app.command()
def main(
    input_dir: Path = PROCESSED_DATA_DIR / "hi-small",
    state_path: Path = MODELS_DIR / "account_state.pkl",
    until: str = "2022-09-08",
) -> None:
    """Record the transactions up to the end of a day, and save the account state."""
    query = f"""
        FROM read_parquet('{input_dir}/*/day=*/*.parquet', hive_partitioning = true)
        WHERE day <= DATE '{until}'
        ORDER BY timestamp, transaction_id
    """
    rows = duckdb.connect().execute(query).df()

    state = build_state(rows)
    state_path.write_bytes(pickle.dumps(state))
    logger.success(f"State of {len(state.accounts):,} accounts after {until} saved to {state_path}")


if __name__ == "__main__":
    app()
