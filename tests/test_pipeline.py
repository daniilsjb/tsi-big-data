from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import pytest

from aml import features, pipeline
from aml.modeling.train import alert_threshold

HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)

# A laundering payment, which the patterns file names as an attempt
LAUNDERING = "2022/09/02 10:00,001,800AA,002,800BB,5000.00,US Dollar,5000.00,US Dollar,ACH,1"

# An exchange from euros into US dollars, which sets the euro's rate
EXCHANGE = "2022/09/01 09:00,001,800CC,003,800DD,110.00,US Dollar,100.00,Euro,Wire,0"


def payment(day: int, number: int, currency: str = "US Dollar") -> str:
    """A legitimate payment on a day of September 2022, to the same receiver as the day's other payments."""
    time = f"2022/09/{day:02d} {number // 60:02d}:{number % 60:02d}"
    return f"{time},001,8{day:02d}{number:03d},002,8{day:02d}000,50.00,{currency},50.00,{currency},Cheque,0"


def write_raw(folder: Path, extra: list[str] = ()) -> None:
    """Write a small raw dataset: ten full days, and one more day with a single payment."""
    rows = [EXCHANGE, LAUNDERING, *extra]
    rows += [payment(day, number) for day in range(1, 11) for number in range(1, 101)]
    rows += [payment(9, 101, "Euro"), payment(11, 1)]

    folder.mkdir(exist_ok=True)
    (folder / "Test_Trans.csv").write_text("\n".join([HEADER, *rows]) + "\n")
    attempt = [
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out",
        LAUNDERING,
        "END LAUNDERING ATTEMPT - FAN-OUT",
    ]
    (folder / "Test_Patterns.txt").write_text("\n".join(attempt) + "\n\n")


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A data folder whose raw files the pipeline reads instead of downloading them."""
    raw = tmp_path / "raw"
    monkeypatch.setattr(pipeline, "download", raw.joinpath)
    write_raw(raw)
    return tmp_path


def published(data_dir: Path, table: str) -> pd.DataFrame:
    folder = data_dir / "processed" / "test" / table
    return duckdb.sql(f"FROM read_parquet('{folder}/day=*/*.parquet', hive_partitioning = true)").df()


def test_a_run_publishes_every_row_with_its_attempt_and_usd_amount(data_dir):
    pipeline.main("Test", data_dir)

    transactions = published(data_dir, "transactions")
    assert len(transactions) == 1 + 1 + 10 * 100 + 1
    assert len(published(data_dir, "tail")) == 1  # The last day has too few payments

    laundering = transactions[transactions["is_laundering"]]
    assert laundering["typology"].tolist() == ["FAN-OUT"]

    in_euros = transactions[transactions["payment_currency"] == "Euro"]
    assert in_euros["amount_in_usd"].tolist() == pytest.approx([110.0, 55.0])


def test_rows_that_break_a_rule_go_to_the_quarantine(data_dir, monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_BAD_ROWS", 0.01)
    write_raw(data_dir / "raw", extra=["2022/09/03 12:00,001,800EE,002,800FF,10.00,Zloty,10.00,Zloty,ACH,0"])

    pipeline.main("Test", data_dir)

    bad_rows = pd.read_parquet(data_dir / "interim" / "test" / "bad_rows.parquet")
    assert bad_rows["reason"].tolist() == ["unknown currency"]
    assert "Zloty" not in published(data_dir, "transactions")["payment_currency"].tolist()


def test_too_many_bad_rows_stop_the_run_and_keep_the_published_version(data_dir):
    pipeline.main("Test", data_dir)
    negative = "2022/09/03 12:00,001,800EE,002,800FF,-1.00,Euro,-1.00,Euro,ACH,0"
    write_raw(data_dir / "raw", extra=[negative, negative])  # 2 of 1,006 rows, above 0.1%

    with pytest.raises(pipeline.DataQualityError):
        pipeline.main("Test", data_dir)

    assert (data_dir / "processed" / "test" / "manifest.json").exists()
    assert len(published(data_dir, "transactions")) == 1003


def test_the_feature_table_gives_each_day_its_period(data_dir):
    pipeline.main("Test", data_dir)
    output_dir = data_dir / "features"
    features.main(data_dir / "processed" / "test", output_dir)

    assert (output_dir / "day=2022-09-01").is_dir()  # One folder per date

    table = pd.read_parquet(output_dir)
    periods = table.groupby(table["timestamp"].dt.day)["period"].unique().map(list)
    assert periods[1] == ["warm-up"]
    assert periods[4] == ["train"]
    assert periods[8] == ["validation"]
    assert periods[10] == ["test"]
    assert periods[11] == ["tail"]
    assert set(features.INPUTS) <= set(table.columns)


def test_the_threshold_keeps_the_headroom_free():
    scores = np.random.default_rng(0).random(5000)
    threshold = alert_threshold(scores)

    assert (scores >= threshold).sum() == 900
