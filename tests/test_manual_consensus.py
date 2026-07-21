from pathlib import Path

import pytest

from src.data_sources.manual_consensus import REQUIRED_COLUMNS, load_manual_consensus


def test_header_only_manual_consensus_template_loads(tmp_path: Path):
    path = tmp_path / "manual_consensus.csv"
    path.write_text(",".join(REQUIRED_COLUMNS) + "\n", encoding="utf-8")

    df = load_manual_consensus(path)

    assert df.empty
    assert list(df.columns) == REQUIRED_COLUMNS


def test_manual_consensus_missing_column_raises(tmp_path: Path):
    path = tmp_path / "manual_consensus.csv"
    path.write_text("ticker,fiscal_quarter\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_manual_consensus(path)


def test_manual_consensus_invalid_fiscal_quarter_raises(tmp_path: Path):
    path = tmp_path / "manual_consensus.csv"
    path.write_text(
        ",".join(REQUIRED_COLUMNS)
        + "\nNVDA,2027Q2,2026-07-01,1,1,manual\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_manual_consensus(path)

