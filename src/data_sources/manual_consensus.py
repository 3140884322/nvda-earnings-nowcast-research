"""Manual consensus CSV template loading and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_models import ManualConsensusRecord


REQUIRED_COLUMNS = [
    "ticker",
    "fiscal_quarter",
    "estimate_date",
    "revenue_consensus",
    "eps_consensus",
    "source_name",
]


def load_manual_consensus(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"manual consensus file missing columns: {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    if df.empty:
        return df

    for column in REQUIRED_COLUMNS:
        if df[column].isna().any():
            raise ValueError(f"manual consensus column has missing values: {column}")

    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df["fiscal_quarter"] = df["fiscal_quarter"].astype(str).str.upper().str.strip()
    df["source_name"] = df["source_name"].astype(str).str.strip()
    df["estimate_date"] = pd.to_datetime(df["estimate_date"], errors="raise").dt.date
    df["revenue_consensus"] = pd.to_numeric(df["revenue_consensus"], errors="raise")
    df["eps_consensus"] = pd.to_numeric(df["eps_consensus"], errors="raise")

    for row in df.to_dict(orient="records"):
        ManualConsensusRecord.model_validate(row)

    return df

