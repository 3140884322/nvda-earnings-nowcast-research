"""Build production hyperscaler quarterly CapEx data from SEC snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.extraction.hyperscaler_capex_extractor import ExternalMetricRecord
from src.features.structured_external_feature_builder import (
    HYPERSCALERS,
    load_capex_records_from_snapshots,
)


CAPEX_DATASET_COLUMNS = [
    "company",
    "ticker",
    "fiscal_year",
    "fiscal_quarter",
    "period_start",
    "period_end",
    "published_at",
    "sec_filed_at",
    "available_at",
    "retrieved_at",
    "as_of_date",
    "raw_value",
    "normalized_value",
    "currency",
    "unit",
    "sec_concept",
    "sec_form",
    "accession_number",
    "calculation_method",
    "calculation_basis",
    "source_url",
    "source_document",
    "source_snapshot",
    "data_status",
    "validation_notes",
]


def _record_to_row(record: ExternalMetricRecord) -> dict[str, Any]:
    ticker = record.company.upper()
    company_name = HYPERSCALERS.get(ticker, {}).get("company", ticker)
    published_at = record.published_at.isoformat()
    return {
        "company": company_name,
        "ticker": ticker,
        "fiscal_year": record.fiscal_year,
        "fiscal_quarter": record.fiscal_quarter,
        "period_start": record.period_start.isoformat(),
        "period_end": record.period_end.isoformat(),
        "published_at": published_at,
        "sec_filed_at": published_at,
        "available_at": published_at,
        "retrieved_at": record.retrieved_at.isoformat() if record.retrieved_at else "",
        "as_of_date": record.as_of_date.isoformat() if record.as_of_date else "",
        "raw_value": str(record.raw_value),
        "normalized_value": str(record.normalized_value),
        "currency": record.currency,
        "unit": record.unit,
        "sec_concept": record.sec_concept,
        "sec_form": record.source_form,
        "accession_number": record.accession_number,
        "calculation_method": record.calculation_method,
        "calculation_basis": record.calculation_basis,
        "source_url": record.source_url,
        "source_document": record.source_document,
        "source_snapshot": record.source_snapshot,
        "data_status": record.data_status,
        "validation_notes": record.validation_notes,
    }


def build_hyperscaler_capex_dataframe(
    capex_records_by_company: dict[str, list[ExternalMetricRecord]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for ticker in HYPERSCALERS:
        for record in capex_records_by_company.get(ticker, []):
            rows.append(_record_to_row(record))
    if not rows:
        return pd.DataFrame(columns=CAPEX_DATASET_COLUMNS)
    return (
        pd.DataFrame(rows, columns=CAPEX_DATASET_COLUMNS)
        .sort_values(["ticker", "period_end", "published_at", "accession_number"])
        .reset_index(drop=True)
    )


def build_hyperscaler_capex_from_snapshots(snapshot_dir: str | Path) -> pd.DataFrame:
    records_by_company = load_capex_records_from_snapshots(Path(snapshot_dir))
    return build_hyperscaler_capex_dataframe(records_by_company)

