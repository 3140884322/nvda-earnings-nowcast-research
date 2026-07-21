"""As-of feature builder for phase 3B official text signals."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import pandas as pd


TEXT_FEATURE_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "forecast_as_of_date",
    "msft_azure_growth_reported",
    "msft_azure_growth_constant_currency",
    "googl_cloud_growth",
    "amzn_aws_growth",
    "meta_infrastructure_demand_proxy",
    "msft_capex_guidance_revision",
    "googl_capex_guidance_revision",
    "amzn_capex_guidance_revision",
    "meta_capex_guidance_revision",
    "capex_guidance_positive_count",
    "capex_guidance_negative_count",
    "capex_guidance_available_count",
    "ai_demand_signal_aggregate",
    "supply_constraint_signal_aggregate",
    "capex_acceleration_signal_aggregate",
    "datacenter_buildout_signal_aggregate",
    "text_signal_available_count",
    "schema_status",
    "coverage_status",
    "validation_notes",
]

TEXT_LINEAGE_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "forecast_as_of_date",
    "feature_name",
    "source_company",
    "source_period",
    "published_at",
    "metric_name",
    "metric_value",
    "metric_unit",
    "growth_basis",
    "comparison_basis",
    "signal_category",
    "signal_name",
    "signal_direction",
    "signal_strength",
    "normalized_signal",
    "guidance_direction",
    "guidance_type",
    "accession_number",
    "metric_definition_version",
    "comparability_status",
    "current_revenue",
    "prior_year_revenue",
    "calculation_formula",
    "exact_source_text",
    "source_document",
    "source_url",
    "source_snapshot",
    "extraction_method",
    "review_status",
    "data_status",
    "included",
    "exclusion_reason",
]


def parse_datetime(value: str | None) -> datetime | None:
    if not value or pd.isna(value):
        return None
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _empty_row(target: pd.Series) -> dict[str, Any]:
    row = {column: math.nan for column in TEXT_FEATURE_COLUMNS}
    row["target_fiscal_year"] = int(target["target_fiscal_year"])
    row["target_fiscal_quarter"] = target["target_fiscal_quarter"]
    row["forecast_as_of_date"] = target["forecast_as_of_date"]
    row["capex_guidance_positive_count"] = 0
    row["capex_guidance_negative_count"] = 0
    row["capex_guidance_available_count"] = 0
    row["text_signal_available_count"] = 0
    row["schema_status"] = "validated"
    row["coverage_status"] = "unavailable"
    row["validation_notes"] = ""
    return row


def _lineage_from_signal(
    *,
    target: pd.Series,
    feature_name: str,
    signal: pd.Series,
    included: bool,
    exclusion_reason: str,
) -> dict[str, Any]:
    return {
        "target_fiscal_year": int(target["target_fiscal_year"]),
        "target_fiscal_quarter": target["target_fiscal_quarter"],
        "forecast_as_of_date": target["forecast_as_of_date"],
        "feature_name": feature_name,
        "source_company": signal.get("ticker", ""),
        "source_period": signal.get("source_period", ""),
        "published_at": signal.get("published_at", ""),
        "metric_name": signal.get("metric_name", ""),
        "metric_value": signal.get("metric_value", ""),
        "metric_unit": signal.get("metric_unit", ""),
        "growth_basis": signal.get("growth_basis", ""),
        "comparison_basis": signal.get("comparison_basis", ""),
        "signal_category": signal.get("signal_category", ""),
        "signal_name": signal.get("signal_name", ""),
        "signal_direction": signal.get("signal_direction", ""),
        "signal_strength": signal.get("signal_strength", ""),
        "normalized_signal": signal.get("normalized_signal", ""),
        "guidance_direction": signal.get("guidance_direction", ""),
        "guidance_type": signal.get("guidance_type", ""),
        "accession_number": signal.get("accession_number", ""),
        "metric_definition_version": signal.get("metric_definition_version", ""),
        "comparability_status": signal.get("comparability_status", ""),
        "current_revenue": signal.get("current_revenue", ""),
        "prior_year_revenue": signal.get("prior_year_revenue", ""),
        "calculation_formula": signal.get("calculation_formula", ""),
        "exact_source_text": signal.get("exact_source_text", ""),
        "source_document": signal.get("source_document", ""),
        "source_url": signal.get("source_url", ""),
        "source_snapshot": signal.get("source_snapshot", ""),
        "extraction_method": signal.get("extraction_method", ""),
        "review_status": signal.get("review_status", ""),
        "data_status": signal.get("data_status", ""),
        "included": included,
        "exclusion_reason": exclusion_reason,
    }


def _select_latest(
    signals_df: pd.DataFrame,
    *,
    forecast_as_of: datetime,
    ticker: str | None = None,
    metric_name: str | None = None,
    growth_basis: str | None = None,
    signal_category: str | None = None,
    signal_name: str | None = None,
) -> tuple[pd.Series | None, pd.DataFrame]:
    candidates = signals_df.copy()
    if ticker:
        candidates = candidates[candidates["ticker"] == ticker]
    if metric_name:
        candidates = candidates[candidates["metric_name"] == metric_name]
    if growth_basis:
        candidates = candidates[candidates["growth_basis"] == growth_basis]
    if signal_category:
        candidates = candidates[candidates["signal_category"] == signal_category]
    if signal_name:
        candidates = candidates[candidates["signal_name"] == signal_name]
    if candidates.empty:
        return None, candidates

    enriched = candidates.copy()
    enriched["_published_dt"] = pd.to_datetime(enriched["published_at"], utc=True, errors="coerce")
    valid = enriched[
        (enriched["data_status"] == "validated")
        & enriched["_published_dt"].notna()
        & (enriched["_published_dt"] <= forecast_as_of)
    ]
    if valid.empty:
        return None, enriched
    selected = valid.sort_values(["_published_dt", "source_snapshot"]).iloc[-1]
    return selected, enriched


def _add_lineage(
    lineage_rows: list[dict[str, Any]],
    *,
    target: pd.Series,
    feature_name: str,
    selected: pd.Series | None,
    candidates: pd.DataFrame,
    forecast_as_of: datetime,
) -> None:
    if candidates.empty:
        lineage_rows.append(
            {
                "target_fiscal_year": int(target["target_fiscal_year"]),
                "target_fiscal_quarter": target["target_fiscal_quarter"],
                "forecast_as_of_date": target["forecast_as_of_date"],
                "feature_name": feature_name,
                "source_company": "",
                "source_period": "none",
                "published_at": "",
                "metric_name": "",
                "metric_value": "",
                "metric_unit": "",
                "growth_basis": "",
                "comparison_basis": "",
                "signal_category": "",
                "signal_name": "",
                "signal_direction": "",
                "signal_strength": "",
                "normalized_signal": "",
                "guidance_direction": "",
                "guidance_type": "",
                "accession_number": "",
                "metric_definition_version": "",
                "comparability_status": "unavailable",
                "current_revenue": "",
                "prior_year_revenue": "",
                "calculation_formula": "",
                "exact_source_text": "",
                "source_document": "",
                "source_url": "",
                "source_snapshot": "",
                "extraction_method": "",
                "review_status": "",
                "data_status": "unavailable",
                "included": False,
                "exclusion_reason": "no_validated_source_available",
            }
        )
        return

    selected_index = None if selected is None else selected.name
    for index, signal in candidates.iterrows():
        published = parse_datetime(signal.get("published_at"))
        if selected_index is not None and index == selected_index:
            included = True
            reason = "included_latest_available"
        elif signal.get("data_status") != "validated":
            included = False
            reason = f"{signal.get('data_status')}_source_excluded"
        elif published and published > forecast_as_of:
            included = False
            reason = "published_after_forecast_as_of"
        else:
            included = False
            reason = "superseded_by_later_available_signal"
        lineage_rows.append(
            _lineage_from_signal(
                target=target,
                feature_name=feature_name,
                signal=signal,
                included=included,
                exclusion_reason=reason,
            )
        )


def _float_value(signal: pd.Series | None, column: str = "metric_value") -> float | None:
    if signal is None:
        return None
    value = signal.get(column)
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    return float(value)


def coverage_status(
    *,
    cloud_available: int,
    capex_guidance_available: int,
    text_signal_available: int,
) -> str:
    available_count = cloud_available + capex_guidance_available + text_signal_available
    if available_count == 0:
        return "unavailable"
    if cloud_available > 0 and capex_guidance_available > 0 and text_signal_available > 0:
        return "complete"
    return "partial"


def build_official_text_features(
    *,
    forecast_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    min_signal_companies_for_aggregate: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    lineage_rows: list[dict[str, Any]] = []
    if signals_df.empty:
        signals_df = pd.DataFrame(columns=[
            "ticker",
            "metric_name",
            "growth_basis",
            "signal_category",
            "signal_name",
            "published_at",
            "data_status",
            "source_snapshot",
        ])
    forecast_rows = forecast_df.sort_values(["target_period_end"]).reset_index(drop=True)

    cloud_specs = [
        ("msft_azure_growth_reported", "MSFT", "azure_and_other_cloud_services_growth", "reported"),
        (
            "msft_azure_growth_constant_currency",
            "MSFT",
            "azure_and_other_cloud_services_growth",
            "constant_currency",
        ),
        ("googl_cloud_growth", "GOOGL", "google_cloud_growth", "reported"),
        ("amzn_aws_growth", "AMZN", "aws_growth", "reported"),
        ("meta_infrastructure_demand_proxy", "META", "meta_infrastructure_demand_proxy", None),
    ]
    capex_specs = [
        ("msft_capex_guidance_revision", "MSFT"),
        ("googl_capex_guidance_revision", "GOOGL"),
        ("amzn_capex_guidance_revision", "AMZN"),
        ("meta_capex_guidance_revision", "META"),
    ]
    aggregate_signal_names = [
        "ai_demand_signal",
        "supply_constraint_signal",
        "capex_acceleration_signal",
        "datacenter_buildout_signal",
    ]

    for _, target in forecast_rows.iterrows():
        forecast_as_of = parse_datetime(target["forecast_as_of_date"])
        if forecast_as_of is None:
            raise ValueError("forecast_as_of_date is required")
        row = _empty_row(target)
        notes: list[str] = []
        cloud_available = 0

        for feature_name, ticker, metric_name, basis in cloud_specs:
            selected, candidates = _select_latest(
                signals_df,
                forecast_as_of=forecast_as_of,
                ticker=ticker,
                metric_name=metric_name,
                growth_basis=basis,
            )
            _add_lineage(
                lineage_rows,
                target=target,
                feature_name=feature_name,
                selected=selected,
                candidates=candidates,
                forecast_as_of=forecast_as_of,
            )
            value = _float_value(selected)
            if value is not None:
                row[feature_name] = value
                cloud_available += 1

        capex_positive = 0
        capex_negative = 0
        capex_available = 0
        for feature_name, ticker in capex_specs:
            selected, candidates = _select_latest(
                signals_df,
                forecast_as_of=forecast_as_of,
                ticker=ticker,
                signal_category="capex_guidance_revision",
                metric_name="capex_guidance_revision",
            )
            _add_lineage(
                lineage_rows,
                target=target,
                feature_name=feature_name,
                selected=selected,
                candidates=candidates,
                forecast_as_of=forecast_as_of,
            )
            if selected is None:
                continue
            capex_available += 1
            direction = str(selected.get("guidance_direction", ""))
            if direction == "raised":
                capex_positive += 1
                row[feature_name] = _float_value(selected) if _float_value(selected) is not None else 1.0
            elif direction == "lowered":
                capex_negative += 1
                row[feature_name] = _float_value(selected) if _float_value(selected) is not None else -1.0
            elif direction == "unchanged":
                row[feature_name] = 0.0

        row["capex_guidance_positive_count"] = capex_positive
        row["capex_guidance_negative_count"] = capex_negative
        row["capex_guidance_available_count"] = capex_available

        text_signal_available = 0
        for signal_name in aggregate_signal_names:
            selected_by_company: list[float] = []
            feature_name = f"{signal_name}_aggregate"
            for ticker in ["MSFT", "GOOGL", "AMZN", "META", "NVDA"]:
                selected, candidates = _select_latest(
                    signals_df,
                    forecast_as_of=forecast_as_of,
                    ticker=ticker,
                    signal_category="transparent_text_signal",
                    signal_name=signal_name,
                )
                _add_lineage(
                    lineage_rows,
                    target=target,
                    feature_name=feature_name,
                    selected=selected,
                    candidates=candidates,
                    forecast_as_of=forecast_as_of,
                )
                value = _float_value(selected, column="normalized_signal")
                if value is not None:
                    selected_by_company.append(value)
            text_signal_available += len(selected_by_company)
            if len(selected_by_company) >= min_signal_companies_for_aggregate:
                row[feature_name] = sum(selected_by_company) / len(selected_by_company)

        row["text_signal_available_count"] = text_signal_available
        total_available = cloud_available + capex_available + text_signal_available
        row["coverage_status"] = coverage_status(
            cloud_available=cloud_available,
            capex_guidance_available=capex_available,
            text_signal_available=text_signal_available,
        )
        if total_available == 0:
            notes.append("No validated official text signals available as of forecast date")
        if capex_available == 0:
            notes.append("CapEx guidance revision unavailable from validated official text")
        row["validation_notes"] = "; ".join(notes)
        rows.append(row)

    return (
        pd.DataFrame(rows, columns=TEXT_FEATURE_COLUMNS),
        pd.DataFrame(lineage_rows, columns=TEXT_LINEAGE_COLUMNS),
    )
