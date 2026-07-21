from __future__ import annotations

import inspect
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_phase4b4_cloud_growth_backfill, download_official_text_documents
from src.datasets.official_text_signals import (
    OFFICIAL_SIGNAL_COLUMNS,
    build_official_text_signal_tables,
)
from src.datasets.phase4b1_extension import assess_extension_readiness, build_cloud_growth_features
from src.extraction.official_text_signal_extractor import extract_cloud_growth_signals


ROOT = Path(__file__).resolve().parents[1]
TARGETS = [
    (2022, "Q4"),
    (2023, "Q1"),
    (2023, "Q2"),
    (2023, "Q3"),
    (2023, "Q4"),
    (2024, "Q1"),
]


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _diagnostics() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/review/phase4b4_cloud_growth_gap_diagnostics.csv")


def _phase4b1_dataset() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase4b1.csv")


def _coverage() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_phase4b1_feature_coverage.csv")


def _signals() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/hyperscaler_official_signals.csv")


def _text_lineage() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_official_text_feature_lineage.csv")


def _signals_df(signals) -> pd.DataFrame:
    rows = []
    for signal in signals:
        row = asdict(signal)
        row["published_at"] = signal.published_at.isoformat()
        for key, value in list(row.items()):
            if isinstance(value, Decimal):
                row[key] = str(value)
            elif value is None:
                row[key] = ""
        rows.append({column: row.get(column, "") for column in OFFICIAL_SIGNAL_COLUMNS})
    return pd.DataFrame(rows, columns=OFFICIAL_SIGNAL_COLUMNS)


def _isolated_missing_snapshot_diagnostics() -> pd.DataFrame:
    guidance = pd.read_csv(ROOT / "data/processed/nvda_guidance_actuals.csv")
    guidance = guidance[
        guidance[["target_fiscal_year", "target_fiscal_quarter"]]
        .apply(lambda row: (int(row["target_fiscal_year"]), row["target_fiscal_quarter"]), axis=1)
        .isin(TARGETS)
    ].copy()
    isolated_dataset = guidance[
        ["target_fiscal_year", "target_fiscal_quarter"]
    ].copy()
    isolated_dataset["msft_azure_growth_reported"] = pd.NA
    isolated_dataset["amzn_aws_growth"] = pd.NA
    return build_phase4b4_cloud_growth_backfill.build_gap_diagnostics(
        guidance_actuals=guidance,
        manifest=pd.DataFrame(),
        signals=pd.DataFrame(columns=OFFICIAL_SIGNAL_COLUMNS),
        phase4b1_dataset=isolated_dataset,
        phase4b1_lineage=pd.DataFrame(),
    )


def test_phase4b4_diagnostics_has_two_feature_rows_for_each_target():
    diagnostics = _diagnostics()

    assert len(diagnostics) == 12
    assert {
        (int(row["target_fiscal_year"]), row["target_fiscal_quarter"])
        for _, row in diagnostics.iterrows()
    } == set(TARGETS)
    assert set(diagnostics["feature_name"]) == {
        "msft_azure_growth_reported",
        "amzn_aws_growth",
    }


def test_phase4b4_fy2024_q1_azure_is_included_from_official_sec_10q():
    diagnostics = _diagnostics()
    row = diagnostics[
        (diagnostics["target_fiscal_year"] == 2024)
        & (diagnostics["target_fiscal_quarter"] == "Q1")
        & (diagnostics["feature_name"] == "msft_azure_growth_reported")
    ].iloc[0]

    assert row["parse_status"] == "included"
    assert row["selected_metric_value"] == pytest.approx(0.31)
    assert row["selected_accession_number"] == "0001564590-23-000733"
    assert row["selected_source_document"] == "msft-10q_20221231.htm"


def test_phase4b4_fy2024_q1_aws_is_included_from_official_sec_10k():
    diagnostics = _diagnostics()
    row = diagnostics[
        (diagnostics["target_fiscal_year"] == 2024)
        & (diagnostics["target_fiscal_quarter"] == "Q1")
        & (diagnostics["feature_name"] == "amzn_aws_growth")
    ].iloc[0]

    assert row["parse_status"] == "included"
    assert row["selected_metric_value"] == pytest.approx(0.29)
    assert row["selected_accession_number"] == "0001018724-23-000004"


def test_phase4b4_isolated_missing_snapshots_remain_unavailable():
    diagnostics = _isolated_missing_snapshot_diagnostics()
    early = diagnostics[
        diagnostics[["target_fiscal_year", "target_fiscal_quarter"]]
        .apply(lambda row: (int(row["target_fiscal_year"]), row["target_fiscal_quarter"]), axis=1)
        .isin(TARGETS[:5])
    ]

    assert len(early) == 10
    assert set(early["parse_status"]) == {"missing_document_snapshot"}
    assert set(early["missing_reason"]) == {
        "official_document_snapshot_missing_before_forecast_as_of"
    }


def test_phase4b4_production_coverage_counts_after_full_backfill():
    dataset = _phase4b1_dataset()
    readiness = assess_extension_readiness(dataset)

    assert readiness.row_count == 18
    assert readiness.azure_coverage == 18
    assert readiness.aws_coverage == 18
    assert readiness.joint_feature_coverage == 18
    assert readiness.eligible_oos_quarters == 10
    assert readiness.meets_data_threshold
    assert readiness.blocking_reasons == []


def test_phase4b4_coverage_table_marks_all_eighteen_joint_quarters():
    coverage = _coverage()

    assert len(coverage) == 18
    assert int(coverage["joint_feature_available"].sum()) == 18
    assert coverage["joint_feature_available"].astype(bool).all()
    assert coverage[
        (coverage["target_fiscal_year"] == 2022)
        & (coverage["target_fiscal_quarter"] == "Q4")
    ].iloc[0]["joint_feature_available"]


def test_phase4b4_non_null_values_have_official_included_lineage_not_imputation():
    dataset = _phase4b1_dataset()
    lineage = pd.read_csv(ROOT / "data/processed/nvda_phase4b1_lineage.csv")
    early = dataset[
        dataset[["target_fiscal_year", "target_fiscal_quarter"]]
        .apply(lambda row: (int(row["target_fiscal_year"]), row["target_fiscal_quarter"]), axis=1)
        .isin(TARGETS[:5])
    ]

    assert early["msft_azure_growth_reported"].notna().all()
    assert early["amzn_aws_growth"].notna().all()
    for _, row in early.iterrows():
        for feature_name in ["msft_azure_growth_reported", "amzn_aws_growth"]:
            included = lineage[
                (lineage["target_fiscal_year"].astype(int) == int(row["target_fiscal_year"]))
                & (lineage["target_fiscal_quarter"].astype(str) == row["target_fiscal_quarter"])
                & (lineage["feature_name"].astype(str) == feature_name)
                & (lineage["included"].astype(str).str.lower() == "true")
            ]
            assert len(included) == 1
            source = included.iloc[0]
            assert str(source["source_snapshot"]).strip()
            assert str(source["exact_source_text"]).strip()
            assert str(source["published_at"]).strip()
            assert source["extraction_method"] not in {
                "imputed",
                "forward_fill",
                "backfill",
                "zero_fill",
            }


def test_phase4b4_official_signals_include_accession_and_definition_columns():
    signals = _signals()
    subset = signals[
        (signals["ticker"] == "MSFT")
        & (signals["metric_name"] == "azure_and_other_cloud_services_growth")
        & (signals["growth_basis"] == "reported")
    ]

    assert {"accession_number", "metric_definition_version", "comparability_status"}.issubset(
        signals.columns
    )
    assert subset["accession_number"].astype(str).str.len().gt(0).all()
    assert set(subset["comparability_status"]) == {"comparable"}


def test_phase4b4_text_lineage_carries_accession_for_included_cloud_rows():
    lineage = _text_lineage()
    included = lineage[
        lineage["feature_name"].isin(["msft_azure_growth_reported", "amzn_aws_growth"])
        & (lineage["included"].astype(str).str.lower() == "true")
    ]

    assert not included.empty
    assert included["accession_number"].astype(str).str.len().gt(0).all()


def test_microsoft_azure_growth_of_sentence_is_reported_growth():
    signals = extract_cloud_growth_signals(
        company="Microsoft Corporation",
        ticker="MSFT",
        text="Azure and other cloud services growth of 31%.",
        source_period="MSFT FY2023 Q2",
        published_at=_dt("2023-01-24T00:00:00+00:00"),
        source_document="msft-10q_20221231.htm",
        source_url="https://www.sec.gov/example",
        source_snapshot="snapshot.json",
        accession_number="0001564590-23-000733",
    )

    assert len(signals) == 1
    assert signals[0].growth_basis == "reported"
    assert signals[0].metric_value == Decimal("0.31")


def test_microsoft_constant_currency_only_is_not_used_as_reported():
    signals = extract_cloud_growth_signals(
        company="Microsoft Corporation",
        ticker="MSFT",
        text="Azure and other cloud services revenue grew 32% in constant currency.",
        source_period="MSFT FY2023 Q2",
        published_at=_dt("2023-01-24T00:00:00+00:00"),
        source_document="fixture.htm",
        source_url="https://www.sec.gov/example",
        source_snapshot="snapshot.json",
    )

    assert signals == []


def test_aws_yoy_can_be_calculated_from_official_current_and_prior_revenue():
    signals = extract_cloud_growth_signals(
        company="Amazon.com, Inc.",
        ticker="AMZN",
        text="AWS net sales were $22.1 billion compared with $17.8 billion in the prior year period.",
        source_period="AMZN 2023 Q1",
        published_at=_dt("2023-04-28T00:00:00+00:00"),
        source_document="amzn-20230331.htm",
        source_url="https://www.sec.gov/example",
        source_snapshot="snapshot.json",
        accession_number="0001018724-23-000008",
    )

    assert len(signals) == 1
    assert signals[0].extraction_method == "calculated_from_official_revenue"
    assert signals[0].metric_value == Decimal("0.2416")
    assert signals[0].calculation_formula


def test_aws_direct_yoy_remains_preferred_over_calculated_path():
    signals = extract_cloud_growth_signals(
        company="Amazon.com, Inc.",
        ticker="AMZN",
        text=(
            "AWS sales increased 20% year-over-year to $20.0 billion compared with "
            "$16.0 billion in the prior year period."
        ),
        source_period="AMZN 2023 Q1",
        published_at=_dt("2023-04-28T00:00:00+00:00"),
        source_document="amzn-20230331.htm",
        source_url="https://www.sec.gov/example",
        source_snapshot="snapshot.json",
    )

    assert len(signals) == 1
    assert signals[0].extraction_method == "regex_official_text"
    assert signals[0].metric_value == Decimal("0.20")


def test_same_cloud_sentence_from_different_quarters_is_not_deduped(tmp_path):
    # The production bug fixed in 4B.4 was cross-document de-duping of identical
    # Azure sentences. This fixture keeps both official periods.
    from src.data_models import SourceSnapshotRecord
    from src.snapshot_store import SnapshotStore

    store = SnapshotStore(tmp_path)
    for accession, published in [
        ("0001564590-23-000733", "2023-01-24T00:00:00+00:00"),
        ("0000950170-24-048288", "2024-04-25T00:00:00+00:00"),
    ]:
        record = SourceSnapshotRecord(
            source_url=f"https://www.sec.gov/{accession}.htm",
            source_name="MSFT official SEC 10-Q filing document",
            source_type="sec_edgar",
            status="fetched",
            retrieved_at=_dt("2026-07-21T00:00:00+00:00"),
            as_of_date=_dt("2026-07-21T00:00:00+00:00").date(),
            ticker="MSFT",
            metric_name="official_text_document",
            document_type="sec_filing_document",
            source_document=f"{accession}.htm",
            published_at=_dt(published),
            extra={"sec_form": "10-Q", "accession_number": accession},
        )
        store.save(
            record,
            payload={
                "text": "Azure and other cloud services revenue grew 31% driven by growth in our consumption-based services."
            },
        )

    _manifest, signals, _review = build_official_text_signal_tables(
        snapshot_dir=tmp_path,
        tickers=("MSFT",),
    )

    assert len(signals[signals["metric_name"] == "azure_and_other_cloud_services_growth"]) == 2


def test_duplicate_signal_in_same_document_is_still_deduped(tmp_path):
    from src.data_models import SourceSnapshotRecord
    from src.snapshot_store import SnapshotStore

    store = SnapshotStore(tmp_path)
    record = SourceSnapshotRecord(
        source_url="https://www.sec.gov/example.htm",
        source_name="MSFT official SEC 10-Q filing document",
        source_type="sec_edgar",
        status="fetched",
        retrieved_at=_dt("2026-07-21T00:00:00+00:00"),
        as_of_date=_dt("2026-07-21T00:00:00+00:00").date(),
        ticker="MSFT",
        metric_name="official_text_document",
        document_type="sec_filing_document",
        source_document="example.htm",
        published_at=_dt("2023-01-24T00:00:00+00:00"),
        extra={"sec_form": "10-Q", "accession_number": "0001564590-23-000733"},
    )
    text = (
        "Azure and other cloud services revenue grew 31% driven by growth in our consumption-based services. "
        "Azure and other cloud services revenue grew 31% driven by growth in our consumption-based services."
    )
    store.save(record, payload={"text": text})

    _manifest, signals, _review = build_official_text_signal_tables(
        snapshot_dir=tmp_path,
        tickers=("MSFT",),
    )

    assert len(signals[signals["metric_name"] == "azure_and_other_cloud_services_growth"]) == 1


def test_published_after_forecast_is_excluded_for_phase4b4_cloud_features():
    forecast = pd.DataFrame(
        [
            {
                "target_fiscal_year": 2023,
                "target_fiscal_quarter": "Q4",
                "target_period_end": "2022-10-30",
                "forecast_as_of_date": "2022-11-16T00:00:00+00:00",
            }
        ]
    )
    signal = extract_cloud_growth_signals(
        company="Microsoft Corporation",
        ticker="MSFT",
        text="Azure and other cloud services revenue grew 31%.",
        source_period="MSFT FY2023 Q2",
        published_at=_dt("2023-01-24T00:00:00+00:00"),
        source_document="msft-10q_20221231.htm",
        source_url="https://www.sec.gov/example",
        source_snapshot="snapshot.json",
    )[0]
    lineage = pd.DataFrame(
        [
            {
                "feature_name": "msft_azure_growth_reported",
                "source_company": "MSFT",
                "metric_name": signal.metric_name,
                "metric_value": signal.metric_value,
                "metric_unit": signal.metric_unit,
                "growth_basis": signal.growth_basis,
                "comparison_basis": signal.comparison_basis,
                "source_period": signal.source_period,
                "published_at": signal.published_at.isoformat(),
                "data_status": signal.data_status,
                "comparability_status": signal.comparability_status,
                "source_document": signal.source_document,
                "source_url": signal.source_url,
                "source_snapshot": signal.source_snapshot,
                "exact_source_text": signal.exact_source_text,
            }
        ]
    )

    features, lineage = build_cloud_growth_features(
        forecast_df=forecast,
        text_lineage_df=lineage,
    )

    assert pd.isna(features.loc[0, "msft_azure_growth_reported"])
    assert "published_after_forecast_as_of" in set(lineage["exclusion_reason"])


def test_download_script_supports_targeted_accession_and_archive_args():
    source = inspect.getsource(download_official_text_documents)

    assert "--accessions" in source
    assert "--candidate-limit" in source
    assert "--from-existing-archive-indexes" in source
    assert "ticker+accession+document_filename" in source


def test_phase4b4_script_does_not_run_ridge_or_extended_experiment():
    source = inspect.getsource(build_phase4b4_cloud_growth_backfill)

    assert "run_extended_experiment_if_ready" not in source
    assert "run_phase4a_experiment" not in source
    assert "Ridge(" not in source


def test_phase4b4_default_pytest_does_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("default pytest must not use network")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    assert len(_diagnostics()) == 12


def test_phase4b4_does_not_create_production_model_files():
    assert not list((ROOT / "data/processed").glob("*phase4b4*.joblib"))
    assert not list((ROOT / "data/processed").glob("*phase4b4*.pkl"))


def test_phase4b4_report_has_no_trading_advice():
    text = (ROOT / "docs/phase4b4_cloud_growth_backfill_report.md").read_text(encoding="utf-8")

    assert "买入" not in text
    assert "卖出" not in text
    assert "call option" not in text.lower()
    assert "put option" not in text.lower()


def test_phase4a_reproduction_file_is_still_frozen_after_phase4b4():
    reproduction = pd.read_csv(ROOT / "data/processed/phase4a_reproduction_check.csv")

    assert len(reproduction) == 66
    assert set(reproduction["reproduction_status"]) == {"matched"}


def test_phase3c_and_phase4b1_rows_remain_synchronized_after_phase4b4():
    phase3c = pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase3c.csv")
    phase4b1 = _phase4b1_dataset()

    assert len(phase3c) == len(phase4b1) == 18
