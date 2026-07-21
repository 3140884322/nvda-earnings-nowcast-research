from __future__ import annotations

import inspect
from dataclasses import asdict, replace
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_phase3b_official_text_signals
from src.data_models import SourceSnapshotRecord
from src.datasets import official_text_signals
from src.datasets.official_text_signals import (
    OFFICIAL_SIGNAL_COLUMNS,
    build_official_text_signal_tables,
)
from src.extraction.official_text_signal_extractor import (
    extract_capex_guidance_revision_signal,
    extract_cloud_growth_signals,
    extract_official_text_signals,
    extract_transparent_text_signals,
    normalized_signal_value,
)
from src.features import official_text_feature_builder
from src.features.official_text_feature_builder import build_official_text_features
from src.snapshot_store import SnapshotStore
from src.validation.official_text_signal_validation import (
    validate_official_signals,
    validate_official_text_features,
)


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _forecast_df(*dates: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "target_fiscal_year": 2027,
                "target_fiscal_quarter": f"Q{index + 1}",
                "target_period_end": f"2026-0{index + 1}-25",
                "forecast_as_of_date": f"{date_text}T00:00:00+00:00",
            }
            for index, date_text in enumerate(dates)
        ]
    )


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


def _official_snapshot(tmp_path: Path, *, ticker: str, text: str, published_at: str) -> Path:
    store = SnapshotStore(tmp_path)
    record = SourceSnapshotRecord(
        source_url=f"https://official.example/{ticker.lower()}/earnings",
        source_name=f"{ticker} official earnings release fixture",
        source_type="company_ir",
        status="fetched",
        retrieved_at=_dt("2026-07-20T00:00:00+00:00"),
        as_of_date=date(2026, 7, 20),
        ticker=ticker,
        metric_name="official_text_document",
        document_type="earnings_release",
        source_document=f"{ticker} official earnings release",
        fiscal_year=2026,
        fiscal_quarter="Q1",
        published_at=_dt(published_at),
    )
    return store.save(record, payload={"text": text, "content_type": "text/html"})


def test_microsoft_reported_and_constant_currency_growth_are_separate():
    signals = extract_cloud_growth_signals(
        company="Microsoft Corporation",
        ticker="MSFT",
        text="Azure and other cloud services revenue grew 31% and 32% in constant currency.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://www.microsoft.com/en-us/investor/earnings",
        source_snapshot="snapshot.json",
    )

    assert {(s.growth_basis, s.metric_value) for s in signals} == {
        ("reported", Decimal("0.31")),
        ("constant_currency", Decimal("0.32")),
    }


def test_google_cloud_yoy_growth_extracts_reported_rate():
    signals = extract_cloud_growth_signals(
        company="Alphabet Inc.",
        ticker="GOOGL",
        text="Google Cloud revenues were $13.6 billion, up 32% year over year.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://abc.xyz/investor/earnings/",
        source_snapshot="snapshot.json",
    )

    assert len(signals) == 1
    assert signals[0].metric_name == "google_cloud_growth"
    assert signals[0].metric_value == Decimal("0.32")


def test_aws_yoy_growth_extracts_reported_rate():
    signals = extract_cloud_growth_signals(
        company="Amazon.com, Inc.",
        ticker="AMZN",
        text="AWS sales increased 19% year-over-year to $33.0 billion.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://ir.aboutamazon.com/",
        source_snapshot="snapshot.json",
    )

    assert len(signals) == 1
    assert signals[0].metric_name == "aws_growth"
    assert signals[0].metric_value == Decimal("0.19")


def test_meta_proxy_is_not_labeled_cloud_growth():
    signals = extract_cloud_growth_signals(
        company="Meta Platforms, Inc.",
        ticker="META",
        text="We continue to invest in AI infrastructure as compute demand increases.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://investor.atmeta.com/",
        source_snapshot="snapshot.json",
    )

    assert len(signals) == 1
    assert signals[0].signal_category == "meta_proxy"
    assert signals[0].metric_name == "meta_infrastructure_demand_proxy"


def test_quantitative_capex_range_revision_uses_midpoint_change():
    signal = extract_capex_guidance_revision_signal(
        company="Meta Platforms, Inc.",
        ticker="META",
        guidance_period="FY2026",
        previous_text="Capital expenditures are expected to be between $30 billion and $32 billion.",
        new_text="Capital expenditures are expected to be between $38 billion and $40 billion.",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_period="FY2026 Q1",
        source_document="official earnings release",
        source_url="https://investor.atmeta.com/",
        source_snapshot="snapshot.json",
    )

    assert signal.previous_guidance_midpoint == Decimal("31")
    assert signal.new_guidance_midpoint == Decimal("39")
    assert signal.guidance_revision_pct == Decimal("8") / Decimal("31")
    assert signal.guidance_direction == "raised"


def test_qualitative_capex_revision_does_not_create_fake_percentage():
    signal = extract_capex_guidance_revision_signal(
        company="Meta Platforms, Inc.",
        ticker="META",
        guidance_period="FY2026",
        new_text="We expect capital expenditures will be significantly higher as infrastructure investment accelerates.",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_period="FY2026 Q1",
        source_document="official earnings release",
        source_url="https://investor.atmeta.com/",
        source_snapshot="snapshot.json",
    )

    assert signal.guidance_type == "qualitative_revision"
    assert signal.guidance_direction == "raised"
    assert signal.guidance_revision_pct is None
    assert signal.metric_value is None


def test_exact_source_text_missing_fails_validation():
    signals = extract_cloud_growth_signals(
        company="Alphabet Inc.",
        ticker="GOOGL",
        text="Google Cloud revenue was up 30% year over year.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://abc.xyz/investor/earnings/",
        source_snapshot="snapshot.json",
    )
    df = _signals_df([replace(signals[0], exact_source_text="")])

    result = validate_official_signals(df)

    assert not result.is_valid
    assert any("exact_source_text" in error for error in result.errors)


def test_published_after_forecast_as_of_is_excluded():
    signals = extract_cloud_growth_signals(
        company="Alphabet Inc.",
        ticker="GOOGL",
        text="Google Cloud revenue was up 30% year over year.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-02T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://abc.xyz/investor/earnings/",
        source_snapshot="snapshot.json",
    )

    features, lineage = build_official_text_features(
        forecast_df=_forecast_df("2026-01-01"),
        signals_df=_signals_df(signals),
    )

    assert pd.isna(features.loc[0, "googl_cloud_growth"])
    assert "published_after_forecast_as_of" in set(lineage["exclusion_reason"])


def test_same_day_official_signal_is_available():
    signals = extract_cloud_growth_signals(
        company="Alphabet Inc.",
        ticker="GOOGL",
        text="Google Cloud revenue was up 30% year over year.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://abc.xyz/investor/earnings/",
        source_snapshot="snapshot.json",
    )

    features, _ = build_official_text_features(
        forecast_df=_forecast_df("2026-01-01"),
        signals_df=_signals_df(signals),
    )

    assert features.loc[0, "googl_cloud_growth"] == pytest.approx(0.30)


def test_future_document_does_not_change_historical_feature():
    current = extract_cloud_growth_signals(
        company="Alphabet Inc.",
        ticker="GOOGL",
        text="Google Cloud revenue was up 30% year over year.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://abc.xyz/investor/earnings/",
        source_snapshot="current.json",
    )
    future = extract_cloud_growth_signals(
        company="Alphabet Inc.",
        ticker="GOOGL",
        text="Google Cloud revenue was up 99% year over year.",
        source_period="FY2026 Q2",
        published_at=_dt("2026-02-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://abc.xyz/investor/earnings/",
        source_snapshot="future.json",
    )

    base, _ = build_official_text_features(
        forecast_df=_forecast_df("2026-01-15"),
        signals_df=_signals_df(current),
    )
    mutated, _ = build_official_text_features(
        forecast_df=_forecast_df("2026-01-15"),
        signals_df=_signals_df([*current, *future]),
    )

    assert mutated.loc[0, "googl_cloud_growth"] == base.loc[0, "googl_cloud_growth"]


def test_duplicate_text_signal_is_not_counted_twice(tmp_path):
    _official_snapshot(
        tmp_path,
        ticker="NVDA",
        text="AI demand remains strong. AI demand remains strong.",
        published_at="2026-01-01T00:00:00+00:00",
    )

    _manifest, signals, _review = build_official_text_signal_tables(snapshot_dir=tmp_path)

    assert len(signals[signals["signal_name"] == "ai_demand_signal"]) == 1


def test_review_and_conflict_signals_do_not_enter_aggregation():
    review_signal = extract_transparent_text_signals(
        company="NVIDIA Corporation",
        ticker="NVDA",
        text="AI demand remains strong.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://investor.nvidia.com/",
        source_snapshot="snapshot.json",
    )[0]
    review_signal = replace(review_signal, data_status="review", review_status="manual_review")

    features, _lineage = build_official_text_features(
        forecast_df=_forecast_df("2026-01-02"),
        signals_df=_signals_df([review_signal]),
    )

    assert pd.isna(features.loc[0, "ai_demand_signal_aggregate"])
    assert features.loc[0, "text_signal_available_count"] == 0


def test_missing_text_signal_is_not_zero_or_neutral():
    features, _lineage = build_official_text_features(
        forecast_df=_forecast_df("2026-01-02"),
        signals_df=pd.DataFrame(columns=OFFICIAL_SIGNAL_COLUMNS),
    )

    assert pd.isna(features.loc[0, "ai_demand_signal_aggregate"])
    assert features.loc[0, "coverage_status"] == "unavailable"


def test_normalized_signal_mapping():
    assert normalized_signal_value("negative", "strong") == -2
    assert normalized_signal_value("negative", "moderate") == -1
    assert normalized_signal_value("neutral", "moderate") == 0
    assert normalized_signal_value("positive", "moderate") == 1
    assert normalized_signal_value("positive", "strong") == 2


def test_ambiguous_text_enters_manual_review():
    signals = extract_transparent_text_signals(
        company="NVIDIA Corporation",
        ticker="NVDA",
        text="It may be too early to tell whether AI demand will affect supply.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://investor.nvidia.com/",
        source_snapshot="snapshot.json",
    )

    assert signals[0].review_status == "manual_review"
    assert signals[0].data_status == "review"
    assert signals[0].normalized_signal is None


def test_source_snapshot_missing_fails_validation():
    signals = extract_cloud_growth_signals(
        company="Alphabet Inc.",
        ticker="GOOGL",
        text="Google Cloud revenue was up 30% year over year.",
        source_period="FY2026 Q1",
        published_at=_dt("2026-01-01T00:00:00+00:00"),
        source_document="official earnings release",
        source_url="https://abc.xyz/investor/earnings/",
        source_snapshot="snapshot.json",
    )
    df = _signals_df([replace(signals[0], source_snapshot="")])

    result = validate_official_signals(df)

    assert not result.is_valid
    assert any("source_snapshot" in error for error in result.errors)


def test_each_nvda_target_fiscal_quarter_must_be_unique():
    features, lineage = build_official_text_features(
        forecast_df=_forecast_df("2026-01-01", "2026-02-01"),
        signals_df=pd.DataFrame(columns=OFFICIAL_SIGNAL_COLUMNS),
    )
    features.loc[1, "target_fiscal_quarter"] = features.loc[0, "target_fiscal_quarter"]

    result = validate_official_text_features(features, lineage)

    assert not result.is_valid
    assert any("unique" in error for error in result.errors)


def test_default_pytest_does_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("network should not be used in default pytest")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    features, lineage = build_official_text_features(
        forecast_df=_forecast_df("2026-01-01"),
        signals_df=pd.DataFrame(columns=OFFICIAL_SIGNAL_COLUMNS),
    )

    assert validate_official_text_features(features, lineage).is_valid


def test_phase3b_does_not_train_models_or_use_random_split():
    sources = "\n".join(
        [
            inspect.getsource(official_text_feature_builder),
            inspect.getsource(build_phase3b_official_text_signals),
            inspect.getsource(official_text_signals),
        ]
    )

    assert "Ridge" not in sources
    assert ".fit(" not in sources
    assert "train_test_split" not in sources
    assert "random_state" not in sources


def test_live_download_script_is_not_a_pytest_module():
    script_names = {path.name for path in Path("scripts").glob("download_*.py")}

    assert "download_official_text_documents.py" in script_names
    assert not any(Path("tests").glob("download_official_text_documents.py"))

