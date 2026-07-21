"""Build the NVIDIA guidance-vs-actual dataset for phase 2A."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.data_models import SourceSnapshotRecord, utc_now
from src.extraction.nvda_actual_revenue_extractor import (
    ActualRevenueRecord,
    extract_actual_revenue,
)
from src.extraction.nvda_guidance_extractor import (
    NvdaGuidanceRecord,
    extract_actual_revenue_from_release_text,
    extract_guidance_from_release,
    html_to_text,
    parse_press_release_date,
)
from src.snapshot_store import SnapshotStore
from src.validation.guidance_actual_validation import assert_valid_guidance_actuals


NVDA_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json"


@dataclass(frozen=True)
class NvdaReleaseSource:
    fiscal_year: int
    fiscal_quarter: str
    url: str


RELEASE_SOURCES = [
    NvdaReleaseSource(2024, "Q1", "https://investor.nvidia.com/news/press-release-details/2023/NVIDIA-Announces-Financial-Results-for-First-Quarter-Fiscal-2024/default.aspx"),
    NvdaReleaseSource(2024, "Q2", "https://investor.nvidia.com/news/press-release-details/2023/NVIDIA-Announces-Financial-Results-for-Second-Quarter-Fiscal-2024/default.aspx"),
    NvdaReleaseSource(2024, "Q3", "https://investor.nvidia.com/news/press-release-details/2023/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2024/default.aspx"),
    NvdaReleaseSource(2024, "Q4", "https://investor.nvidia.com/news/press-release-details/2024/NVIDIA-Announces-Financial-Results-for-Fourth-Quarter-and-Fiscal-2024/"),
    NvdaReleaseSource(2025, "Q1", "https://investor.nvidia.com/news/press-release-details/2024/NVIDIA-Announces-Financial-Results-for-First-Quarter-Fiscal-2025/default.aspx"),
    NvdaReleaseSource(2025, "Q2", "https://investor.nvidia.com/news/press-release-details/2024/NVIDIA-Announces-Financial-Results-for-Second-Quarter-Fiscal-2025/default.aspx"),
    NvdaReleaseSource(2025, "Q3", "https://investor.nvidia.com/news/press-release-details/2024/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2025/default.aspx"),
    NvdaReleaseSource(2025, "Q4", "https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Announces-Financial-Results-for-Fourth-Quarter-and-Fiscal-2025/"),
    NvdaReleaseSource(2026, "Q1", "https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Announces-Financial-Results-for-First-Quarter-Fiscal-2026/"),
    NvdaReleaseSource(2026, "Q2", "https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Announces-Financial-Results-for-Second-Quarter-Fiscal-2026/default.aspx"),
    NvdaReleaseSource(2026, "Q3", "https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2026/default.aspx"),
    NvdaReleaseSource(2026, "Q4", "https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Announces-Financial-Results-for-Fourth-Quarter-and-Fiscal-2026/"),
    NvdaReleaseSource(2027, "Q1", "https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Announces-Financial-Results-for-First-Quarter-Fiscal-2027/default.aspx"),
]


def _json_default(value: Any) -> str:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Object is not JSON serializable: {value!r}")


def find_latest_companyfacts_snapshot(snapshot_dir: Path) -> Path:
    candidates: list[tuple[str, Path]] = []
    for path in snapshot_dir.glob("*_NVDA_sec_edgar_*.json"):
        with path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        payload = snapshot.get("payload") or {}
        if "facts" not in payload:
            continue
        candidates.append((snapshot.get("record", {}).get("retrieved_at", ""), path))
    if not candidates:
        raise FileNotFoundError("No NVDA SEC companyfacts snapshot found")
    return sorted(candidates)[-1][1]


def find_latest_release_snapshots(snapshot_dir: Path) -> dict[tuple[int, str], Path]:
    matches: dict[tuple[int, str], tuple[str, Path]] = {}
    for path in snapshot_dir.glob("*_NVDA_company_ir_*.json"):
        with path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        record = snapshot.get("record", {})
        if record.get("document_type") != "earnings_release":
            continue
        key = (record.get("fiscal_year"), record.get("fiscal_quarter"))
        if key[0] is None or key[1] is None:
            continue
        retrieved_at = record.get("retrieved_at", "")
        if key not in matches or retrieved_at > matches[key][0]:
            matches[key] = (retrieved_at, path)

    required = {(source.fiscal_year, source.fiscal_quarter) for source in RELEASE_SOURCES}
    missing = required - set(matches)
    if missing:
        raise FileNotFoundError(f"Missing release snapshots: {sorted(missing)}")
    return {key: path for key, (_retrieved_at, path) in matches.items() if key in required}


def fetch_release_page(
    *,
    source: NvdaReleaseSource,
    snapshot_store: SnapshotStore,
    as_of_date: date,
    session: requests.Session | None = None,
) -> tuple[str, Path]:
    http = session or requests.Session()
    http.headers.update({"User-Agent": "nvda-earnings-nowcast/phase2a"})
    retrieved_at = utc_now()
    response = http.get(source.url, timeout=30)
    if response.status_code >= 400:
        record = SourceSnapshotRecord(
            source_url=source.url,
            source_name=f"NVIDIA FY{source.fiscal_year} {source.fiscal_quarter} earnings release",
            source_type="company_ir",
            ticker="NVDA",
            document_type="earnings_release",
            fiscal_year=source.fiscal_year,
            fiscal_quarter=source.fiscal_quarter,
            status="unavailable",
            retrieved_at=retrieved_at,
            as_of_date=as_of_date,
            error_message=f"HTTP {response.status_code}",
        )
        snapshot_store.save(record, payload=None)
        raise RuntimeError(f"Unable to fetch {source.url}: HTTP {response.status_code}")

    text = response.text
    published_at = None
    try:
        from src.extraction.nvda_guidance_extractor import parse_press_release_date

        published_at = parse_press_release_date(html_to_text(text))
    except Exception:
        published_at = None
    record = SourceSnapshotRecord(
        source_url=source.url,
        source_name=f"NVIDIA FY{source.fiscal_year} {source.fiscal_quarter} earnings release",
        source_type="company_ir",
        ticker="NVDA",
        document_type="earnings_release",
        fiscal_year=source.fiscal_year,
        fiscal_quarter=source.fiscal_quarter,
        status="fetched",
        retrieved_at=retrieved_at,
        as_of_date=as_of_date,
        published_at=published_at,
        extra={
            "http_status": response.status_code,
            "data_status": "fetched",
            "content_type": response.headers.get("content-type"),
        },
    )
    path = snapshot_store.save(record, payload={"html": text})
    return text, path


def load_release_snapshots(paths: dict[tuple[int, str], Path]) -> dict[tuple[int, str], str]:
    release_html: dict[tuple[int, str], str] = {}
    for key, path in paths.items():
        with path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        release_html[key] = snapshot["payload"]["html"]
    return release_html


def _decimal_to_float(value: Decimal | None) -> float | None:
    if value is None:
        return None
    return float(value)


def determine_actual_availability(
    *,
    actual_ir_published_at: datetime,
    actual_sec_filed_at: datetime,
) -> tuple[datetime, str]:
    """Return the first official availability timestamp and source label.

    NVIDIA release timestamps are date-level only in phase 2A. If IR and SEC
    dates are equal, prefer `nvidia_ir` because the earnings release contains
    both the completed-quarter actual and next-quarter guidance.
    """

    if actual_ir_published_at <= actual_sec_filed_at:
        return actual_ir_published_at, "nvidia_ir"
    return actual_sec_filed_at, "sec"


def _guidance_row(
    guidance_record: NvdaGuidanceRecord,
    actual_record: ActualRevenueRecord,
    actual_release_html: str | None,
    actual_ir_source_url: str,
    actual_ir_source_document: str,
    actual_ir_source_snapshot: str,
    actual_ir_published_at_override: datetime | None = None,
) -> dict[str, Any]:
    guidance = guidance_record.guidance
    actual = actual_record.actual_revenue
    actual_minus_midpoint = actual - guidance.midpoint
    actual_minus_high = actual - guidance.high
    validation_notes = [actual_record.calculation_basis]
    data_status = "validated"

    if actual_release_html is None:
        raise RuntimeError("Missing NVIDIA IR release for actual revenue availability date")

    actual_release_text = html_to_text(actual_release_html)
    actual_ir_published_at = actual_ir_published_at_override or parse_press_release_date(
        actual_release_text
    )
    actual_sec_filed_at = actual_record.published_at
    actual_available_at, actual_available_source = determine_actual_availability(
        actual_ir_published_at=actual_ir_published_at,
        actual_sec_filed_at=actual_sec_filed_at,
    )

    ir_actual = extract_actual_revenue_from_release_text(actual_release_text)
    if ir_actual is not None:
        if abs(ir_actual - actual) <= Decimal("0.050"):
            validation_notes.append(f"IR rounded actual revenue {ir_actual} matched SEC")
        else:
            data_status = "conflict"
            validation_notes.append(
                f"IR rounded actual revenue {ir_actual} conflicts with SEC {actual}"
            )

    return {
        "target_fiscal_year": guidance_record.target_fiscal_year,
        "target_fiscal_quarter": guidance_record.target_fiscal_quarter,
        "target_period_end": guidance_record.target_period_end.isoformat(),
        "guidance_issued_fiscal_year": guidance_record.guidance_issued_fiscal_year,
        "guidance_issued_fiscal_quarter": guidance_record.guidance_issued_fiscal_quarter,
        "guidance_published_at": guidance_record.guidance_published_at.isoformat(),
        "guidance_raw_text": guidance.raw_text,
        "guidance_low": _decimal_to_float(guidance.low),
        "guidance_midpoint": _decimal_to_float(guidance.midpoint),
        "guidance_high": _decimal_to_float(guidance.high),
        "guidance_tolerance_pct": _decimal_to_float(guidance.tolerance_pct),
        "guidance_currency": guidance.currency,
        "guidance_unit": guidance.unit,
        "guidance_source_url": guidance_record.source_url,
        "guidance_source_document": guidance_record.source_document,
        "guidance_source_snapshot": guidance_record.source_snapshot,
        "guidance_extraction_method": guidance.extraction_method,
        "guidance_review_status": guidance.review_status,
        "actual_revenue": _decimal_to_float(actual),
        "actual_revenue_currency": actual_record.currency,
        "actual_revenue_unit": actual_record.unit,
        "actual_ir_published_at": actual_ir_published_at.isoformat(),
        "actual_ir_source_url": actual_ir_source_url,
        "actual_ir_source_document": actual_ir_source_document,
        "actual_ir_source_snapshot": actual_ir_source_snapshot,
        "actual_sec_filed_at": actual_sec_filed_at.isoformat(),
        "actual_available_at": actual_available_at.isoformat(),
        "actual_available_source": actual_available_source,
        "actual_period_start": actual_record.period_start.isoformat(),
        "actual_period_end": actual_record.period_end.isoformat(),
        "actual_source_url": actual_record.source_url,
        "actual_source_document": actual_record.source_document,
        "actual_source_snapshot": actual_record.source_snapshot,
        "actual_source_type": actual_record.source_type,
        "actual_source_priority": actual_record.source_priority,
        "actual_sec_concept": actual_record.sec_concept,
        "actual_sec_form": actual_record.sec_form,
        "actual_accession_number": actual_record.accession_number,
        "actual_calculation_method": actual_record.extraction_method,
        "actual_crosscheck_source": actual_record.crosscheck_source,
        "actual_crosscheck_difference": _decimal_to_float(actual_record.crosscheck_difference),
        "actual_minus_midpoint": _decimal_to_float(actual_minus_midpoint),
        "actual_minus_midpoint_pct": _decimal_to_float(actual_minus_midpoint / guidance.midpoint),
        "actual_minus_high": _decimal_to_float(actual_minus_high),
        "actual_minus_high_pct": _decimal_to_float(actual_minus_high / guidance.high),
        "beat_guidance_midpoint": actual > guidance.midpoint,
        "beat_guidance_high": actual > guidance.high,
        "data_status": data_status,
        "validation_notes": "; ".join(validation_notes),
    }


def build_dataset_from_snapshots(
    *,
    release_snapshot_paths: dict[tuple[int, str], Path],
    companyfacts_snapshot_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    release_html = load_release_snapshots(release_snapshot_paths)
    with companyfacts_snapshot_path.open("r", encoding="utf-8") as handle:
        companyfacts_snapshot = json.load(handle)
    companyfacts = companyfacts_snapshot["payload"]

    guidance_records: list[NvdaGuidanceRecord] = []
    review_rows: list[dict[str, Any]] = []
    for source in RELEASE_SOURCES[:-1]:
        snapshot_path = release_snapshot_paths[(source.fiscal_year, source.fiscal_quarter)]
        html_text = release_html[(source.fiscal_year, source.fiscal_quarter)]
        guidance_record = extract_guidance_from_release(
            html_text=html_text,
            source_url=source.url,
            source_document=f"FY{source.fiscal_year} {source.fiscal_quarter} earnings release",
            source_snapshot=str(snapshot_path),
        )
        if guidance_record.guidance.review_status != "auto_passed":
            review_rows.append(
                {
                    "source_url": source.url,
                    "source_snapshot": str(snapshot_path),
                    "raw_text": guidance_record.guidance.raw_text,
                    "review_status": guidance_record.guidance.review_status,
                    "notes": guidance_record.guidance.validation_notes,
                }
            )
            continue
        guidance_records.append(guidance_record)

    rows: list[dict[str, Any]] = []
    for guidance_record in guidance_records:
        actual_record = extract_actual_revenue(
            companyfacts=companyfacts,
            fiscal_year=guidance_record.target_fiscal_year,
            fiscal_quarter=guidance_record.target_fiscal_quarter,
            source_url=NVDA_COMPANYFACTS_URL,
            source_snapshot=str(companyfacts_snapshot_path),
        )
        actual_key = (
            guidance_record.target_fiscal_year,
            guidance_record.target_fiscal_quarter,
        )
        actual_release_html = release_html.get(actual_key)
        actual_release_source = next(
            source
            for source in RELEASE_SOURCES
            if (source.fiscal_year, source.fiscal_quarter) == actual_key
        )
        actual_release_snapshot = release_snapshot_paths[actual_key]
        row = _guidance_row(
            guidance_record,
            actual_record,
            actual_release_html,
            actual_ir_source_url=actual_release_source.url,
            actual_ir_source_document=(
                f"FY{actual_release_source.fiscal_year} "
                f"{actual_release_source.fiscal_quarter} earnings release"
            ),
            actual_ir_source_snapshot=str(actual_release_snapshot),
        )
        if row["data_status"] == "conflict":
            review_rows.append(
                {
                    "source_url": row["actual_source_url"],
                    "source_snapshot": row["actual_source_snapshot"],
                    "raw_text": row["validation_notes"],
                    "review_status": "conflict",
                    "notes": "SEC companyfacts and NVIDIA IR actual revenue disagree",
                }
            )
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["target_fiscal_year", "target_fiscal_quarter"])
    assert_valid_guidance_actuals(df)
    review_df = pd.DataFrame(
        review_rows,
        columns=["source_url", "source_snapshot", "raw_text", "review_status", "notes"],
    )
    return df, review_df


def fetch_release_snapshots(
    *,
    snapshot_dir: Path,
    as_of_date: date,
) -> dict[tuple[int, str], Path]:
    store = SnapshotStore(snapshot_dir)
    paths: dict[tuple[int, str], Path] = {}
    session = requests.Session()
    for source in RELEASE_SOURCES:
        _html_text, path = fetch_release_page(
            source=source,
            snapshot_store=store,
            as_of_date=as_of_date,
            session=session,
        )
        paths[(source.fiscal_year, source.fiscal_quarter)] = path
    return paths


def build_live_dataset(
    *,
    snapshot_dir: Path,
    output_csv: Path,
    review_csv: Path,
    as_of_date: date,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    release_paths = fetch_release_snapshots(snapshot_dir=snapshot_dir, as_of_date=as_of_date)
    companyfacts_snapshot = find_latest_companyfacts_snapshot(snapshot_dir)
    df, review_df = build_dataset_from_snapshots(
        release_snapshot_paths=release_paths,
        companyfacts_snapshot_path=companyfacts_snapshot,
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    review_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    review_df.to_csv(review_csv, index=False)
    return df, review_df


def build_dataset_reusing_snapshots(
    *,
    snapshot_dir: Path,
    output_csv: Path,
    review_csv: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    release_paths = find_latest_release_snapshots(snapshot_dir)
    companyfacts_snapshot = find_latest_companyfacts_snapshot(snapshot_dir)
    df, review_df = build_dataset_from_snapshots(
        release_snapshot_paths=release_paths,
        companyfacts_snapshot_path=companyfacts_snapshot,
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    review_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    review_df.to_csv(review_csv, index=False)
    return df, review_df
