"""Utilities for as-of-date filtering before modeling or reporting."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from typing import Iterable, Literal

from src.data_models import SourceSnapshotRecord


AvailabilityMode = Literal["historical_reconstruction", "live_ingestion"]
DEFAULT_USABLE_STATUSES = frozenset({"fetched", "parsed", "validated"})


def end_of_as_of_day(as_of_date: date) -> datetime:
    return datetime.combine(as_of_date, time.max, tzinfo=timezone.utc)


def filter_snapshots_as_of(
    records: Iterable[SourceSnapshotRecord],
    *,
    as_of_date: date,
    mode: AvailabilityMode = "historical_reconstruction",
    allow_unknown_published_at: bool = False,
    usable_statuses: set[str] | frozenset[str] = DEFAULT_USABLE_STATUSES,
) -> list[SourceSnapshotRecord]:
    """Keep only records that were available by the requested as-of date."""

    if mode not in {"historical_reconstruction", "live_ingestion"}:
        raise ValueError(f"Unknown availability mode: {mode}")

    cutoff = end_of_as_of_day(as_of_date)
    available: list[SourceSnapshotRecord] = []
    for record in records:
        if record.status not in usable_statuses:
            continue

        if mode == "live_ingestion" and record.retrieved_at.astimezone(timezone.utc) > cutoff:
            continue

        if record.published_at is None:
            if not allow_unknown_published_at:
                continue
        elif record.published_at.astimezone(timezone.utc) > cutoff:
            continue

        available.append(record)
    return available
