from datetime import date, datetime, timezone

from src.data_availability import filter_snapshots_as_of
from src.data_models import SourceSnapshotRecord


def _record(
    *,
    published_at: datetime | None,
    retrieved_at: datetime,
    status: str = "validated",
):
    return SourceSnapshotRecord(
        source_url="https://example.com/source",
        source_name="example",
        source_type="company_ir",
        ticker="TEST",
        status=status,
        retrieved_at=retrieved_at,
        as_of_date=date(2026, 1, 31),
        published_at=published_at,
        error_message="unavailable" if status == "unavailable" else None,
    )


def test_filters_out_data_published_after_as_of_date():
    records = [
        _record(
            published_at=datetime(2026, 1, 30, tzinfo=timezone.utc),
            retrieved_at=datetime(2026, 1, 31, 12, tzinfo=timezone.utc),
        ),
        _record(
            published_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            retrieved_at=datetime(2026, 1, 31, 12, tzinfo=timezone.utc),
        ),
    ]

    available = filter_snapshots_as_of(records, as_of_date=date(2026, 1, 31))

    assert len(available) == 1
    assert available[0].published_at == datetime(2026, 1, 30, tzinfo=timezone.utc)


def test_prevents_future_retrieval_leakage():
    records = [
        _record(
            published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            retrieved_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
        )
    ]

    live_available = filter_snapshots_as_of(
        records,
        as_of_date=date(2026, 1, 31),
        mode="live_ingestion",
    )
    historical_available = filter_snapshots_as_of(
        records,
        as_of_date=date(2026, 1, 31),
        mode="historical_reconstruction",
    )

    assert live_available == []
    assert historical_available == records


def test_unavailable_records_are_not_usable():
    records = [
        _record(
            published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            retrieved_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
            status="unavailable",
        )
    ]

    assert filter_snapshots_as_of(records, as_of_date=date(2026, 1, 31)) == []
