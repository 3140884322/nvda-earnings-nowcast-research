from datetime import date, datetime, timezone
import json

from src.data_models import SourceSnapshotRecord
from src.snapshot_store import SnapshotStore


def test_snapshot_store_never_overwrites(tmp_path):
    store = SnapshotStore(tmp_path)
    record = SourceSnapshotRecord(
        source_url="https://example.com/source",
        source_name="example",
        source_type="sec_edgar",
        ticker="TEST",
        metric_name="total_revenue",
        status="validated",
        retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        as_of_date=date(2026, 1, 1),
        published_at=datetime(2025, 12, 31, tzinfo=timezone.utc),
        period_start=date(2025, 10, 1),
        period_end=date(2025, 12, 31),
        fiscal_year=2025,
        fiscal_quarter="Q4",
        raw_value="1",
        normalized_value="1",
        currency="USD",
        unit="USD",
    )

    first = store.save(record, payload={"raw": "first"})
    second = store.save(record, payload={"raw": "second"})

    assert first != second
    assert first.exists()
    assert second.exists()
    assert len(list(tmp_path.glob("*.json"))) == 2

    first_payload = json.loads(first.read_text(encoding="utf-8"))["payload"]
    second_payload = json.loads(second.read_text(encoding="utf-8"))["payload"]
    assert first_payload == {"raw": "first"}
    assert second_payload == {"raw": "second"}

    loaded = store.load(first)
    loaded_record = loaded["record"]
    assert loaded_record["source_url"] == "https://example.com/source"
    assert loaded_record["published_at"] == "2025-12-31T00:00:00Z"
    assert loaded_record["retrieved_at"] == "2026-01-01T00:00:00Z"
    assert loaded_record["as_of_date"] == "2026-01-01"
    assert loaded_record["fiscal_period"] == {
        "period_start": "2025-10-01",
        "period_end": "2025-12-31",
        "fiscal_year": 2025,
        "fiscal_quarter": "Q4",
    }
