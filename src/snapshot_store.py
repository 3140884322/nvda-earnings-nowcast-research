"""Immutable raw snapshot writer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from uuid import uuid4

from src.data_models import SourceSnapshotRecord


def _safe_filename_part(value: str | None, fallback: str) -> str:
    text = value or fallback
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return text[:80] or fallback


class SnapshotStore:
    """Writes source snapshots using unique filenames and exclusive create."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def build_path(self, record: SourceSnapshotRecord) -> Path:
        retrieved = record.retrieved_at.strftime("%Y%m%dT%H%M%S%f%z")
        ticker = _safe_filename_part(record.ticker, "NO_TICKER")
        source = _safe_filename_part(record.source_type, "source")
        metric = _safe_filename_part(record.metric_name, "raw")
        suffix = uuid4().hex
        return self.root / f"{retrieved}_{ticker}_{source}_{metric}_{suffix}.json"

    def save(self, record: SourceSnapshotRecord, payload: object | None = None) -> Path:
        path = self.build_path(record)
        body = {
            "schema_version": 1,
            "record": record.model_dump(mode="json"),
            "payload": payload,
        }
        with path.open("x", encoding="utf-8") as handle:
            json.dump(body, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        return path

    def load(self, path: str | Path) -> dict[str, object]:
        snapshot_path = Path(path)
        with snapshot_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
