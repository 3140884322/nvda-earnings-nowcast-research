"""Core data models for phase 1 ingestion and snapshotting."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)


SourceType = Literal[
    "sec_edgar",
    "company_ir",
    "tsmc_monthly_revenue",
    "manual_consensus",
    "other",
]
SnapshotStatus = Literal["fetched", "parsed", "validated", "unavailable"]
FiscalQuarter = Literal["Q1", "Q2", "Q3", "Q4", "FY"]


class DataUnavailableError(RuntimeError):
    """Raised when a source could not be retrieved or parsed honestly."""


class FiscalPeriod(BaseModel):
    """A normalized fiscal period with explicit fiscal and calendar dates."""

    fiscal_year: int
    fiscal_quarter: FiscalQuarter
    period_start: date | None = None
    period_end: date


class MoneyValue(BaseModel):
    """Amount representation retaining both raw and normalized values."""

    raw_value: str | int | float | Decimal
    normalized_value: Decimal
    currency: str
    unit: str

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        value = value.strip().upper()
        if not value:
            raise ValueError("currency is required for monetary values")
        return value

    @field_validator("unit")
    @classmethod
    def require_unit(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("unit is required for monetary values")
        return value


class SourceSnapshotRecord(BaseModel):
    """Metadata that accompanies each immutable raw-source snapshot."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_url: str
    source_name: str
    source_type: SourceType
    status: SnapshotStatus
    retrieved_at: datetime
    as_of_date: date

    ticker: str | None = None
    metric_name: str | None = None
    document_type: str | None = None
    source_document: str | None = None
    period_start: date | None = None
    period_end: date | None = None
    fiscal_year: int | None = None
    fiscal_quarter: FiscalQuarter | None = None
    published_at: datetime | None = None

    raw_value: str | int | float | Decimal | None = None
    normalized_value: Decimal | None = None
    currency: str | None = None
    unit: str | None = None
    error_message: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("source_url", "source_name")
    @classmethod
    def require_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("source fields cannot be blank")
        return value

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str | None) -> str | None:
        return value.strip().upper() if value else value

    @field_validator("currency")
    @classmethod
    def normalize_optional_currency(cls, value: str | None) -> str | None:
        return value.strip().upper() if value else value

    @field_validator("retrieved_at", "published_at")
    @classmethod
    def require_timezone(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return value
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("datetime fields must be timezone-aware")
        return value

    @computed_field
    @property
    def fiscal_period(self) -> dict[str, Any] | None:
        if not any(
            [
                self.period_start,
                self.period_end,
                self.fiscal_year,
                self.fiscal_quarter,
            ]
        ):
            return None
        return {
            "period_start": self.period_start,
            "period_end": self.period_end,
            "fiscal_year": self.fiscal_year,
            "fiscal_quarter": self.fiscal_quarter,
        }

    @model_validator(mode="after")
    def validate_status_and_amounts(self) -> "SourceSnapshotRecord":
        if self.status == "unavailable" and not self.error_message:
            raise ValueError("unavailable snapshots require error_message")
        has_amount = self.raw_value is not None or self.normalized_value is not None
        if has_amount and (self.currency is None or self.unit is None):
            raise ValueError("amount snapshots require currency and unit")
        return self


class FilingMetadata(BaseModel):
    """SEC filing metadata from the submissions endpoint."""

    ticker: str
    cik: str
    accession_number: str
    form: str
    filing_date: date
    report_date: date | None = None
    accepted_at: datetime | None = None
    fiscal_year: int | None = None
    fiscal_quarter: FiscalQuarter | None = None
    primary_document: str | None = None
    source_url: str

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()


class SecFactRecord(BaseModel):
    """A normalized row extracted from SEC companyfacts JSON."""

    ticker: str
    cik: str | None = None
    field_name: str
    taxonomy: str
    concept: str
    form: str | None = None
    accession_number: str | None = None
    period_start: date | None = None
    period_end: date
    fiscal_year: int | None = None
    fiscal_quarter: FiscalQuarter | None = None
    published_at: date | None = None
    frame: str | None = None
    raw_value: str | int | float | Decimal
    normalized_value: Decimal
    currency: str | None = None
    unit: str

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()


class SecFactExtraction(BaseModel):
    """Result object for SEC concept extraction."""

    rows: list[SecFactRecord] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)


class ManualConsensusRecord(BaseModel):
    """One manually maintained consensus estimate row."""

    ticker: str
    fiscal_quarter: str
    estimate_date: date
    revenue_consensus: Decimal
    eps_consensus: Decimal
    source_name: str

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str) -> str:
        value = value.strip().upper()
        if not value:
            raise ValueError("ticker is required")
        return value

    @field_validator("fiscal_quarter")
    @classmethod
    def validate_fiscal_quarter_label(cls, value: str) -> str:
        value = value.strip().upper()
        if not value.startswith("FY"):
            raise ValueError("fiscal_quarter must use a label like FY2027Q2")
        year_part = value[2:6]
        quarter_part = value[6:]
        if not year_part.isdigit() or quarter_part not in {"Q1", "Q2", "Q3", "Q4"}:
            raise ValueError("fiscal_quarter must use a label like FY2027Q2")
        return value

    @field_validator("source_name")
    @classmethod
    def require_source_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("source_name is required")
        return value


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc)
