"""SEC EDGAR API client and first-stage XBRL fact normalization."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Iterable, Mapping

import requests

from src.data_models import (
    DataUnavailableError,
    FilingMetadata,
    SecFactExtraction,
    SecFactRecord,
    utc_now,
)


SEC_BASE_URL = "https://data.sec.gov"
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class SecJsonResponse:
    """Raw SEC JSON response plus request metadata needed for smoke tests."""

    source_url: str
    http_status: int
    retrieved_at: datetime
    data: dict[str, Any]


def normalize_cik(cik: str | int) -> str:
    digits = re.sub(r"\D", "", str(cik))
    if not digits:
        raise ValueError("CIK must contain digits")
    return digits.zfill(10)


def validate_sec_user_agent(user_agent: str) -> str:
    user_agent = user_agent.strip()
    if not user_agent:
        raise ValueError("SEC User-Agent is required")
    if "@" not in user_agent:
        raise ValueError("SEC User-Agent should include a contact email")
    return user_agent


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value)


def _currency_from_unit(unit: str) -> str | None:
    if unit == "USD" or unit.startswith("USD"):
        return "USD"
    return None


class SecEdgarClient:
    """Thin SEC API client with required User-Agent, timeout, retry, and pacing."""

    def __init__(
        self,
        *,
        user_agent: str,
        base_url: str = SEC_BASE_URL,
        request_interval_seconds: float = 0.2,
        timeout_seconds: float = 20,
        max_retries: int = 3,
        session: requests.Session | None = None,
    ) -> None:
        self.user_agent = validate_sec_user_agent(user_agent)
        self.base_url = base_url.rstrip("/")
        self.request_interval_seconds = request_interval_seconds
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json",
            }
        )
        self._last_request_at = 0.0

    @classmethod
    def from_env(cls, **kwargs: Any) -> "SecEdgarClient":
        user_agent = os.environ.get("SEC_USER_AGENT", "")
        return cls(user_agent=user_agent, **kwargs)

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.request_interval_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)

    def url_for_path(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _get_json_response(self, path: str) -> SecJsonResponse:
        url = self.url_for_path(path)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            self._last_request_at = time.monotonic()
            try:
                response = self.session.get(url, timeout=self.timeout_seconds)
                retrieved_at = utc_now()
                if response.status_code in RETRY_STATUS_CODES and attempt < self.max_retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                if response.status_code >= 400:
                    raise DataUnavailableError(
                        f"SEC request failed with HTTP {response.status_code}: {url}"
                    )
                return SecJsonResponse(
                    source_url=url,
                    http_status=response.status_code,
                    retrieved_at=retrieved_at,
                    data=response.json(),
                )
            except (requests.RequestException, ValueError, DataUnavailableError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                break
        raise DataUnavailableError(f"SEC request unavailable: {url}") from last_error

    def _get_json(self, path: str) -> dict[str, Any]:
        return self._get_json_response(path).data

    def get_company_submissions(self, cik: str | int) -> dict[str, Any]:
        normalized = normalize_cik(cik)
        return self._get_json(f"/submissions/CIK{normalized}.json")

    def get_company_facts(self, cik: str | int) -> dict[str, Any]:
        normalized = normalize_cik(cik)
        return self._get_json(f"/api/xbrl/companyfacts/CIK{normalized}.json")

    def get_company_submissions_response(self, cik: str | int) -> SecJsonResponse:
        normalized = normalize_cik(cik)
        return self._get_json_response(f"/submissions/CIK{normalized}.json")

    def get_company_facts_response(self, cik: str | int) -> SecJsonResponse:
        normalized = normalize_cik(cik)
        return self._get_json_response(f"/api/xbrl/companyfacts/CIK{normalized}.json")

    def list_recent_filings(
        self,
        *,
        ticker: str,
        cik: str | int,
        forms: Iterable[str] = ("10-Q", "10-K", "8-K"),
        limit: int = 20,
    ) -> list[FilingMetadata]:
        submissions = self.get_company_submissions(cik)
        return parse_recent_filings(
            submissions,
            ticker=ticker,
            cik=cik,
            forms=forms,
            limit=limit,
        )


def parse_recent_filings(
    submissions: Mapping[str, Any],
    *,
    ticker: str,
    cik: str | int | None = None,
    forms: Iterable[str] = ("10-Q", "10-K", "8-K"),
    limit: int = 20,
) -> list[FilingMetadata]:
    """Parse SEC submissions JSON without making a network request."""

    normalized_cik = normalize_cik(cik or submissions.get("cik"))
    recent = submissions.get("filings", {}).get("recent", {})
    wanted_forms = set(forms)
    results: list[FilingMetadata] = []

    for index, form in enumerate(recent.get("form", [])):
        if form not in wanted_forms:
            continue
        accession = recent.get("accessionNumber", [])[index]
        primary_document = recent.get("primaryDocument", [None])[index]
        accession_path = accession.replace("-", "")
        source_url = (
            f"https://www.sec.gov/Archives/edgar/data/"
            f"{int(normalized_cik)}/{accession_path}/{primary_document}"
        )
        results.append(
            FilingMetadata(
                ticker=ticker,
                cik=normalized_cik,
                accession_number=accession,
                form=form,
                filing_date=_parse_date(recent.get("filingDate", [None])[index]),
                report_date=_parse_date(recent.get("reportDate", [None])[index]),
                accepted_at=_parse_datetime(
                    recent.get("acceptanceDateTime", [None])[index]
                ),
                primary_document=primary_document,
                source_url=source_url,
            )
        )
        if len(results) >= limit:
            break
    return results


def standardize_company_facts(
    company_facts: Mapping[str, Any],
    *,
    ticker: str,
    field_map: Mapping[str, Iterable[str]],
    forms: Iterable[str] = ("10-Q", "10-K", "8-K"),
    taxonomy: str = "us-gaap",
    as_of_date: date | None = None,
    raise_on_missing: bool = False,
) -> SecFactExtraction:
    """Extract configured SEC concepts without filling missing fields."""

    cik = str(company_facts.get("cik")) if company_facts.get("cik") else None
    facts = company_facts.get("facts", {}).get(taxonomy, {})
    allowed_forms = set(forms)
    rows: list[SecFactRecord] = []
    missing_fields: list[str] = []

    for field_name, concepts in field_map.items():
        field_rows: list[SecFactRecord] = []
        for concept in concepts:
            concept_body = facts.get(concept)
            if not concept_body:
                continue
            for unit, unit_rows in concept_body.get("units", {}).items():
                for raw in unit_rows:
                    form = raw.get("form")
                    if form and form not in allowed_forms:
                        continue
                    filed_at = _parse_date(raw.get("filed"))
                    if as_of_date and filed_at and filed_at > as_of_date:
                        continue
                    period_end = _parse_date(raw.get("end"))
                    if period_end is None:
                        continue
                    value = raw.get("val")
                    if value is None:
                        continue
                    field_rows.append(
                        SecFactRecord(
                            ticker=ticker,
                            cik=normalize_cik(cik) if cik else None,
                            field_name=field_name,
                            taxonomy=taxonomy,
                            concept=concept,
                            form=form,
                            accession_number=raw.get("accn"),
                            period_start=_parse_date(raw.get("start")),
                            period_end=period_end,
                            fiscal_year=raw.get("fy"),
                            fiscal_quarter=raw.get("fp"),
                            published_at=filed_at,
                            frame=raw.get("frame"),
                            raw_value=value,
                            normalized_value=Decimal(str(value)),
                            currency=_currency_from_unit(unit),
                            unit=unit,
                        )
                    )
        if field_rows:
            rows.extend(field_rows)
        else:
            missing_fields.append(field_name)

    if missing_fields and raise_on_missing:
        raise DataUnavailableError(f"Missing SEC fact fields: {missing_fields}")

    return SecFactExtraction(rows=rows, missing_fields=missing_fields)
