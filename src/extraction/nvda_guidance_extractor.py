"""NVIDIA revenue guidance extraction for phase 2A.

The extractor only turns official source text into structured guidance records.
It does not produce forecasts or trading signals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Literal

from lxml import html

from src.data_models import DataUnavailableError
from src.fiscal_calendar import nvidia_fiscal_period, nvidia_fiscal_quarter_ends


ORDINAL_TO_QUARTER = {
    "first": "Q1",
    "second": "Q2",
    "third": "Q3",
    "fourth": "Q4",
}
QUARTER_TO_ORDINAL = {value: key for key, value in ORDINAL_TO_QUARTER.items()}
NUMBER_WORDS = {
    "one": Decimal("1"),
    "two": Decimal("2"),
    "three": Decimal("3"),
    "four": Decimal("4"),
    "five": Decimal("5"),
}
MONEY_SCALE_TO_BILLIONS = {
    "billion": Decimal("1"),
    "billions": Decimal("1"),
    "million": Decimal("0.001"),
    "millions": Decimal("0.001"),
}
GuidanceExtractionMethod = Literal[
    "automatic_point_plus_minus_pct",
    "automatic_range",
    "automatic_point_plus_minus_amount",
    "manual_review",
]


@dataclass(frozen=True)
class GuidanceParseResult:
    raw_text: str
    low: Decimal | None
    midpoint: Decimal | None
    high: Decimal | None
    tolerance_pct: Decimal | None
    currency: str
    unit: str
    extraction_method: GuidanceExtractionMethod
    review_status: str
    validation_notes: str = ""


@dataclass(frozen=True)
class NvdaGuidanceRecord:
    target_fiscal_year: int
    target_fiscal_quarter: str
    target_period_end: date
    guidance_issued_fiscal_year: int
    guidance_issued_fiscal_quarter: str
    guidance_published_at: datetime
    guidance: GuidanceParseResult
    source_url: str
    source_document: str
    source_snapshot: str


def quantize_billion(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


def html_to_text(markup: str) -> str:
    document = html.fromstring(markup)
    text = document.text_content()
    return normalize_text(text)


def normalize_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = text.replace("–", "-").replace("—", "-")
    text = text.replace("•", "\n")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*", "\n", text)
    return text.strip()


def parse_press_release_date(text: str) -> datetime:
    patterns = [
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),\s+(\d{4})\b",
        r"\b(?:Jan\.|Feb\.|Mar\.|Apr\.|May|Jun\.|Jul\.|Aug\.|Sep\.|Sept\.|Oct\.|Nov\.|Dec\.)\s+(\d{1,2}),\s+(\d{4})\b",
    ]
    month_names = {
        "January": 1,
        "February": 2,
        "March": 3,
        "April": 4,
        "May": 5,
        "June": 6,
        "July": 7,
        "August": 8,
        "September": 9,
        "October": 10,
        "November": 11,
        "December": 12,
        "Jan.": 1,
        "Feb.": 2,
        "Mar.": 3,
        "Apr.": 4,
        "Jun.": 6,
        "Jul.": 7,
        "Aug.": 8,
        "Sep.": 9,
        "Sept.": 9,
        "Oct.": 10,
        "Nov.": 11,
        "Dec.": 12,
    }
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        if len(match.groups()) == 3:
            month_text, day_text, year_text = match.groups()
        else:
            day_text, year_text = match.groups()
            month_text = match.group(0).split()[0]
        return datetime(
            int(year_text),
            month_names[month_text],
            int(day_text),
            tzinfo=timezone.utc,
        )
    raise DataUnavailableError("Unable to parse source publication date")


def parse_result_period_from_title(text: str) -> tuple[int, str]:
    patterns = [
        r"Financial Results for (?:the )?(First|Second|Third|Fourth) Quarter(?: Fiscal| and Fiscal) (20\d{2})",
        r"CFO Commentary(?:\s+on)?\s+(?:the\s+)?(First|Second|Third|Fourth) Quarter Fiscal (20\d{2})",
        r"(First|Second|Third|Fourth) Quarter Fiscal (20\d{2}) Results",
    ]
    for raw_pattern in patterns:
        match = re.search(raw_pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        quarter = ORDINAL_TO_QUARTER[match.group(1).lower()]
        return int(match.group(2)), quarter
    raise DataUnavailableError("Unable to parse issuing fiscal period from title")


def parse_target_period_from_outlook(text: str) -> tuple[int, str]:
    pattern = re.compile(
        r"outlook for the (first|second|third|fourth) quarter of fiscal (20\d{2})",
        flags=re.IGNORECASE,
    )
    match = pattern.search(text)
    if not match:
        raise DataUnavailableError("Unable to parse target fiscal period from outlook")
    return int(match.group(2)), ORDINAL_TO_QUARTER[match.group(1).lower()]


def next_nvidia_fiscal_period(fiscal_year: int, fiscal_quarter: str) -> tuple[int, str]:
    if fiscal_quarter not in {"Q1", "Q2", "Q3", "Q4"}:
        raise DataUnavailableError(f"Invalid NVIDIA fiscal quarter: {fiscal_quarter}")
    quarter_number = int(fiscal_quarter[1])
    if quarter_number == 4:
        return fiscal_year + 1, "Q1"
    return fiscal_year, f"Q{quarter_number + 1}"


def target_period_end(fiscal_year: int, fiscal_quarter: str) -> date:
    if fiscal_quarter not in {"Q1", "Q2", "Q3", "Q4"}:
        raise DataUnavailableError(f"Invalid NVIDIA fiscal quarter: {fiscal_quarter}")
    return nvidia_fiscal_quarter_ends(fiscal_year)[int(fiscal_quarter[1]) - 1]


def _parse_number(value: str) -> Decimal:
    return Decimal(value.replace(",", ""))


def _parse_percent(value: str) -> Decimal:
    lowered = value.lower().strip()
    if lowered in NUMBER_WORDS:
        return NUMBER_WORDS[lowered] / Decimal("100")
    return _parse_number(lowered) / Decimal("100")


def _money_to_billions(value: str, unit: str) -> Decimal:
    return _parse_number(value) * MONEY_SCALE_TO_BILLIONS[unit.lower()]


def find_revenue_guidance_sentence(text: str) -> str:
    normalized = normalize_text(text)
    start_match = re.search(r"Revenue is expected to be", normalized, flags=re.IGNORECASE)
    if not start_match:
        raise DataUnavailableError("Unable to locate revenue guidance sentence")
    fragment = normalized[start_match.start() :]
    for index, char in enumerate(fragment):
        if char != ".":
            continue
        previous_char = fragment[index - 1] if index > 0 else ""
        next_char = fragment[index + 1] if index + 1 < len(fragment) else ""
        if previous_char.isdigit() and next_char.isdigit():
            continue
        return fragment[: index + 1].strip()
    return fragment.splitlines()[0].strip()


def parse_revenue_guidance_text(raw_text: str) -> GuidanceParseResult:
    sentence = find_revenue_guidance_sentence(raw_text)

    range_match = re.search(
        r"between\s+\$?([\d,.]+)\s*(billion|billions|million|millions)\s+and\s+\$?([\d,.]+)\s*(billion|billions|million|millions)",
        sentence,
        flags=re.IGNORECASE,
    )
    if range_match:
        low = _money_to_billions(range_match.group(1), range_match.group(2))
        high = _money_to_billions(range_match.group(3), range_match.group(4))
        midpoint = (low + high) / Decimal("2")
        return GuidanceParseResult(
            raw_text=sentence,
            low=quantize_billion(low),
            midpoint=quantize_billion(midpoint),
            high=quantize_billion(high),
            tolerance_pct=None,
            currency="USD",
            unit="billions",
            extraction_method="automatic_range",
            review_status="auto_passed",
        )

    pct_match = re.search(
        r"\$?([\d,.]+)\s*(billion|billions|million|millions),?\s+plus or minus\s+([\d.]+|one|two|three|four|five)\s*(?:%|percent)",
        sentence,
        flags=re.IGNORECASE,
    )
    if pct_match:
        midpoint = _money_to_billions(pct_match.group(1), pct_match.group(2))
        tolerance_pct = _parse_percent(pct_match.group(3))
        low = midpoint * (Decimal("1") - tolerance_pct)
        high = midpoint * (Decimal("1") + tolerance_pct)
        return GuidanceParseResult(
            raw_text=sentence,
            low=quantize_billion(low),
            midpoint=quantize_billion(midpoint),
            high=quantize_billion(high),
            tolerance_pct=tolerance_pct,
            currency="USD",
            unit="billions",
            extraction_method="automatic_point_plus_minus_pct",
            review_status="auto_passed",
        )

    amount_match = re.search(
        r"\$?([\d,.]+)\s*(billion|billions|million|millions),?\s+plus or minus\s+\$?([\d,.]+)\s*(billion|billions|million|millions)",
        sentence,
        flags=re.IGNORECASE,
    )
    if amount_match:
        midpoint = _money_to_billions(amount_match.group(1), amount_match.group(2))
        tolerance = _money_to_billions(amount_match.group(3), amount_match.group(4))
        return GuidanceParseResult(
            raw_text=sentence,
            low=quantize_billion(midpoint - tolerance),
            midpoint=quantize_billion(midpoint),
            high=quantize_billion(midpoint + tolerance),
            tolerance_pct=quantize_billion(tolerance / midpoint),
            currency="USD",
            unit="billions",
            extraction_method="automatic_point_plus_minus_amount",
            review_status="auto_passed",
        )

    return GuidanceParseResult(
        raw_text=sentence,
        low=None,
        midpoint=None,
        high=None,
        tolerance_pct=None,
        currency="USD",
        unit="billions",
        extraction_method="manual_review",
        review_status="needs_review",
        validation_notes="Revenue guidance sentence found but not parsed",
    )


def extract_guidance_from_release(
    *,
    html_text: str,
    source_url: str,
    source_document: str,
    source_snapshot: str,
) -> NvdaGuidanceRecord:
    text = html_to_text(html_text)
    issued_fy, issued_fq = parse_result_period_from_title(text)
    target_fy, target_fq = parse_target_period_from_outlook(text)
    expected_target = next_nvidia_fiscal_period(issued_fy, issued_fq)
    if (target_fy, target_fq) != expected_target:
        raise DataUnavailableError(
            "Outlook target does not match next fiscal quarter: "
            f"issued FY{issued_fy} {issued_fq}, target FY{target_fy} {target_fq}"
        )
    period_end = target_period_end(target_fy, target_fq)
    nvidia_fiscal_period(period_end)
    return NvdaGuidanceRecord(
        target_fiscal_year=target_fy,
        target_fiscal_quarter=target_fq,
        target_period_end=period_end,
        guidance_issued_fiscal_year=issued_fy,
        guidance_issued_fiscal_quarter=issued_fq,
        guidance_published_at=parse_press_release_date(text),
        guidance=parse_revenue_guidance_text(text),
        source_url=source_url,
        source_document=source_document,
        source_snapshot=source_snapshot,
    )


def extract_actual_revenue_from_release_text(text: str) -> Decimal | None:
    normalized = normalize_text(text)
    match = re.search(
        r"reported(?: record)? revenue .*? of \$([\d,.]+)\s*(billion|billions|million|millions)",
        normalized,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None
    return quantize_billion(_money_to_billions(match.group(1), match.group(2)))
