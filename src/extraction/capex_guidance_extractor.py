"""CapEx guidance revision extraction helpers for phase 3A."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class CapexGuidanceRevision:
    company: str
    guidance_period: str
    previous_guidance_low: Decimal | None
    previous_guidance_high: Decimal | None
    new_guidance_low: Decimal | None
    new_guidance_high: Decimal | None
    guidance_revision_pct: Decimal | None
    guidance_direction: str
    published_at: datetime
    exact_source_text: str
    source_document: str
    source_snapshot: str
    review_status: str


MONEY_RANGE_PATTERN = re.compile(
    r"\$?(\d+(?:\.\d+)?)\s*(billion|billions|million|millions)\s*(?:to|-|and)\s*"
    r"\$?(\d+(?:\.\d+)?)\s*(billion|billions|million|millions)",
    flags=re.IGNORECASE,
)


def _to_billions(value: str, unit: str) -> Decimal:
    amount = Decimal(value)
    if unit.lower().startswith("million"):
        return amount / Decimal("1000")
    return amount


def calculate_revision_pct(
    *,
    previous_low: Decimal,
    previous_high: Decimal,
    new_low: Decimal,
    new_high: Decimal,
) -> Decimal:
    previous_mid = (previous_low + previous_high) / Decimal("2")
    new_mid = (new_low + new_high) / Decimal("2")
    if previous_mid == 0:
        raise ValueError("previous guidance midpoint cannot be zero")
    return (new_mid - previous_mid) / previous_mid


def parse_quantitative_capex_guidance_revision(
    *,
    company: str,
    guidance_period: str,
    previous_text: str,
    new_text: str,
    published_at: datetime,
    source_document: str,
    source_snapshot: str,
) -> CapexGuidanceRevision:
    previous_match = MONEY_RANGE_PATTERN.search(previous_text)
    new_match = MONEY_RANGE_PATTERN.search(new_text)
    if not previous_match or not new_match:
        raise ValueError("Unable to parse both previous and new CapEx guidance ranges")

    previous_low = _to_billions(previous_match.group(1), previous_match.group(2))
    previous_high = _to_billions(previous_match.group(3), previous_match.group(4))
    new_low = _to_billions(new_match.group(1), new_match.group(2))
    new_high = _to_billions(new_match.group(3), new_match.group(4))
    revision_pct = calculate_revision_pct(
        previous_low=previous_low,
        previous_high=previous_high,
        new_low=new_low,
        new_high=new_high,
    )
    if revision_pct > 0:
        direction = "raised"
    elif revision_pct < 0:
        direction = "lowered"
    else:
        direction = "unchanged"
    return CapexGuidanceRevision(
        company=company.upper(),
        guidance_period=guidance_period,
        previous_guidance_low=previous_low,
        previous_guidance_high=previous_high,
        new_guidance_low=new_low,
        new_guidance_high=new_high,
        guidance_revision_pct=revision_pct,
        guidance_direction=direction,
        published_at=published_at,
        exact_source_text=" ".join(new_text.split()),
        source_document=source_document,
        source_snapshot=source_snapshot,
        review_status="auto_parsed_quantitative",
    )


def parse_qualitative_capex_guidance_revision(
    *,
    company: str,
    guidance_period: str,
    text: str,
    published_at: datetime,
    source_document: str,
    source_snapshot: str,
) -> CapexGuidanceRevision | None:
    lowered = text.lower()
    if not any(
        phrase in lowered
        for phrase in [
            "capex will be significantly higher",
            "raised our full-year capex outlook",
            "capital expenditures will be higher",
            "infrastructure investment to accelerate",
        ]
    ):
        return None
    direction = "raised" if "higher" in lowered or "raised" in lowered or "accelerate" in lowered else "qualitative"
    return CapexGuidanceRevision(
        company=company.upper(),
        guidance_period=guidance_period,
        previous_guidance_low=None,
        previous_guidance_high=None,
        new_guidance_low=None,
        new_guidance_high=None,
        guidance_revision_pct=None,
        guidance_direction=direction,
        published_at=published_at,
        exact_source_text=" ".join(text.split()),
        source_document=source_document,
        source_snapshot=source_snapshot,
        review_status="qualitative_revision",
    )
