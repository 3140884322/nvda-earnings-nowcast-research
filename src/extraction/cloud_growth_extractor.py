"""Rule-based cloud growth extraction from official text snippets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class CloudGrowthSignal:
    company: str
    metric_name: str
    growth_rate: Decimal
    growth_basis: str
    comparison_period: str
    exact_source_text: str
    source_document: str
    source_snapshot: str
    published_at: datetime
    data_status: str
    validation_notes: str


COMPANY_PATTERNS = {
    "MSFT": (
        "msft_cloud_growth",
        r"Microsoft Cloud.*?(?:increased|grew|,\s*up|up)\s+(\d+(?:\.\d+)?)%",
    ),
    "GOOGL": (
        "googl_cloud_growth",
        r"Google Cloud.*?(?:increased|grew|,\s*up|up)\s+(\d+(?:\.\d+)?)%",
    ),
    "AMZN": (
        "amzn_aws_growth",
        r"AWS.*?(?:increased|grew|,\s*up|up)\s+(\d+(?:\.\d+)?)%",
    ),
    "META": (
        "meta_growth_proxy",
        r"(?:revenue|infrastructure).*?(?:increased|grew|,\s*up|up)\s+(\d+(?:\.\d+)?)%",
    ),
}


def _basis(sentence: str) -> str:
    lowered = sentence.lower()
    if "constant currency" in lowered or "constant-currency" in lowered:
        return "constant_currency"
    return "reported"


def extract_cloud_growth_signal(
    *,
    company: str,
    text: str,
    source_document: str,
    source_snapshot: str,
    published_at: datetime,
) -> CloudGrowthSignal | None:
    company = company.upper()
    if company not in COMPANY_PATTERNS:
        raise ValueError(f"Unsupported company for cloud growth extraction: {company}")
    metric_name, pattern = COMPANY_PATTERNS[company]
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    sentence_start = max(text.rfind(".", 0, match.start()) + 1, 0)
    sentence_end = text.find(".", match.end())
    if sentence_end == -1:
        sentence_end = len(text)
    sentence = " ".join(text[sentence_start : sentence_end + 1].split())
    return CloudGrowthSignal(
        company=company,
        metric_name=metric_name,
        growth_rate=Decimal(match.group(1)) / Decimal("100"),
        growth_basis=_basis(sentence),
        comparison_period="year_over_year",
        exact_source_text=sentence,
        source_document=source_document,
        source_snapshot=source_snapshot,
        published_at=published_at,
        data_status="parsed",
        validation_notes="Rule extraction from official earnings text; review before aggregation",
    )
