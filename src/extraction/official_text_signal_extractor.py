"""Deterministic official-text signal extraction for phase 3B."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any


@dataclass(frozen=True)
class ExtractedOfficialSignal:
    company: str
    ticker: str
    signal_category: str
    metric_name: str
    metric_value: Decimal | None
    metric_unit: str
    growth_basis: str
    comparison_basis: str
    source_period: str
    published_at: datetime
    exact_source_text: str
    source_document: str
    source_url: str
    source_snapshot: str
    extraction_method: str
    review_status: str
    confidence: float
    data_status: str
    validation_notes: str
    guidance_period: str = ""
    previous_guidance_low: Decimal | None = None
    previous_guidance_high: Decimal | None = None
    previous_guidance_midpoint: Decimal | None = None
    new_guidance_low: Decimal | None = None
    new_guidance_high: Decimal | None = None
    new_guidance_midpoint: Decimal | None = None
    guidance_revision_pct: Decimal | None = None
    guidance_direction: str = ""
    guidance_type: str = ""
    signal_name: str = ""
    signal_direction: str = ""
    signal_strength: str = ""
    normalized_signal: int | None = None
    matched_phrase: str = ""
    accession_number: str = ""
    metric_definition_version: str = ""
    comparability_status: str = "comparable"
    current_revenue: Decimal | None = None
    prior_year_revenue: Decimal | None = None
    calculation_formula: str = ""


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def sentence_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(".", 0, start), text.rfind("\n", 0, start))
    right_candidates = [pos for pos in [text.find(".", end), text.find("\n", end)] if pos != -1]
    right = min(right_candidates) if right_candidates else len(text)
    return normalize_text(text[left + 1 : right + 1])


def normalized_signal_value(direction: str, strength: str) -> int | None:
    direction = direction.lower()
    strength = strength.lower()
    if direction == "unavailable":
        return None
    if direction == "neutral":
        return 0
    strong = strength == "strong"
    if direction == "positive":
        return 2 if strong else 1
    if direction == "negative":
        return -2 if strong else -1
    raise ValueError(f"Unsupported signal direction/strength: {direction}/{strength}")


def _percent(value: str) -> Decimal:
    return Decimal(value) / Decimal("100")


MSFT_AZURE_PATTERN = re.compile(
    r"Azure and other cloud services revenue\s+(?:grew|increased|was up)\s+"
    r"(?P<reported>\d+(?:\.\d+)?)%[^.]{0,120}?"
    r"(?:(?P<constant>\d+(?:\.\d+)?)%\s+in constant currency|"
    r"in constant currency[^.]{0,40}?(?P<constant_alt>\d+(?:\.\d+)?)%)",
    flags=re.IGNORECASE,
)
MSFT_AZURE_REPORTED_ONLY_PATTERN = re.compile(
    r"Azure and other cloud services revenue\s+(?:grew|increased|was up)\s+"
    r"(?P<reported>\d+(?:\.\d+)?)%",
    flags=re.IGNORECASE,
)
MSFT_AZURE_GROWTH_OF_PATTERN = re.compile(
    r"Azure and other cloud services\s+growth\s+of\s+(?P<reported>\d+(?:\.\d+)?)\s*%",
    flags=re.IGNORECASE,
)
GOOGL_CLOUD_PATTERN = re.compile(
    r"Google Cloud[\s\S]{0,220}?"
    r"(?:increased|grew|up)\s+(?P<growth>\d+(?:\.\d+)?)%",
    flags=re.IGNORECASE,
)
AMZN_AWS_PATTERN = re.compile(
    r"(?:AWS|Amazon Web Services)[^.]{0,80}?(?:sales|revenue)[^.]{0,180}?"
    r"(?:increased|grew|up)\s+(?P<growth>\d+(?:\.\d+)?)\s*%",
    flags=re.IGNORECASE,
)
AMZN_AWS_REVENUE_COMPARISON_PATTERN = re.compile(
    r"(?:AWS|Amazon Web Services)[^.]{0,160}?(?:net sales|sales|revenue)"
    r"[^.]{0,160}?\$?(?P<current>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<current_unit>billion|billions|million|millions)?"
    r"[^.]{0,140}?(?:compared with|compared to|from|versus|vs\.?)"
    r"[^.]{0,80}?\$?(?P<prior>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<prior_unit>billion|billions|million|millions)?",
    flags=re.IGNORECASE,
)
META_INFRASTRUCTURE_PATTERN = re.compile(
    r"(?:AI infrastructure|infrastructure)[^.]{0,160}?"
    r"(?:demand|investment|capacity|compute)[^.]{0,120}?",
    flags=re.IGNORECASE,
)


def _decimal_number(value: str) -> Decimal:
    return Decimal(value.replace(",", ""))


def _revenue_to_millions(value: str, unit: str | None) -> Decimal:
    amount = _decimal_number(value)
    if unit and unit.lower().startswith("billion"):
        return amount * Decimal("1000")
    return amount


def _ratio_to_decimal(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def _signal(
    *,
    company: str,
    ticker: str,
    signal_category: str,
    metric_name: str,
    metric_value: Decimal | None,
    metric_unit: str,
    growth_basis: str,
    comparison_basis: str,
    source_period: str,
    published_at: datetime,
    exact_source_text: str,
    source_document: str,
    source_url: str,
    source_snapshot: str,
    extraction_method: str,
    review_status: str,
    confidence: float,
    data_status: str,
    validation_notes: str,
    **extra: Any,
) -> ExtractedOfficialSignal:
    return ExtractedOfficialSignal(
        company=company,
        ticker=ticker.upper(),
        signal_category=signal_category,
        metric_name=metric_name,
        metric_value=metric_value,
        metric_unit=metric_unit,
        growth_basis=growth_basis,
        comparison_basis=comparison_basis,
        source_period=source_period,
        published_at=published_at,
        exact_source_text=normalize_text(exact_source_text),
        source_document=source_document,
        source_url=source_url,
        source_snapshot=source_snapshot,
        extraction_method=extraction_method,
        review_status=review_status,
        confidence=confidence,
        data_status=data_status,
        validation_notes=validation_notes,
        **extra,
    )


def extract_cloud_growth_signals(
    *,
    company: str,
    ticker: str,
    text: str,
    source_period: str,
    published_at: datetime,
    source_document: str,
    source_url: str,
    source_snapshot: str,
    accession_number: str = "",
) -> list[ExtractedOfficialSignal]:
    signals: list[ExtractedOfficialSignal] = []
    ticker = ticker.upper()

    if ticker == "MSFT":
        match = MSFT_AZURE_PATTERN.search(text)
        if match:
            exact = sentence_around(text, match.start(), match.end())
            signals.append(
                _signal(
                    company=company,
                    ticker=ticker,
                    signal_category="cloud_growth",
                    metric_name="azure_and_other_cloud_services_growth",
                    metric_value=_percent(match.group("reported")),
                    metric_unit="growth_rate_decimal",
                    growth_basis="reported",
                    comparison_basis="yoy",
                    source_period=source_period,
                    published_at=published_at,
                    exact_source_text=exact,
                    source_document=source_document,
                    source_url=source_url,
                    source_snapshot=source_snapshot,
                    extraction_method="regex_official_text",
                    review_status="auto_parsed",
                    confidence=0.95,
                    data_status="validated",
                    validation_notes="Reported Azure growth parsed separately from constant-currency growth",
                    accession_number=accession_number,
                    metric_definition_version="azure_and_other_cloud_services_reported_v1",
                    comparability_status="comparable",
                )
            )
            constant = match.group("constant") or match.group("constant_alt")
            signals.append(
                _signal(
                    company=company,
                    ticker=ticker,
                    signal_category="cloud_growth",
                    metric_name="azure_and_other_cloud_services_growth",
                    metric_value=_percent(constant),
                    metric_unit="growth_rate_decimal",
                    growth_basis="constant_currency",
                    comparison_basis="yoy",
                    source_period=source_period,
                    published_at=published_at,
                    exact_source_text=exact,
                    source_document=source_document,
                    source_url=source_url,
                    source_snapshot=source_snapshot,
                    extraction_method="regex_official_text",
                    review_status="auto_parsed",
                    confidence=0.95,
                    data_status="validated",
                    validation_notes="Constant-currency Azure growth parsed separately from reported growth",
                    accession_number=accession_number,
                    metric_definition_version="azure_and_other_cloud_services_constant_currency_v1",
                    comparability_status="comparable",
                )
            )
        else:
            reported_only = MSFT_AZURE_REPORTED_ONLY_PATTERN.search(text) or MSFT_AZURE_GROWTH_OF_PATTERN.search(text)
            if reported_only:
                exact = sentence_around(text, reported_only.start(), reported_only.end())
                if "constant currency" not in exact.lower():
                    signals.append(
                        _signal(
                            company=company,
                            ticker=ticker,
                            signal_category="cloud_growth",
                            metric_name="azure_and_other_cloud_services_growth",
                            metric_value=_percent(reported_only.group("reported")),
                            metric_unit="growth_rate_decimal",
                            growth_basis="reported",
                            comparison_basis="yoy",
                            source_period=source_period,
                            published_at=published_at,
                            exact_source_text=exact,
                            source_document=source_document,
                            source_url=source_url,
                            source_snapshot=source_snapshot,
                            extraction_method="regex_official_text",
                            review_status="auto_parsed",
                            confidence=0.9,
                            data_status="validated",
                            validation_notes="Only reported Azure growth found in official text",
                            accession_number=accession_number,
                            metric_definition_version="azure_and_other_cloud_services_reported_v1",
                            comparability_status="comparable",
                        )
                    )
        return signals

    if ticker == "GOOGL":
        match = GOOGL_CLOUD_PATTERN.search(text)
        if match:
            exact = sentence_around(text, match.start(), match.end())
            signals.append(
                _signal(
                    company=company,
                    ticker=ticker,
                    signal_category="cloud_growth",
                    metric_name="google_cloud_growth",
                    metric_value=_percent(match.group("growth")),
                    metric_unit="growth_rate_decimal",
                    growth_basis="reported",
                    comparison_basis="yoy",
                    source_period=source_period,
                    published_at=published_at,
                    exact_source_text=exact,
                    source_document=source_document,
                    source_url=source_url,
                    source_snapshot=source_snapshot,
                    extraction_method="regex_official_text",
                    review_status="auto_parsed",
                    confidence=0.9,
                    data_status="validated",
                    validation_notes="Google Cloud YoY growth parsed from official text",
                    accession_number=accession_number,
                    metric_definition_version="google_cloud_reported_yoy_v1",
                    comparability_status="comparable",
                )
            )
        return signals

    if ticker == "AMZN":
        match = AMZN_AWS_PATTERN.search(text)
        if match:
            exact = sentence_around(text, match.start(), match.end())
            signals.append(
                _signal(
                    company=company,
                    ticker=ticker,
                    signal_category="cloud_growth",
                    metric_name="aws_growth",
                    metric_value=_percent(match.group("growth")),
                    metric_unit="growth_rate_decimal",
                    growth_basis="reported",
                    comparison_basis="yoy",
                    source_period=source_period,
                    published_at=published_at,
                    exact_source_text=exact,
                    source_document=source_document,
                    source_url=source_url,
                    source_snapshot=source_snapshot,
                    extraction_method="regex_official_text",
                    review_status="auto_parsed",
                    confidence=0.9,
                    data_status="validated",
                    validation_notes="AWS YoY growth parsed from official text",
                    accession_number=accession_number,
                    metric_definition_version="aws_reported_yoy_v1",
                    comparability_status="comparable",
                )
            )
        else:
            revenue_match = AMZN_AWS_REVENUE_COMPARISON_PATTERN.search(text)
            if revenue_match:
                current = _revenue_to_millions(
                    revenue_match.group("current"),
                    revenue_match.group("current_unit"),
                )
                prior = _revenue_to_millions(
                    revenue_match.group("prior"),
                    revenue_match.group("prior_unit"),
                )
                if prior > 0:
                    growth = _ratio_to_decimal((current - prior) / prior)
                    exact = sentence_around(text, revenue_match.start(), revenue_match.end())
                    signals.append(
                        _signal(
                            company=company,
                            ticker=ticker,
                            signal_category="cloud_growth",
                            metric_name="aws_growth",
                            metric_value=growth,
                            metric_unit="growth_rate_decimal",
                            growth_basis="reported",
                            comparison_basis="yoy",
                            source_period=source_period,
                            published_at=published_at,
                            exact_source_text=exact,
                            source_document=source_document,
                            source_url=source_url,
                            source_snapshot=source_snapshot,
                            extraction_method="calculated_from_official_revenue",
                            review_status="auto_calculated",
                            confidence=0.85,
                            data_status="validated",
                            validation_notes="AWS YoY growth calculated from official current and prior-year AWS revenue values",
                            accession_number=accession_number,
                            metric_definition_version="aws_reported_yoy_calculated_from_official_revenue_v1",
                            comparability_status="comparable",
                            current_revenue=current,
                            prior_year_revenue=prior,
                            calculation_formula="(current_revenue - prior_year_revenue) / prior_year_revenue",
                        )
                    )
        return signals

    if ticker == "META":
        match = META_INFRASTRUCTURE_PATTERN.search(text)
        if match:
            exact = sentence_around(text, match.start(), match.end())
            signals.append(
                _signal(
                    company=company,
                    ticker=ticker,
                    signal_category="meta_proxy",
                    metric_name="meta_infrastructure_demand_proxy",
                    metric_value=None,
                    metric_unit="qualitative",
                    growth_basis="not_applicable",
                    comparison_basis="qualitative",
                    source_period=source_period,
                    published_at=published_at,
                    exact_source_text=exact,
                    source_document=source_document,
                    source_url=source_url,
                    source_snapshot=source_snapshot,
                    extraction_method="keyword_official_text",
                    review_status="manual_review",
                    confidence=0.55,
                    data_status="review",
                    validation_notes="Meta does not have cloud growth; infrastructure proxy requires review",
                    accession_number=accession_number,
                    metric_definition_version="meta_infrastructure_proxy_v1",
                    comparability_status="not_cloud_growth",
                )
            )
        return signals

    return signals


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


def _midpoint(low: Decimal | None, high: Decimal | None) -> Decimal | None:
    if low is None or high is None:
        return None
    return (low + high) / Decimal("2")


def extract_capex_guidance_revision_signal(
    *,
    company: str,
    ticker: str,
    guidance_period: str,
    new_text: str,
    published_at: datetime,
    source_period: str,
    source_document: str,
    source_url: str,
    source_snapshot: str,
    previous_text: str | None = None,
) -> ExtractedOfficialSignal:
    previous_low = previous_high = previous_mid = None
    new_low = new_high = new_mid = None
    revision_pct = None
    guidance_type = "unavailable"
    direction = "unavailable"
    data_status = "unavailable"
    review_status = "unavailable"
    confidence = 0.0
    notes = "No usable CapEx guidance text found"

    new_match = MONEY_RANGE_PATTERN.search(new_text)
    previous_match = MONEY_RANGE_PATTERN.search(previous_text or "")
    lowered = new_text.lower()

    if new_match:
        new_low = _to_billions(new_match.group(1), new_match.group(2))
        new_high = _to_billions(new_match.group(3), new_match.group(4))
        new_mid = _midpoint(new_low, new_high)
        guidance_type = "quantitative_range"
        data_status = "validated"
        review_status = "auto_parsed"
        confidence = 0.9
        notes = "New quantitative CapEx range parsed from official text"
        if previous_match:
            previous_low = _to_billions(previous_match.group(1), previous_match.group(2))
            previous_high = _to_billions(previous_match.group(3), previous_match.group(4))
            previous_mid = _midpoint(previous_low, previous_high)
            if previous_mid == 0:
                raise ValueError("previous guidance midpoint cannot be zero")
            revision_pct = (new_mid - previous_mid) / previous_mid
            if revision_pct > 0:
                direction = "raised"
            elif revision_pct < 0:
                direction = "lowered"
            else:
                direction = "unchanged"
            notes = "New and previous quantitative CapEx ranges parsed; pct uses midpoint change"
        else:
            direction = "unavailable"
            notes = "New quantitative CapEx range parsed; previous comparable range unavailable"
    elif any(
        phrase in lowered
        for phrase in [
            "significantly higher",
            "capital expenditures will be higher",
            "capex will be higher",
            "raised our",
            "accelerate",
        ]
    ):
        guidance_type = "qualitative_revision"
        direction = "raised"
        data_status = "validated"
        review_status = "auto_parsed_qualitative"
        confidence = 0.75
        notes = "Qualitative CapEx revision parsed; no precise percentage is inferred"
    elif any(phrase in lowered for phrase in ["remain unchanged", "no change", "unchanged"]):
        guidance_type = "no_change"
        direction = "unchanged"
        data_status = "validated"
        review_status = "auto_parsed_qualitative"
        confidence = 0.75
        notes = "Qualitative no-change CapEx guidance parsed"
    elif "capex" in lowered or "capital expenditure" in lowered:
        guidance_type = "qualitative_revision"
        direction = "unavailable"
        data_status = "review"
        review_status = "manual_review"
        confidence = 0.4
        notes = "CapEx wording is present but direction or amount is ambiguous"

    return _signal(
        company=company,
        ticker=ticker,
        signal_category="capex_guidance_revision",
        metric_name="capex_guidance_revision",
        metric_value=revision_pct,
        metric_unit="revision_pct_decimal" if revision_pct is not None else "not_applicable",
        growth_basis="not_applicable",
        comparison_basis="annual_guidance",
        source_period=source_period,
        published_at=published_at,
        exact_source_text=new_text,
        source_document=source_document,
        source_url=source_url,
        source_snapshot=source_snapshot,
        extraction_method="regex_official_text",
        review_status=review_status,
        confidence=confidence,
        data_status=data_status,
        validation_notes=notes,
        guidance_period=guidance_period,
        previous_guidance_low=previous_low,
        previous_guidance_high=previous_high,
        previous_guidance_midpoint=previous_mid,
        new_guidance_low=new_low,
        new_guidance_high=new_high,
        new_guidance_midpoint=new_mid,
        guidance_revision_pct=revision_pct,
        guidance_direction=direction,
        guidance_type=guidance_type,
    )


TEXT_SIGNAL_RULES = [
    (
        "ai_demand_signal",
        re.compile(r"(AI demand|demand for AI)[^.]{0,120}?(strong|accelerat|robust)", re.I),
        "positive",
        "strong",
    ),
    (
        "supply_constraint_signal",
        re.compile(r"(demand exceeds supply|supply remains constrained|supply constraints)", re.I),
        "positive",
        "strong",
    ),
    (
        "capex_acceleration_signal",
        re.compile(r"(capital expenditures|capex|infrastructure investment)[^.]{0,120}?(accelerat|higher|increase)", re.I),
        "positive",
        "moderate",
    ),
    (
        "datacenter_buildout_signal",
        re.compile(r"(data center|datacenter)[^.]{0,120}?(buildout|capacity|construction|expansion)", re.I),
        "positive",
        "moderate",
    ),
    (
        "deployment_delay_signal",
        re.compile(r"(deployment delay|delays in deployment|capacity ramp[^.]{0,80}?delay)", re.I),
        "negative",
        "moderate",
    ),
    (
        "product_transition_signal",
        re.compile(r"(product transition|transition to [^.]{0,60}?platform|ramp[^.]{0,60}?new product)", re.I),
        "negative",
        "weak",
    ),
    (
        "monetization_signal",
        re.compile(r"(monetization|monetize)[^.]{0,120}?(improv|increase|strong)", re.I),
        "positive",
        "moderate",
    ),
]


AMBIGUOUS_SIGNAL_PATTERN = re.compile(
    r"(could|may|might|uncertain|too early to tell)[^.]{0,120}?"
    r"(AI demand|supply|capex|capital expenditures|data center|datacenter)",
    flags=re.IGNORECASE,
)


def extract_transparent_text_signals(
    *,
    company: str,
    ticker: str,
    text: str,
    source_period: str,
    published_at: datetime,
    source_document: str,
    source_url: str,
    source_snapshot: str,
    accession_number: str = "",
) -> list[ExtractedOfficialSignal]:
    signals: list[ExtractedOfficialSignal] = []
    seen: set[tuple[str, str]] = set()

    for signal_name, pattern, direction, strength in TEXT_SIGNAL_RULES:
        for match in pattern.finditer(text):
            exact = sentence_around(text, match.start(), match.end())
            lowered_exact = exact.lower()
            if "forward-looking statements" in lowered_exact or lowered_exact.startswith(
                "certain statements in this press release"
            ):
                continue
            key = (signal_name, exact.lower())
            if key in seen:
                continue
            seen.add(key)
            signals.append(
                _signal(
                    company=company,
                    ticker=ticker,
                    signal_category="transparent_text_signal",
                    metric_name=signal_name,
                    metric_value=Decimal(normalized_signal_value(direction, strength)),
                    metric_unit="normalized_signal",
                    growth_basis="not_applicable",
                    comparison_basis="qualitative",
                    source_period=source_period,
                    published_at=published_at,
                    exact_source_text=exact,
                    source_document=source_document,
                    source_url=source_url,
                    source_snapshot=source_snapshot,
                    extraction_method="keyword_official_text",
                    review_status="auto_parsed",
                    confidence=0.75,
                    data_status="validated",
                    validation_notes="Deterministic phrase rule matched official text",
                    signal_name=signal_name,
                    signal_direction=direction,
                    signal_strength=strength,
                    normalized_signal=normalized_signal_value(direction, strength),
                    matched_phrase=normalize_text(match.group(0)),
                    accession_number=accession_number,
                    metric_definition_version=f"{signal_name}_v1",
                    comparability_status="comparable",
                )
            )

    for match in AMBIGUOUS_SIGNAL_PATTERN.finditer(text):
        exact = sentence_around(text, match.start(), match.end())
        key = ("ambiguous_text_signal", exact.lower())
        if key in seen:
            continue
        seen.add(key)
        signals.append(
            _signal(
                company=company,
                ticker=ticker,
                signal_category="transparent_text_signal",
                metric_name="ambiguous_text_signal",
                metric_value=None,
                metric_unit="not_applicable",
                growth_basis="not_applicable",
                comparison_basis="qualitative",
                source_period=source_period,
                published_at=published_at,
                exact_source_text=exact,
                source_document=source_document,
                source_url=source_url,
                source_snapshot=source_snapshot,
                extraction_method="keyword_official_text",
                review_status="manual_review",
                confidence=0.35,
                data_status="review",
                validation_notes="Ambiguous wording requires manual review; no normalized signal assigned",
                signal_name="ambiguous_text_signal",
                signal_direction="unavailable",
                signal_strength="weak",
                normalized_signal=None,
                matched_phrase=normalize_text(match.group(0)),
                accession_number=accession_number,
                metric_definition_version="ambiguous_text_signal_v1",
                comparability_status="review_required",
            )
        )

    return signals


def extract_official_text_signals(
    *,
    company: str,
    ticker: str,
    text: str,
    source_period: str,
    published_at: datetime,
    source_document: str,
    source_url: str,
    source_snapshot: str,
    accession_number: str = "",
) -> list[ExtractedOfficialSignal]:
    return [
        *extract_cloud_growth_signals(
            company=company,
            ticker=ticker,
            text=text,
            source_period=source_period,
            published_at=published_at,
            source_document=source_document,
            source_url=source_url,
            source_snapshot=source_snapshot,
            accession_number=accession_number,
        ),
        *extract_transparent_text_signals(
            company=company,
            ticker=ticker,
            text=text,
            source_period=source_period,
            published_at=published_at,
            source_document=source_document,
            source_url=source_url,
            source_snapshot=source_snapshot,
            accession_number=accession_number,
        ),
    ]
