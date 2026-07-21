"""Consensus expectations-gap calculations for current forecasts."""

from __future__ import annotations

from decimal import Decimal, localcontext

from .models import ExpectationsGapClassification, ExpectationsGapResult
from .money import (
    DECIMAL_PRECISION,
    ROUNDING_MODE,
    quantize_amount,
    quantize_percentage,
    to_decimal,
)


def calculate_expectations_gap(
    *,
    reference_forecast: Decimal | None,
    consensus_revenue: Decimal | None,
    near_consensus_relative_threshold: Decimal,
) -> ExpectationsGapResult:
    """Compare a point forecast with consensus using consensus as denominator."""

    if reference_forecast is None:
        return ExpectationsGapResult(
            classification=ExpectationsGapClassification.EVIDENCE_INSUFFICIENT
        )
    forecast = quantize_amount(reference_forecast)
    if consensus_revenue is None:
        return ExpectationsGapResult(
            classification=ExpectationsGapClassification.CONSENSUS_UNAVAILABLE,
            reference_forecast=forecast,
        )

    consensus = quantize_amount(consensus_revenue)
    if consensus <= 0:
        raise ValueError("consensus_revenue must be positive")
    threshold = to_decimal(
        near_consensus_relative_threshold,
        field_name="near_consensus_relative_threshold",
    )
    if threshold < 0:
        raise ValueError("near_consensus_relative_threshold cannot be negative")

    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        context.rounding = ROUNDING_MODE
        amount_gap = forecast - consensus
        percentage_gap = amount_gap / consensus

    if abs(percentage_gap) <= threshold:
        classification = ExpectationsGapClassification.NEAR_CONSENSUS
    elif amount_gap > 0:
        classification = ExpectationsGapClassification.ABOVE_CONSENSUS
    else:
        classification = ExpectationsGapClassification.BELOW_CONSENSUS

    return ExpectationsGapResult(
        classification=classification,
        reference_forecast=forecast,
        consensus_revenue=consensus,
        amount_gap=quantize_amount(amount_gap),
        percentage_gap=quantize_percentage(percentage_gap),
    )

