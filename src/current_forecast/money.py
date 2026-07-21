"""Decimal money rules for current-quarter forecasts."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext, ROUND_HALF_EVEN
from typing import Any


DECIMAL_PRECISION = 28
ROUNDING_MODE = ROUND_HALF_EVEN
AMOUNT_QUANTUM = Decimal("0.000001")
PERCENTAGE_QUANTUM = Decimal("0.00000001")
CANONICAL_CURRENCY = "USD"
CANONICAL_UNIT = "USD_billions"
SUPPORTED_REVENUE_UNITS = frozenset({"USD", "USD_millions", "USD_billions"})


def to_decimal(value: Any, *, field_name: str = "value") -> Decimal:
    """Convert user or dataframe values without inheriting binary-float noise."""

    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite decimal number")
    try:
        converted = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite decimal number") from exc
    if not converted.is_finite():
        raise ValueError(f"{field_name} must be a finite decimal number")
    return converted


def quantize_amount(value: Any) -> Decimal:
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        context.rounding = ROUNDING_MODE
        return to_decimal(value).quantize(AMOUNT_QUANTUM)


def quantize_percentage(value: Any) -> Decimal:
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        context.rounding = ROUNDING_MODE
        return to_decimal(value).quantize(PERCENTAGE_QUANTUM)


def normalize_revenue_to_usd_billions(value: Any, unit: str) -> Decimal:
    """Normalize a revenue amount into Decimal USD billions."""

    if unit not in SUPPORTED_REVENUE_UNITS:
        raise ValueError(f"Unsupported revenue unit: {unit}")
    amount = to_decimal(value, field_name="revenue")
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        context.rounding = ROUNDING_MODE
        if unit == "USD_millions":
            amount /= Decimal("1000")
        elif unit == "USD":
            amount /= Decimal("1000000000")
        return amount.quantize(AMOUNT_QUANTUM)


def canonical_decimal_string(value: Decimal, *, percentage: bool = False) -> str:
    """Serialize Decimal deterministically as a JSON-safe fixed-point string."""

    normalized = quantize_percentage(value) if percentage else quantize_amount(value)
    return format(normalized, "f")

