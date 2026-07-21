"""Research-only data sufficiency rules for current forecasts."""

from __future__ import annotations

from dataclasses import dataclass

from .models import EvidenceStrength


EVIDENCE_STRENGTH_DISCLAIMER = (
    "This is a data-sufficiency indicator, not a probability that the forecast "
    "will be correct."
)


@dataclass(frozen=True)
class EvidenceStrengthThresholds:
    high_min_history: int = 20
    medium_min_history: int = 12
    low_min_history: int = 8

    def __post_init__(self) -> None:
        if not (
            self.high_min_history
            > self.medium_min_history
            > self.low_min_history
            > 0
        ):
            raise ValueError(
                "Evidence thresholds must be positive and strictly descending"
            )


def determine_evidence_strength(
    *,
    history_count: int,
    as_of_valid: bool,
    required_data_complete: bool,
    thresholds: EvidenceStrengthThresholds,
) -> EvidenceStrength:
    """Classify data sufficiency; this is deliberately not a probability."""

    if history_count < 0:
        raise ValueError("history_count cannot be negative")
    if not as_of_valid or not required_data_complete:
        return EvidenceStrength.INSUFFICIENT
    if history_count >= thresholds.high_min_history:
        return EvidenceStrength.HIGH
    if history_count >= thresholds.medium_min_history:
        return EvidenceStrength.MEDIUM
    if history_count >= thresholds.low_min_history:
        return EvidenceStrength.LOW
    return EvidenceStrength.INSUFFICIENT

