"""Fiscal and calendar period mapping utilities for phase 1."""

from __future__ import annotations

import calendar
from datetime import date, timedelta

from src.data_models import FiscalPeriod


def calendar_quarter(period_end: date) -> FiscalPeriod:
    quarter = ((period_end.month - 1) // 3) + 1
    start_month = 3 * (quarter - 1) + 1
    period_start = date(period_end.year, start_month, 1)
    return FiscalPeriod(
        fiscal_year=period_end.year,
        fiscal_quarter=f"Q{quarter}",
        period_start=period_start,
        period_end=period_end,
    )


def map_fiscal_period(
    period_end: date,
    *,
    fiscal_year_end_month: int,
    fiscal_year_end_day: int,
) -> FiscalPeriod:
    if not 1 <= fiscal_year_end_month <= 12:
        raise ValueError("fiscal_year_end_month must be 1..12")

    fiscal_year = period_end.year
    if (period_end.month, period_end.day) > (fiscal_year_end_month, fiscal_year_end_day):
        fiscal_year += 1

    fiscal_start_month = (fiscal_year_end_month % 12) + 1
    fiscal_month_index = ((period_end.month - fiscal_start_month) % 12) + 1
    fiscal_quarter_number = ((fiscal_month_index - 1) // 3) + 1

    quarter_start_month = ((fiscal_start_month - 1) + (fiscal_quarter_number - 1) * 3) % 12 + 1
    quarter_start_year = period_end.year
    if quarter_start_month > period_end.month:
        quarter_start_year -= 1

    return FiscalPeriod(
        fiscal_year=fiscal_year,
        fiscal_quarter=f"Q{fiscal_quarter_number}",
        period_start=date(quarter_start_year, quarter_start_month, 1),
        period_end=period_end,
    )


def last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    candidate = date(year, month, last_day)
    while candidate.weekday() != weekday:
        candidate -= timedelta(days=1)
    return candidate


def nvidia_fiscal_quarter_ends(fiscal_year: int) -> list[date]:
    calendar_year = fiscal_year - 1
    return [
        last_weekday_of_month(calendar_year, 4, calendar.SUNDAY),
        last_weekday_of_month(calendar_year, 7, calendar.SUNDAY),
        last_weekday_of_month(calendar_year, 10, calendar.SUNDAY),
        last_weekday_of_month(fiscal_year, 1, calendar.SUNDAY),
    ]


def nvidia_fiscal_period(period_end: date) -> FiscalPeriod:
    """Map an exact NVIDIA fiscal quarter end date to its fiscal period.

    This function uses period_end, not only month inference. If the supplied
    date is not one of NVIDIA's expected quarter-end Sundays, it raises instead
    of guessing a fiscal quarter.
    """

    fiscal_year = period_end.year
    if period_end > last_weekday_of_month(period_end.year, 1, calendar.SUNDAY):
        fiscal_year += 1

    quarter_ends = nvidia_fiscal_quarter_ends(fiscal_year)
    previous_end = last_weekday_of_month(fiscal_year - 1, 1, calendar.SUNDAY)
    for index, quarter_end in enumerate(quarter_ends, start=1):
        if period_end == quarter_end:
            return FiscalPeriod(
                fiscal_year=fiscal_year,
                fiscal_quarter=f"Q{index}",
                period_start=previous_end + timedelta(days=1),
                period_end=period_end,
            )
        previous_end = quarter_end

    raise ValueError(
        "NVIDIA fiscal period is unavailable: "
        f"{period_end.isoformat()} is not an expected fiscal quarter end"
    )
