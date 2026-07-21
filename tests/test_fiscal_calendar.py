from datetime import date

import pytest

from src.fiscal_calendar import calendar_quarter, map_fiscal_period, nvidia_fiscal_period


def test_calendar_quarter_mapping():
    period = calendar_quarter(date(2026, 3, 31))

    assert period.fiscal_year == 2026
    assert period.fiscal_quarter == "Q1"
    assert period.period_start == date(2026, 1, 1)
    assert period.period_end == date(2026, 3, 31)


def test_non_calendar_fiscal_year_mapping():
    period = map_fiscal_period(
        date(2025, 9, 30),
        fiscal_year_end_month=6,
        fiscal_year_end_day=30,
    )

    assert period.fiscal_year == 2026
    assert period.fiscal_quarter == "Q1"
    assert period.period_start == date(2025, 7, 1)


def test_nvidia_real_historical_periods_from_exact_period_end():
    cases = [
        (date(2024, 10, 27), 2025, "Q3", date(2024, 7, 29)),
        (date(2025, 1, 26), 2025, "Q4", date(2024, 10, 28)),
        (date(2025, 4, 27), 2026, "Q1", date(2025, 1, 27)),
    ]

    for period_end, fiscal_year, fiscal_quarter, period_start in cases:
        period = nvidia_fiscal_period(period_end)
        assert period.fiscal_year == fiscal_year
        assert period.fiscal_quarter == fiscal_quarter
        assert period.period_start == period_start
        assert period.period_end == period_end


def test_nvidia_unknown_period_end_raises_clear_error():
    with pytest.raises(ValueError, match="not an expected fiscal quarter end"):
        nvidia_fiscal_period(date(2025, 2, 15))

