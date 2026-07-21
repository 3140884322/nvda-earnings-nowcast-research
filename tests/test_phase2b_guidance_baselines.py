from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd
import pytest

from src.backtesting import baseline_backtest
from src.backtesting.baseline_backtest import (
    build_baseline_predictions,
    evaluate_baselines,
    prepare_guidance_actuals,
)
from src.backtesting.metrics import compute_forecast_metrics
from src.models.guidance_baseline import add_guidance_midpoint_baseline
from src.models.historical_guidance_beat_baseline import (
    AVAILABLE_STATUS,
    INSUFFICIENT_HISTORY_STATUS,
)


DATASET_PATH = Path("data/processed/nvda_guidance_actuals.csv")


def _row(
    *,
    fy: int,
    fq: str,
    end: str,
    guidance_date: str,
    actual_ir_date: str,
    actual_sec_date: str,
    midpoint: float,
    high: float,
    actual: float,
    status: str = "validated",
) -> dict[str, object]:
    return {
        "target_fiscal_year": fy,
        "target_fiscal_quarter": fq,
        "target_period_end": end,
        "guidance_published_at": f"{guidance_date}T00:00:00+00:00",
        "guidance_midpoint": midpoint,
        "guidance_high": high,
        "actual_revenue": actual,
        "actual_ir_published_at": f"{actual_ir_date}T00:00:00+00:00",
        "actual_sec_filed_at": f"{actual_sec_date}T00:00:00+00:00",
        "actual_available_at": f"{actual_ir_date}T00:00:00+00:00",
        "actual_available_source": "nvidia_ir",
        "beat_guidance_midpoint": actual > midpoint,
        "beat_guidance_high": actual > high,
        "data_status": status,
    }


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _row(
                fy=2024,
                fq="Q2",
                end="2023-07-30",
                guidance_date="2023-05-24",
                actual_ir_date="2023-08-23",
                actual_sec_date="2023-08-28",
                midpoint=100.0,
                high=102.0,
                actual=110.0,
            ),
            _row(
                fy=2024,
                fq="Q3",
                end="2023-10-29",
                guidance_date="2023-08-23",
                actual_ir_date="2023-11-21",
                actual_sec_date="2023-11-27",
                midpoint=100.0,
                high=102.0,
                actual=120.0,
            ),
            _row(
                fy=2024,
                fq="Q4",
                end="2024-01-28",
                guidance_date="2023-11-21",
                actual_ir_date="2024-02-21",
                actual_sec_date="2024-02-21",
                midpoint=100.0,
                high=102.0,
                actual=130.0,
            ),
            _row(
                fy=2025,
                fq="Q1",
                end="2024-04-28",
                guidance_date="2024-02-21",
                actual_ir_date="2024-05-22",
                actual_sec_date="2024-05-29",
                midpoint=100.0,
                high=102.0,
                actual=140.0,
            ),
            _row(
                fy=2025,
                fq="Q2",
                end="2024-07-28",
                guidance_date="2024-05-22",
                actual_ir_date="2024-08-28",
                actual_sec_date="2024-08-28",
                midpoint=100.0,
                high=102.0,
                actual=150.0,
            ),
        ]
    )


def test_midpoint_forecast_strictly_equals_guidance_midpoint():
    df = _sample_df()

    predictions = add_guidance_midpoint_baseline(df)

    assert predictions["midpoint_forecast"].equals(predictions["guidance_midpoint"])


def test_historical_beat_uses_only_previously_published_quarters():
    predictions = build_baseline_predictions(_sample_df(), min_history_quarters=2)
    fy2025_q2 = predictions.loc[
        (predictions["target_fiscal_year"] == 2025)
        & (predictions["target_fiscal_quarter"] == "Q2")
    ].iloc[0]

    assert fy2025_q2["history_quarters_used"] == 4
    assert fy2025_q2["historical_beat_pct_used"] == pytest.approx((0.10 + 0.20 + 0.30 + 0.40) / 4)


def test_min_history_quarters_controls_first_available_prediction():
    predictions = build_baseline_predictions(_sample_df(), min_history_quarters=3)

    assert predictions.loc[2, "historical_beat_status"] == INSUFFICIENT_HISTORY_STATUS
    assert predictions.loc[3, "historical_beat_status"] == AVAILABLE_STATUS


def test_insufficient_history_does_not_emit_historical_forecast():
    predictions = build_baseline_predictions(_sample_df(), min_history_quarters=3)
    first_row = predictions.iloc[0]

    assert first_row["historical_beat_status"] == INSUFFICIENT_HISTORY_STATUS
    assert pd.isna(first_row["historical_beat_forecast"])


def test_modifying_future_actual_does_not_change_past_prediction():
    base = _sample_df()
    original = build_baseline_predictions(base, min_history_quarters=2)
    changed = base.copy()
    changed.loc[4, "actual_revenue"] = 1000.0
    changed.loc[4, "beat_guidance_midpoint"] = True
    changed.loc[4, "beat_guidance_high"] = True
    mutated = build_baseline_predictions(changed, min_history_quarters=2)

    cols = ["historical_beat_forecast", "historical_beat_pct_used", "history_quarters_used"]
    pd.testing.assert_frame_equal(original.loc[:3, cols], mutated.loc[:3, cols])


def test_deleting_future_quarters_does_not_change_existing_predictions():
    full = build_baseline_predictions(_sample_df(), min_history_quarters=2)
    truncated = build_baseline_predictions(_sample_df().iloc[:4].copy(), min_history_quarters=2)

    cols = ["historical_beat_forecast", "historical_beat_pct_used", "history_quarters_used"]
    pd.testing.assert_frame_equal(full.loc[:3, cols], truncated.loc[:3, cols])


def test_target_quarter_actual_is_not_in_its_own_history_average():
    df = _sample_df()
    df.loc[4, "actual_revenue"] = 1000.0
    df.loc[4, "beat_guidance_midpoint"] = True
    df.loc[4, "beat_guidance_high"] = True

    predictions = build_baseline_predictions(df, min_history_quarters=2)

    assert predictions.loc[4, "historical_beat_pct_used"] == pytest.approx((0.10 + 0.20 + 0.30 + 0.40) / 4)
    assert predictions.loc[4, "historical_beat_pct_used"] != pytest.approx(9.0)


def test_same_day_ir_actual_is_available_for_next_quarter_guidance():
    predictions = build_baseline_predictions(_sample_df(), min_history_quarters=1)

    assert predictions.loc[1, "forecast_as_of_date"] == "2023-08-23T00:00:00+00:00"
    assert predictions.loc[1, "history_quarters_used"] == 1
    assert predictions.loc[1, "historical_beat_pct_used"] == pytest.approx(0.10)


def test_future_actual_available_date_does_not_enter_history():
    df = _sample_df()
    df.loc[1, "actual_ir_published_at"] = "2024-12-01T00:00:00+00:00"
    df.loc[1, "actual_available_at"] = "2024-12-01T00:00:00+00:00"

    predictions = build_baseline_predictions(df, min_history_quarters=1)

    assert predictions.loc[2, "forecast_as_of_date"] == "2023-11-21T00:00:00+00:00"
    assert predictions.loc[2, "history_quarters_used"] == 1
    assert predictions.loc[2, "historical_beat_pct_used"] == pytest.approx(0.10)


def test_cross_fiscal_year_order_is_sorted_by_target_period_end():
    shuffled = _sample_df().iloc[[3, 0, 4, 2, 1]].copy()

    prepared = prepare_guidance_actuals(shuffled)

    assert prepared["target_fiscal_quarter"].tolist() == ["Q2", "Q3", "Q4", "Q1", "Q2"]
    assert prepared["target_fiscal_year"].tolist() == [2024, 2024, 2024, 2025, 2025]


def test_metrics_mae_mape_rmse_and_bias_are_correct():
    metrics = compute_forecast_metrics(actual=[100.0, 200.0], forecast=[90.0, 220.0])

    assert metrics["mae"] == pytest.approx(15.0)
    assert metrics["mape"] == pytest.approx(0.10)
    assert metrics["rmse"] == pytest.approx((250.0) ** 0.5)
    assert metrics["mean_error_bias"] == pytest.approx(5.0)


def test_mape_zero_or_missing_actual_raises_clear_error():
    with pytest.raises(ValueError, match="MAPE is undefined"):
        compute_forecast_metrics(actual=[0.0, 100.0], forecast=[1.0, 100.0])

    with pytest.raises(ValueError, match="actual contains missing values"):
        compute_forecast_metrics(actual=[None, 100.0], forecast=[1.0, 100.0])


def test_fair_comparison_uses_same_historical_available_subset():
    predictions = build_baseline_predictions(_sample_df(), min_history_quarters=3)
    evaluation = evaluate_baselines(predictions)

    assert evaluation["historical_available_quarters"] == 2
    assert evaluation["midpoint_comparable"]["count"] == 2
    assert evaluation["historical_beat"]["count"] == 2


def test_probability_baselines_use_only_history_available_before_forecast():
    df = _sample_df()
    df.loc[0, "beat_guidance_high"] = True
    df.loc[1, "beat_guidance_high"] = False
    df.loc[2, "beat_guidance_high"] = True
    df.loc[3, "beat_guidance_high"] = False

    predictions = build_baseline_predictions(df, min_history_quarters=2)

    assert predictions.loc[4, "history_quarters_used"] == 4
    assert predictions.loc[4, "empirical_probability_above_high"] == pytest.approx(2 / 4)


def test_missing_or_conflict_data_does_not_silently_enter_calculation():
    df = _sample_df()
    df.loc[2, "data_status"] = "conflict"

    with pytest.raises(ValueError, match="Only validated rows"):
        build_baseline_predictions(df)


def test_each_target_fiscal_quarter_must_be_unique():
    df = pd.concat([_sample_df(), _sample_df().head(1)], ignore_index=True)

    with pytest.raises(ValueError, match="unique"):
        build_baseline_predictions(df)


def test_default_pytest_does_not_require_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("network should not be used in default pytest")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    source = pd.read_csv(DATASET_PATH)
    predictions = build_baseline_predictions(source, min_history_quarters=3)
    evaluation = evaluate_baselines(predictions)

    assert len(predictions) == len(source)
    assert evaluation["historical_available_quarters"] == int(
        (predictions["historical_beat_status"] == "available").sum()
    )


def test_baseline_backtest_does_not_use_random_train_test_split():
    source = inspect.getsource(baseline_backtest)

    assert "train_test_split" not in source
    assert ".sample(" not in source
    assert "random_state" not in source
