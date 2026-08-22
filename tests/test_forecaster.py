import pandas as pd
import pytest

from mysya.forecaster import MIN_HISTORY_BARS, ForecastError, build_forecast


class TestBuildForecast:
    def test_raises_for_insufficient_history(self, flat_df):
        short_df = flat_df.tail(MIN_HISTORY_BARS - 1)
        with pytest.raises(ForecastError):
            build_forecast(short_df, horizon_days=7, support=None, resistance=None)

    @pytest.mark.parametrize("horizon", [7, 30])
    def test_returns_requested_horizon_length(self, uptrend_df, horizon):
        forecast = build_forecast(uptrend_df, horizon_days=horizon, support=None, resistance=None)
        assert forecast.horizon_days == horizon
        assert len(forecast.dates) == horizon
        assert len(forecast.median) == horizon
        assert len(forecast.lower_80) == horizon
        assert len(forecast.upper_80) == horizon
        assert len(forecast.lower_95) == horizon
        assert len(forecast.upper_95) == horizon

    def test_dates_step_forward_daily_from_last_history_date(self, flat_df):
        forecast = build_forecast(flat_df, horizon_days=7, support=None, resistance=None)
        last_date = flat_df.index[-1]
        assert forecast.dates[0] == last_date + pd.Timedelta(days=1)
        assert forecast.dates[-1] == last_date + pd.Timedelta(days=7)

    def test_95pct_band_is_at_least_as_wide_as_80pct_band(self, flat_df):
        forecast = build_forecast(flat_df, horizon_days=7, support=None, resistance=None)
        for lo95, lo80, hi80, hi95 in zip(
            forecast.lower_95, forecast.lower_80, forecast.upper_80, forecast.upper_95
        ):
            assert lo95 <= lo80
            assert hi95 >= hi80

    def test_resistance_clips_the_median_path_but_not_the_confidence_bands(self, uptrend_df):
        # A tight resistance well below where an uptrend would otherwise
        # project should cap the median, while the bands (uncertainty, not
        # a point prediction) stay unclipped.
        tight_resistance = float(uptrend_df["close"].iloc[-1]) + 0.01
        forecast = build_forecast(uptrend_df, horizon_days=7, support=None, resistance=tight_resistance)
        assert all(m <= tight_resistance + 1e-6 for m in forecast.median)
        assert any(u > tight_resistance for u in forecast.upper_95)

    def test_support_clips_the_median_path(self, downtrend_df):
        tight_support = float(downtrend_df["close"].iloc[-1]) - 0.01
        forecast = build_forecast(downtrend_df, horizon_days=7, support=tight_support, resistance=None)
        assert all(m >= tight_support - 1e-6 for m in forecast.median)
