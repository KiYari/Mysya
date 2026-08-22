from conftest import make_ohlc_df

from mysya.analyzer import TradeLevels, _compute_indicators
from mysya.chart_builder import build_chart, build_forecast_chart, build_revenue_projection_chart
from mysya.forecaster import build_forecast
from mysya.fundamentals import RevenueProjectionPoint

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_build_chart_returns_valid_png(uptrend_df):
    df = _compute_indicators(uptrend_df)
    png_bytes = build_chart(df, "Test Share (D)")

    assert isinstance(png_bytes, bytes)
    assert png_bytes.startswith(PNG_MAGIC)
    assert len(png_bytes) > 1000


def test_build_chart_handles_all_nan_indicator_column():
    # A short history (fewer rows than EMA200's window) leaves ema_200
    # entirely NaN. mplfinance's axis autoscale (np.nanmax) used to crash
    # on that all-NaN column — see the "W" timeframe fix in tbank_client.py.
    df = _compute_indicators(make_ohlc_df(n=150))
    assert df["ema_200"].isna().all()

    png_bytes = build_chart(df, "Short History (W)")

    assert png_bytes.startswith(PNG_MAGIC)


def test_build_chart_renders_with_trade_levels_annotated(uptrend_df):
    df = _compute_indicators(uptrend_df)
    levels = TradeLevels(entry=df["close"].iloc[-1], stop_loss=df["close"].iloc[-1] * 0.95, take_profit=df["close"].iloc[-1] * 1.1, risk_reward=2.0)

    png_bytes = build_chart(df, "Test Share (D)", trade_levels=levels)

    assert png_bytes.startswith(PNG_MAGIC)


def test_build_forecast_chart_returns_valid_png(uptrend_df):
    df = _compute_indicators(uptrend_df)
    forecast = build_forecast(df, horizon_days=7, support=None, resistance=None)

    png_bytes = build_forecast_chart(df, forecast, zoom_bars=30, title="Test Share — прогноз на 7 дн.")

    assert png_bytes.startswith(PNG_MAGIC)
    assert len(png_bytes) > 1000


def test_build_forecast_chart_with_trade_levels_overlay(uptrend_df):
    df = _compute_indicators(uptrend_df)
    forecast = build_forecast(df, horizon_days=30, support=None, resistance=None)
    levels = TradeLevels(entry=df["close"].iloc[-1], stop_loss=df["close"].iloc[-1] * 0.95, take_profit=df["close"].iloc[-1] * 1.1, risk_reward=2.0)

    png_bytes = build_forecast_chart(
        df, forecast, zoom_bars=60, title="Test Share — прогноз на 30 дн.", trade_levels=levels
    )

    assert png_bytes.startswith(PNG_MAGIC)


def test_build_revenue_projection_chart_returns_valid_png():
    points = [
        RevenueProjectionPoint(label="Сейчас (TTM)", value=100_000_000_000.0, is_projected=False),
        RevenueProjectionPoint(label="+1 г.", value=114_000_000_000.0, is_projected=True),
        RevenueProjectionPoint(label="+2 г.", value=130_000_000_000.0, is_projected=True),
        RevenueProjectionPoint(label="+3 г.", value=148_000_000_000.0, is_projected=True),
    ]
    png_bytes = build_revenue_projection_chart(points, "Test Share — проекция выручки", "rub")

    assert png_bytes.startswith(PNG_MAGIC)
    assert len(png_bytes) > 500
