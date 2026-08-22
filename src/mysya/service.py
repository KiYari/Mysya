"""Shared analysis pipeline used by both the Telegram bot and the web UI."""

import asyncio

import pandas as pd
from t_tech.invest.exceptions import AioRequestError

from .analyzer import AnalysisResult, analyze_instrument
from .chart_builder import build_chart, build_forecast_chart
from .config import Settings
from .forecaster import Forecast, build_forecast
from .tbank_client import InstrumentNotFoundError, NoTradingDataError, TBankClient

TIMEFRAMES = {"D", "W", "1H"}


class AnalysisError(Exception):
    """User-facing analysis failure with a ready-to-display message."""


def normalize_timeframe(raw: str) -> str:
    timeframe_raw = raw.upper()
    if timeframe_raw not in TIMEFRAMES:
        raise AnalysisError("Таймфрейм должен быть D, W или 1h.")
    return "1h" if timeframe_raw == "1H" else timeframe_raw


async def run_analysis(
    settings: Settings, ticker: str, timeframe: str
) -> tuple[AnalysisResult, bytes, pd.DataFrame | None]:
    """Fetch data for `ticker`, analyze it, and render its chart.

    Raises `AnalysisError` with a Russian, user-facing message on any
    recoverable failure (unknown ticker, no trading data, API timeout/error).

    The third return value is IMOEX candles for the scenario engine's
    intermarket filter — only fetched for shares (index membership is
    meaningless for bonds), and `None` if unavailable; a benchmark hiccup
    must never fail the main analysis.
    """
    ticker = ticker.strip().upper()
    if not ticker:
        raise AnalysisError("Укажите тикер, например SBER.")

    try:
        async with TBankClient(settings.tbank_token) as client:
            instrument = await client.find_instrument(ticker)
            df = await client.get_candles_df(instrument.figi, timeframe, display=instrument.ticker)

            bond_coupons = None
            if instrument.instrument_type == "bond":
                bond_coupons = await client.get_bond_coupons(instrument.figi)

            benchmark_df = None
            if instrument.instrument_type == "share":
                benchmark_df = await client.get_benchmark_df(timeframe)

        result = analyze_instrument(df, instrument, timeframe, bond_coupons)
        chart_bytes = await asyncio.to_thread(
            build_chart, result.df, f"{instrument.name} ({timeframe})", result.trade_levels
        )
    except (InstrumentNotFoundError, NoTradingDataError) as exc:
        raise AnalysisError(str(exc)) from exc
    except asyncio.TimeoutError as exc:
        raise AnalysisError("T-Bank API не отвечает, попробуйте позже.") from exc
    except AioRequestError as exc:
        raise AnalysisError("Ошибка T-Bank API. Проверьте токен или попробуйте позже.") from exc
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc

    return result, chart_bytes, benchmark_df


FORECAST_ZOOM_BARS = {7: 30, 30: 60}


async def run_forecast(settings: Settings, ticker: str, horizon_days: int) -> tuple[Forecast, bytes]:
    """Fetch fresh Daily data for `ticker` and build a price forecast + chart.

    Always uses the D timeframe regardless of what the original /analyze
    call showed — a 7/30-day-ahead forecast only makes sense against daily
    bars. Raises `AnalysisError` (fetch/instrument problems, same as
    run_analysis) or `ForecastError` (not enough history, model didn't fit).
    """
    result, _, _ = await run_analysis(settings, ticker, "D")
    forecast = build_forecast(result.df, horizon_days, result.support, result.resistance)
    zoom_bars = FORECAST_ZOOM_BARS[horizon_days]
    chart_bytes = await asyncio.to_thread(
        build_forecast_chart,
        result.df,
        forecast,
        zoom_bars,
        f"{result.instrument.name} — прогноз на {horizon_days} дн.",
        result.trade_levels,
    )
    return forecast, chart_bytes
