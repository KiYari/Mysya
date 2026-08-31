"""Shared analysis pipeline used by both the Telegram bot and the web UI."""

import asyncio
import logging

import pandas as pd
from t_tech.invest.exceptions import AioRequestError

from .analyzer import AnalysisResult, analyze_instrument
from .chart_builder import build_chart, build_forecast_chart
from .config import Settings
from .fns_bfo_client import FnsBfoClient, RasFinancials
from .forecaster import Forecast, build_forecast
from .fundamentals import (
    FundamentalContext,
    FundamentalReport,
    build_report,
    from_consensus_item,
    from_statistic,
    has_usable_data,
)
from .moex_client import MoexClient
from .screening import build_bond_gspread_screen
from .tbank_client import InstrumentInfo, InstrumentNotFoundError, NoTradingDataError, TBankClient

logger = logging.getLogger(__name__)

TIMEFRAMES = {"D", "W", "1H"}


class AnalysisError(Exception):
    """User-facing analysis failure with a ready-to-display message."""


class FundamentalsUnavailableError(Exception):
    """Fundamentals genuinely don't exist for this ticker (not a share, or
    T-Bank has no coverage) — distinct from a transient fetch failure, so
    callers can message the user differently."""


def normalize_timeframe(raw: str) -> str:
    timeframe_raw = raw.upper()
    if timeframe_raw not in TIMEFRAMES:
        raise AnalysisError("Таймфрейм должен быть D, W или 1h.")
    return "1h" if timeframe_raw == "1H" else timeframe_raw


async def _fetch_independent_valuation_inputs(ticker: str) -> tuple[float | None, RasFinancials | None]:
    """Independent P/E and P/B inputs — MOEX ISS capitalization and FNS's
    real standalone RAS net income/equity (mysya.fns_bfo_client) — built
    without touching T-Bank at all, so the self-computed multiples in
    mysya.screening are a genuine cross-check rather than a relabeling of
    the same source. Best-effort: any failure here must never fail the main
    fundamentals fetch, so both come back `None` rather than raising."""
    moex_market_cap = None
    try:
        async with MoexClient() as moex:
            snapshot = await moex.get_share_snapshot(ticker)
            moex_market_cap = snapshot.market_cap if snapshot is not None else None
    except Exception:
        logger.exception("MOEX ISS market cap fetch failed for %s", ticker)

    ras = None
    try:
        async with FnsBfoClient() as fns:
            ras = await fns.get_ras_financials(ticker)
    except Exception:
        logger.exception("FNS BFO fetch failed for %s", ticker)

    return moex_market_cap, ras


async def _fetch_fundamental_context(client: TBankClient, instrument: InstrumentInfo) -> FundamentalContext | None:
    """Best-effort fundamentals + analyst consensus for the ensemble's
    fundamental model — shares only, `None` on any failure or missing
    coverage. Never raises; a fundamentals hiccup must never fail the main
    analysis."""
    if instrument.instrument_type != "share" or not instrument.asset_uid:
        return None
    stat = await client.get_asset_fundamentals(instrument.asset_uid)
    metrics = from_statistic(stat) if stat is not None else None
    if metrics is not None and not has_usable_data(metrics):
        metrics = None
    consensus_item = await client.get_consensus_forecast(instrument.asset_uid)
    consensus = from_consensus_item(consensus_item) if consensus_item is not None else None
    if metrics is None and consensus is None:
        return None
    moex_market_cap, ras = await _fetch_independent_valuation_inputs(instrument.ticker)
    return FundamentalContext(metrics=metrics, consensus=consensus, moex_market_cap=moex_market_cap, ras=ras)


async def _enrich_bond_metrics_from_moex(result: AnalysisResult) -> None:
    """Fill in real YTM/duration/ACI from MOEX ISS (a separate free public
    source — see mysya.moex_client) — T-Bank's own API has no bond
    analytics at all, only raw candles/coupons. For a corporate bond (not an
    OFZ itself), also computes G-spread against the real, live OFZ curve.
    Mutates `result.bond_metrics` in place; a MOEX hiccup must never fail
    the main bond analysis, so this silently leaves the new fields at their
    None default on any failure."""
    if result.bond_metrics is None:
        return
    try:
        async with MoexClient() as moex:
            view = await moex.get_bond_analytics(result.instrument.ticker)
            if view is None:
                return
            result.bond_metrics.ytm_pct = view.ytm_pct
            result.bond_metrics.macaulay_duration_years = view.macaulay_duration_years
            result.bond_metrics.modified_duration_years = view.modified_duration_years
            result.bond_metrics.accrued_interest = view.accrued_interest

            if view.board != "TQOB" and view.ytm_pct is not None and view.macaulay_duration_years is not None:
                ofz_curve = await moex.get_ofz_curve()
                gspread = build_bond_gspread_screen(view.ytm_pct, view.macaulay_duration_years, ofz_curve)
                if gspread is not None:
                    result.bond_metrics.g_spread_bps = gspread.g_spread_bps
                    result.bond_metrics.g_spread_benchmark_ytm_pct = gspread.benchmark_ytm_pct
                    result.bond_metrics.g_spread_signal = gspread.signal
    except Exception:
        logger.exception("MOEX ISS bond enrichment failed for %s", result.instrument.ticker)


async def run_analysis(
    settings: Settings, ticker: str, timeframe: str
) -> tuple[AnalysisResult, bytes, pd.DataFrame | None, FundamentalContext | None]:
    """Fetch data for `ticker`, analyze it, and render its chart.

    Raises `AnalysisError` with a Russian, user-facing message on any
    recoverable failure (unknown ticker, no trading data, API timeout/error).

    The third return value is IMOEX candles for the scenario engine's
    intermarket filter; the fourth is real fundamentals + analyst consensus
    for its fundamental model. Both are share-only and `None` if unavailable
    — a benchmark/fundamentals hiccup must never fail the main analysis.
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
            fundamentals_ctx = None
            if instrument.instrument_type == "share":
                benchmark_df = await client.get_benchmark_df(timeframe)
                fundamentals_ctx = await _fetch_fundamental_context(client, instrument)

        result = analyze_instrument(df, instrument, timeframe, bond_coupons)
        if result.bond_metrics is not None:
            await _enrich_bond_metrics_from_moex(result)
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

    return result, chart_bytes, benchmark_df, fundamentals_ctx


FORECAST_ZOOM_BARS = {7: 30, 30: 60}


async def run_forecast(settings: Settings, ticker: str, horizon_days: int) -> tuple[Forecast, bytes]:
    """Fetch fresh Daily data for `ticker` and build a price forecast + chart.

    Always uses the D timeframe regardless of what the original /analyze
    call showed — a 7/30-day-ahead forecast only makes sense against daily
    bars. Raises `AnalysisError` (fetch/instrument problems, same as
    run_analysis) or `ForecastError` (not enough history, model didn't fit).
    """
    result, _, _, _ = await run_analysis(settings, ticker, "D")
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


async def run_fundamentals(settings: Settings, ticker: str) -> tuple[AnalysisResult, FundamentalReport]:
    """Fetch fresh Daily data + T-Bank's fundamentals/consensus snapshot for
    `ticker` and combine them with the technical verdict.

    Raises `AnalysisError` for fetch/instrument problems (same as
    run_analysis) or `FundamentalsUnavailableError` when this specific
    ticker just doesn't have fundamentals — a bond, or a share T-Bank
    doesn't cover. Reuses run_analysis's own fundamentals fetch rather than
    hitting the API a second time.
    """
    result, _, _, fundamentals_ctx = await run_analysis(settings, ticker, "D")
    if result.instrument.instrument_type != "share":
        raise FundamentalsUnavailableError("Фундаментальный анализ доступен только для акций.")
    if fundamentals_ctx is None or fundamentals_ctx.metrics is None:
        raise FundamentalsUnavailableError(f"T-Bank не предоставляет фундаментальные данные по «{ticker}».")

    report = build_report(
        fundamentals_ctx.metrics,
        result.verdict,
        fundamentals_ctx.consensus,
        fundamentals_ctx.moex_market_cap,
        fundamentals_ctx.ras,
    )
    if report is None:
        raise FundamentalsUnavailableError(f"T-Bank не предоставляет фундаментальные данные по «{ticker}».")

    return result, report
