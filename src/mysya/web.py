"""Web UI: same analysis pipeline as the Telegram bot, served over HTTP."""

import asyncio
import base64
import logging
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from .chart_builder import build_revenue_projection_chart
from .config import Settings, load_settings
from .forecaster import ForecastError
from .fundamentals import MACRO_NOTE, METRIC_GLOSSARY, build_recommendation, compute_health_score, project_revenue
from .scenarios import DEFAULT_MODE, MODE_LABELS, build_scenario
from .service import AnalysisError, normalize_timeframe, run_analysis, run_forecast

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

TIMEFRAME_LABELS = {"D": "День", "W": "Неделя", "1h": "1 час"}

VERDICT_CLASS = {
    "STRONG BUY": "verdict-strong-buy",
    "BUY": "verdict-buy",
    "NEUTRAL": "verdict-neutral",
    "SELL": "verdict-sell",
    "STRONG SELL": "verdict-strong-sell",
}

TREND_CLASS = {
    "Бычий": "trend-up",
    "Медвежий": "trend-down",
    "Флэт": "trend-flat",
}


def _resolve_atr(result) -> float:
    """Same ATR-with-fallback as the scenario engine's own resolver — kept
    as a tiny local copy rather than importing scenarios.py's private
    helper, since fundamentals.py must not depend on scenarios.py."""
    atr = float(result.df["atr"].iloc[-1])
    if pd.isna(atr) or atr <= 0:
        if result.support is not None and result.resistance is not None:
            return (result.resistance - result.support) / 4
        return result.close * 0.01
    return atr


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Mysya — Технический анализ")
    app.state.settings = settings or load_settings()

    async def _analyze_ctx(ticker: str, timeframe: str, mode: str) -> dict:
        """Base page context shared by /analyze and /forecast: the main
        result card, its chart, and the ensemble scenario grid."""
        ctx: dict = {
            "timeframes": TIMEFRAME_LABELS,
            "modes": MODE_LABELS,
            "ticker": ticker.strip().upper(),
            "timeframe": timeframe,
            "mode": mode if mode in MODE_LABELS else DEFAULT_MODE,
            "scenario": None,
            "forecast": None,
            "fundamental_card": None,
            "fundamental_chart_data_uri": None,
        }
        try:
            normalized_timeframe = normalize_timeframe(timeframe)
            result, chart_bytes, benchmark_df, fundamentals_ctx = await run_analysis(
                app.state.settings, ticker, normalized_timeframe
            )
        except AnalysisError as exc:
            ctx["error"] = str(exc)
            return ctx
        except Exception:
            logger.exception("Web analyze failed for %s", ticker)
            ctx["error"] = "Произошла непредвиденная ошибка. Попробуйте позже."
            return ctx

        ctx["timeframe"] = result.timeframe
        ctx["chart_data_uri"] = "data:image/png;base64," + base64.b64encode(chart_bytes).decode("ascii")
        ctx["result"] = result
        ctx["verdict_class"] = VERDICT_CLASS.get(result.verdict, "")
        ctx["trend_class"] = TREND_CLASS.get(result.trend, "")
        try:
            ctx["scenario"] = build_scenario(result, benchmark_df, mode=ctx["mode"], fundamentals=fundamentals_ctx)
        except Exception:
            logger.exception("Scenario build failed for %s", result.instrument.ticker)

        if fundamentals_ctx is not None and fundamentals_ctx.metrics is not None:
            try:
                metrics = fundamentals_ctx.metrics
                atr = _resolve_atr(result)
                recommendation = build_recommendation(
                    metrics, fundamentals_ctx.consensus, result.close, atr, result.support, result.resistance
                )
                ctx["fundamental_card"] = {
                    "metrics": metrics,
                    "consensus": fundamentals_ctx.consensus,
                    "health": compute_health_score(metrics),
                    "recommendation": recommendation,
                    "glossary": METRIC_GLOSSARY,
                    "macro_note": MACRO_NOTE,
                }
                projection = project_revenue(metrics)
                if projection is not None:
                    chart_bytes = await asyncio.to_thread(
                        build_revenue_projection_chart,
                        projection,
                        f"{result.instrument.name} — проекция выручки (CAGR {metrics.revenue_growth_3y_pct:.1f}%)",
                        result.instrument.currency,
                    )
                    ctx["fundamental_chart_data_uri"] = (
                        "data:image/png;base64," + base64.b64encode(chart_bytes).decode("ascii")
                    )
            except Exception:
                logger.exception("Fundamental card build failed for %s", result.instrument.ticker)

        return ctx

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "timeframes": TIMEFRAME_LABELS,
                "modes": MODE_LABELS,
                "ticker": "",
                "timeframe": "D",
                "mode": DEFAULT_MODE,
                "scenario": None,
                "forecast": None,
                "fundamental_card": None,
                "fundamental_chart_data_uri": None,
            },
        )

    @app.post("/analyze", response_class=HTMLResponse)
    async def analyze(
        request: Request,
        ticker: str = Form(...),
        timeframe: str = Form("D"),
        mode: str = Form(DEFAULT_MODE),
    ) -> HTMLResponse:
        ctx = await _analyze_ctx(ticker, timeframe, mode)
        return templates.TemplateResponse(request, "index.html", ctx)

    @app.post("/forecast", response_class=HTMLResponse)
    async def forecast(
        request: Request,
        ticker: str = Form(...),
        timeframe: str = Form("D"),
        mode: str = Form(DEFAULT_MODE),
        horizon: int = Form(...),
    ) -> HTMLResponse:
        ctx = await _analyze_ctx(ticker, timeframe, mode)
        if "error" not in ctx:
            try:
                forecast_data, forecast_chart_bytes = await run_forecast(app.state.settings, ticker, horizon)
                ctx["forecast"] = forecast_data
                ctx["forecast_chart_data_uri"] = (
                    "data:image/png;base64," + base64.b64encode(forecast_chart_bytes).decode("ascii")
                )
                ctx["forecast_horizon"] = horizon
            except (AnalysisError, ForecastError) as exc:
                ctx["forecast_error"] = str(exc)
            except Exception:
                logger.exception("Forecast failed for %s (%sd)", ticker, horizon)
                ctx["forecast_error"] = "Произошла непредвиденная ошибка при построении прогноза."
        return templates.TemplateResponse(request, "index.html", ctx)

    return app
