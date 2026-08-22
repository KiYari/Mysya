"""Web UI: same analysis pipeline as the Telegram bot, served over HTTP."""

import base64
import logging
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from .config import Settings, load_settings
from .forecaster import ForecastError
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
        }
        try:
            normalized_timeframe = normalize_timeframe(timeframe)
            result, chart_bytes, benchmark_df = await run_analysis(app.state.settings, ticker, normalized_timeframe)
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
            ctx["scenario"] = build_scenario(result, benchmark_df, mode=ctx["mode"])
        except Exception:
            logger.exception("Scenario build failed for %s", result.instrument.ticker)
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
