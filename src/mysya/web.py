"""Web UI: same analysis pipeline as the Telegram bot, served over HTTP."""

import base64
import logging
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from .config import Settings, load_settings
from .scenarios import build_scenario
from .service import AnalysisError, normalize_timeframe, run_analysis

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

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "index.html",
            {"timeframes": TIMEFRAME_LABELS, "ticker": "", "timeframe": "D", "scenario": None},
        )

    @app.post("/analyze", response_class=HTMLResponse)
    async def analyze(
        request: Request,
        ticker: str = Form(...),
        timeframe: str = Form("D"),
    ) -> HTMLResponse:
        ctx = {
            "timeframes": TIMEFRAME_LABELS,
            "ticker": ticker.strip().upper(),
            "timeframe": timeframe,
            "scenario": None,
        }
        try:
            normalized_timeframe = normalize_timeframe(timeframe)
            result, chart_bytes, benchmark_df = await run_analysis(app.state.settings, ticker, normalized_timeframe)
        except AnalysisError as exc:
            ctx["error"] = str(exc)
            return templates.TemplateResponse(request, "index.html", ctx)
        except Exception:
            logger.exception("Web analyze failed for %s", ticker)
            ctx["error"] = "Произошла непредвиденная ошибка. Попробуйте позже."
            return templates.TemplateResponse(request, "index.html", ctx)

        ctx["timeframe"] = result.timeframe
        ctx["chart_data_uri"] = "data:image/png;base64," + base64.b64encode(chart_bytes).decode("ascii")
        ctx["result"] = result
        ctx["verdict_class"] = VERDICT_CLASS.get(result.verdict, "")
        ctx["trend_class"] = TREND_CLASS.get(result.trend, "")
        try:
            ctx["scenario"] = build_scenario(result, benchmark_df)
        except Exception:
            logger.exception("Scenario build failed for %s", result.instrument.ticker)
        return templates.TemplateResponse(request, "index.html", ctx)

    return app
