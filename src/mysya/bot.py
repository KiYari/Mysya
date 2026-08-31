import logging

from aiogram import F, Router
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from .analyzer import AnalysisResult
from .config import Settings
from .forecaster import Forecast, ForecastError
from .fundamentals import FundamentalReport
from .screening import build_equity_valuation_screen, build_technical_screen
from .service import (
    AnalysisError,
    FundamentalsUnavailableError,
    normalize_timeframe,
    run_analysis,
    run_forecast,
    run_fundamentals,
)

logger = logging.getLogger(__name__)
router = Router()

HELP_TEXT = (
    "*Технический анализ акций и облигаций*\n\n"
    "`/analyze <TICKER> [D|W|1h]` — построить график и получить разбор.\n\n"
    "Примеры:\n"
    "`/analyze SBER`\n"
    "`/analyze SBER 1h`\n"
    "`/analyze SU26238RMFS4 W`\n\n"
    "Таймфрейм по умолчанию — D (день). Работает и с акциями, и с облигациями.\n\n"
    "Тот же анализ доступен через веб-интерфейс — см. WEB_HOST/WEB_PORT в .env."
)


@router.message(Command("start", "help"))
async def cmd_start(message: Message) -> None:
    await message.answer(HELP_TEXT)


@router.message(Command("analyze"))
async def cmd_analyze(message: Message, command: CommandObject, settings: Settings) -> None:
    args = (command.args or "").split()
    if not args:
        await message.answer(
            "Укажите тикер: `/analyze SBER [D|W|1h]`", parse_mode=ParseMode.MARKDOWN
        )
        return

    ticker = args[0].upper()
    timeframe_raw = args[1] if len(args) > 1 else "D"
    try:
        timeframe = normalize_timeframe(timeframe_raw)
    except AnalysisError as exc:
        await message.answer(str(exc))
        return

    status_msg = await message.answer(f"Анализирую {ticker}...", parse_mode=None)

    try:
        result, chart_bytes, _benchmark_df, _fundamentals_ctx = await run_analysis(settings, ticker, timeframe)
    except AnalysisError as exc:
        await status_msg.edit_text(str(exc))
        return
    except Exception:
        logger.exception("Analyze failed for %s", ticker)
        await status_msg.edit_text("Произошла непредвиденная ошибка. Попробуйте позже.")
        return

    caption = _format_result(result)
    photo = BufferedInputFile(chart_bytes, filename=f"{result.instrument.ticker}_{timeframe}.png")
    await message.answer_photo(
        photo=photo, caption=caption, parse_mode=ParseMode.MARKDOWN,
        reply_markup=_analysis_keyboard(result.instrument.ticker, result.instrument.instrument_type),
    )
    await status_msg.delete()

    if result.instrument.instrument_type == "share":
        try:
            _, report = await run_fundamentals(settings, ticker)
        except FundamentalsUnavailableError:
            pass
        except Exception:
            logger.exception("Fundamentals failed for %s", ticker)
        else:
            await message.answer(_format_fundamentals(ticker, report), parse_mode=ParseMode.MARKDOWN)


def _analysis_keyboard(ticker: str, instrument_type: str) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(text="⏱️ Краткосрочный прогноз (7Д)", callback_data=f"forecast:{ticker}:7d")],
        [InlineKeyboardButton(text="📅 Среднесрочный прогноз (30Д)", callback_data=f"forecast:{ticker}:30d")],
    ]
    if instrument_type == "share":
        rows.append([InlineKeyboardButton(text="📑 Подробный фундаментальный отчёт", callback_data=f"fund:{ticker}")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


@router.callback_query(F.data.startswith("forecast:"))
async def cb_forecast(callback: CallbackQuery, settings: Settings) -> None:
    _, ticker, horizon_raw = callback.data.split(":")
    horizon_days = 7 if horizon_raw == "7d" else 30

    await callback.answer("Строю прогноз...")
    if callback.message is None:
        return
    status_msg = await callback.message.answer(f"Строю прогноз для {ticker}...", parse_mode=None)

    try:
        forecast, chart_bytes = await run_forecast(settings, ticker, horizon_days)
    except (AnalysisError, ForecastError) as exc:
        await status_msg.edit_text(str(exc))
        return
    except Exception:
        logger.exception("Forecast failed for %s (%sd)", ticker, horizon_days)
        await status_msg.edit_text("Произошла непредвиденная ошибка при построении прогноза.")
        return

    caption = _format_forecast(ticker, horizon_days, forecast)
    photo = BufferedInputFile(chart_bytes, filename=f"{ticker}_forecast_{horizon_days}d.png")
    await callback.message.answer_photo(photo=photo, caption=caption, parse_mode=ParseMode.MARKDOWN)
    await status_msg.delete()


def _format_forecast(ticker: str, horizon_days: int, forecast: Forecast) -> str:
    label = "7 дней" if horizon_days == 7 else "30 дней"
    return "\n".join(
        [
            f"*Прогноз {ticker}* — {label}",
            f"Медиана на конец периода: `{forecast.median[-1]:.2f}`",
            f"80% интервал: `{forecast.lower_80[-1]:.2f} — {forecast.upper_80[-1]:.2f}`",
            f"95% интервал: `{forecast.lower_95[-1]:.2f} — {forecast.upper_95[-1]:.2f}`",
            "",
            "_Статистический прогноз (ARIMA), не является инвестиционной рекомендацией._",
        ]
    )


@router.callback_query(F.data.startswith("fund:"))
async def cb_fund_detail(callback: CallbackQuery, settings: Settings) -> None:
    _, ticker = callback.data.split(":", 1)

    await callback.answer("Загружаю отчёт...")
    if callback.message is None:
        return
    status_msg = await callback.message.answer(f"Загружаю фундаментальные данные для {ticker}...", parse_mode=None)

    try:
        _, report = await run_fundamentals(settings, ticker)
    except (AnalysisError, FundamentalsUnavailableError) as exc:
        await status_msg.edit_text(str(exc))
        return
    except Exception:
        logger.exception("Fundamentals detail failed for %s", ticker)
        await status_msg.edit_text("Произошла непредвиденная ошибка при получении фундаментальных данных.")
        return

    await status_msg.edit_text(_format_fund_detail(ticker, report), parse_mode=ParseMode.MARKDOWN)


def _money(value: float | None, currency: str) -> str:
    if value is None:
        return "н/д"
    return f"{value:,.0f} {currency.upper()}".replace(",", " ")


def _count(value: float | None) -> str:
    if value is None:
        return "н/д"
    return f"{value:,.0f}".replace(",", " ")


def _format_fundamentals(ticker: str, report: FundamentalReport) -> str:
    """Brief fundamental summary — health score, a short price forecast from
    the real analyst consensus, and the equity valuation (over/under-valued)
    screen. Full breakdown lives in the "Подробный фундаментальный отчёт"
    button (`_format_fund_detail`)."""
    m, h = report.metrics, report.health
    lines = [
        f"📊 *Фундаментальный разбор* — {ticker}",
        f"{h.emoji} Health Score: *{h.score}/100* ({h.label})",
    ]

    if report.consensus and report.consensus.target_price:
        lines.append(
            f"📈 Прогноз цены (консенсус аналитиков): `{_money(report.consensus.target_price, report.consensus.currency)}` "
            f"(`{_money(report.consensus.target_low, report.consensus.currency)}` – "
            f"`{_money(report.consensus.target_high, report.consensus.currency)}`)"
        )
    else:
        lines.append("📈 Прогноз цены: нет покрытия аналитиками.")

    valuation_screen = build_equity_valuation_screen(m, report.moex_market_cap, report.ras)
    if valuation_screen.metric_signals:
        lines.append("")
        lines.append("🔍 *Оценка стоимости:*")
        for row in valuation_screen.metric_signals:
            lines.append(f"• {row.label} (T-Bank): {row.value:.1f}x — {row.signal}")
            if row.self_computed_value is not None:
                lines.append(
                    f"   ↳ Самостоятельно (MOEX+РСБУ): {row.self_computed_value:.1f}x — {row.self_computed_signal}"
                )

    if report.combined_verdict:
        lines.append("")
        lines.append(f"🧭 *Комбинированный вердикт: {report.combined_verdict}*")

    lines.append("")
    lines.append(f"_{report.summary}_")
    return "\n".join(lines)


def _format_fund_detail(ticker: str, report: FundamentalReport) -> str:
    m = report.metrics
    lines = [f"📑 *Расширенные данные* — {ticker}", ""]

    if m.market_cap is not None:
        lines.append(f"Капитализация: {_money(m.market_cap, m.currency)}")
    if m.high_52w is not None and m.low_52w is not None:
        lines.append(f"52-недельный диапазон: {m.low_52w:.2f} — {m.high_52w:.2f}")
    if m.beta is not None:
        lines.append(f"Бета: {m.beta:.2f}")
    if m.free_float_pct is not None:
        lines.append(f"Free float: {m.free_float_pct:.0f}%")
    if m.shares_outstanding is not None:
        lines.append(f"Акций в обращении: {_count(m.shares_outstanding)}")

    lines += ["", "*Динамика за 5 лет:*"]
    five_year = [
        (label, value) for label, value in [
            ("Выручка", m.revenue_change_5y_pct), ("EBITDA", m.ebitda_change_5y_pct), ("Долг", m.total_debt_change_5y_pct),
        ] if value is not None
    ]
    if five_year:
        for label, value in five_year:
            lines.append(f"• {label}: {value:+.1f}%")
    else:
        lines.append("• нет данных")

    if m.buy_back_ttm is not None:
        lines += ["", f"Байбэк (TTM): {_money(m.buy_back_ttm, m.currency)}"]
    if m.number_of_employees is not None:
        lines.append(f"Сотрудников: {_count(m.number_of_employees)}")

    lines += [
        "",
        "_T-Bank отдаёт только один текущий срез (TTM/MRQ) — истории по годам "
        "и графика погашения долга в этом API нет._",
    ]
    return "\n".join(lines)


def _format_result(result: AnalysisResult) -> str:
    instrument = result.instrument
    lines = [
        f"*{instrument.name}* ({instrument.ticker}) — {result.timeframe}",
        f"Цена: `{result.close:.2f} {instrument.currency}`",
        f"Тренд: *{result.trend}*",
        f"RSI(14): `{result.rsi:.1f}`",
        f"MACD: `{result.macd:.4f}` / Signal: `{result.macd_signal:.4f}`",
    ]

    if result.support is not None:
        lines.append(f"Поддержка: `{result.support:.2f}`")
    if result.resistance is not None:
        lines.append(f"Сопротивление: `{result.resistance:.2f}`")

    if result.bond_metrics:
        bm = result.bond_metrics
        lines.append("")
        lines.append(f"Номинал: `{bm.nominal:.2f} {instrument.currency}`")
        sign = "премия" if bm.discount_pct >= 0 else "дисконт"
        lines.append(f"Цена: `{bm.price_pct:.2f}%` от номинала ({sign} `{abs(bm.discount_pct):.2f}%`)")
        if bm.current_yield is not None:
            lines.append(f"Текущая доходность: `{bm.current_yield:.2f}%` годовых")
        if bm.days_to_maturity is not None:
            lines.append(f"До погашения: `{bm.days_to_maturity}` дн.")
        if bm.ytm_pct is not None:
            lines.append(f"YTM (MOEX): `{bm.ytm_pct:.2f}%`")
        if bm.modified_duration_years is not None:
            lines.append(
                f"Дюрация: `{bm.macaulay_duration_years:.2f}` лет (Macaulay) / "
                f"`{bm.modified_duration_years:.2f}` лет (Modified)"
            )
        if bm.accrued_interest is not None:
            lines.append(f"НКД: `{bm.accrued_interest:.2f} {instrument.currency}`")
        if bm.g_spread_bps is not None:
            lines.append(f"G-спред к ОФЗ: `{bm.g_spread_bps:+.0f}` б.п. (бенчмарк `{bm.g_spread_benchmark_ytm_pct:.2f}%`)")
            if bm.g_spread_signal:
                lines.append(f"_{bm.g_spread_signal}_")

    screen = build_technical_screen(result.df, result.rsi)
    lines.append("")
    lines.append("🔍 *Технический скрининг:*")
    lines.append(f"• RSI: {screen.rsi_signal}")
    if screen.bollinger_z is not None:
        lines.append(f"• Bollinger Z={screen.bollinger_z:.2f}: {screen.bollinger_signal}")
    if screen.stoch_k is not None:
        lines.append(f"• Stochastic %K={screen.stoch_k:.1f}: {screen.stoch_signal}")

    lines.append("")
    lines.append(f"*Вердикт: {result.verdict}*")
    if result.reasons:
        for reason in result.reasons:
            lines.append(f"• {reason}")

    if result.trade_levels:
        tl = result.trade_levels
        sl_pct = (tl.stop_loss - tl.entry) / tl.entry * 100
        tp_pct = (tl.take_profit - tl.entry) / tl.entry * 100
        lines.append("")
        lines.append(f"Entry: `{tl.entry:.2f}`")
        lines.append(f"🔴 Stop-Loss: `{tl.stop_loss:.2f}` ({sl_pct:+.2f}%)")
        lines.append(f"🟢 Take-Profit: `{tl.take_profit:.2f}` ({tp_pct:+.2f}%)")
        lines.append(f"R/R: `1:{tl.risk_reward:.1f}`")

    return "\n".join(lines)
