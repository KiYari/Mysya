import logging

from aiogram import Router
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandObject
from aiogram.types import BufferedInputFile, Message

from .analyzer import AnalysisResult
from .config import Settings
from .service import AnalysisError, normalize_timeframe, run_analysis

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
        result, chart_bytes, _benchmark_df = await run_analysis(settings, ticker, timeframe)
    except AnalysisError as exc:
        await status_msg.edit_text(str(exc))
        return
    except Exception:
        logger.exception("Analyze failed for %s", ticker)
        await status_msg.edit_text("Произошла непредвиденная ошибка. Попробуйте позже.")
        return

    caption = _format_result(result)
    photo = BufferedInputFile(chart_bytes, filename=f"{result.instrument.ticker}_{timeframe}.png")
    await message.answer_photo(photo=photo, caption=caption, parse_mode=ParseMode.MARKDOWN)
    await status_msg.delete()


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

    lines.append("")
    lines.append(f"*Вердикт: {result.verdict}*")
    if result.reasons:
        for reason in result.reasons:
            lines.append(f"• {reason}")

    if result.trade_levels:
        tl = result.trade_levels
        lines.append("")
        lines.append(f"Entry: `{tl.entry:.2f}`")
        lines.append(f"Stop-Loss: `{tl.stop_loss:.2f}`")
        lines.append(f"Take-Profit: `{tl.take_profit:.2f}`")
        lines.append(f"R/R: `1:{tl.risk_reward:.1f}`")

    return "\n".join(lines)
