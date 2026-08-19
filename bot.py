import asyncio
import logging
from aiogram import Bot, Dispatcher, types
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import BufferedInputFile

from analyzer import AnalysisResult, TechnicalAnalyzer
from chart_builder import ChartGenerator
from config import settings
from tbank_service import TBankService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

bot = Bot(token=settings.telegram_bot_token)
dp = Dispatcher()
tbank_service = TBankService(token=settings.tbank_token)


def format_summary_message(res: AnalysisResult) -> str:
    """Форматирование текстового резюме анализа."""
    verdict_emoji = {
        "STRONG BUY": "🟢🟢 СИЛЬНАЯ ПОКУПКА",
        "BUY": "🟢 ПОКУПКА",
        "HOLD": "🟡 УДЕРЖАНИЕ (НЕЙТРАЛЬНО)",
        "SELL": "🔴 ПРОДАЖА",
        "STRONG SELL": "🔴🔴 СИЛЬНАЯ ПРОДАЖА",
    }.get(res.verdict, res.verdict)

    reasons_str = "\n".join([f"• {r}" for r in res.reasons]) or "• Четких сигналов не обнаружено"
    supports_str = ", ".join([str(s) for s in res.supports]) or "Не определены"
    resistances_str = ", ".join([str(r) for r in res.resistances]) or "Не определены"

    ema200_str = f"{res.ema_200:.2f}" if res.ema_200 else "Недостаточно данных"
    rsi_str = f"{res.rsi:.1f}" if res.rsi else "—"
    macd_str = f"{res.macd:.2f} (сигнал: {res.macd_signal:.2f})" if res.macd is not None else "—"

    return (
        f"📊 <b>Анализ {res.name} ({res.ticker})</b>\n"
        f"Тип: <b>{res.instrument_type}</b> | ТФ: <b>{res.timeframe}</b>\n"
        f"Текущая цена: <b>{res.last_price:.2f} {res.currency}</b>\n\n"
        f"🎯 <b>Вердикт:</b> <code>{verdict_emoji}</code>\n"
        f"Скор: <b>{res.score}/10</b>\n\n"
        f"📈 <b>Индикаторы:</b>\n"
        f"• EMA 20: <code>{res.ema_20:.2f}</code> | EMA 50: <code>{res.ema_50:.2f}</code>\n"
        f"• EMA 200: <code>{ema200_str}</code>\n"
        f"• RSI (14): <code>{rsi_str}</code>\n"
        f"• MACD: <code>{macd_str}</code>\n"
        f"• Волатильность (ATR 14): <code>{res.atr:.2f}</code>\n\n"
        f"🧱 <b>Ключевые уровни:</b>\n"
        f"• Поддержка: <code>{supports_str}</code>\n"
        f"• Сопротивление: <code>{resistances_str}</code>\n\n"
        f"📋 <b>Факторы скоринга:</b>\n{reasons_str}\n\n"
        f"💡 <b>Торговый сетап ({res.rr_ratio}):</b>\n"
        f"• Вход (Entry): <code>{res.entry_price:.2f}</code>\n"
        f"• Стоп-лосс (SL): <code>{res.stop_loss:.2f}</code>\n"
        f"• Тейк-профит (TP): <code>{res.take_profit:.2f}</code>\n"
    )


@dp.message(CommandStart())
async def cmd_start(message: types.Message):
    await message.answer(
        "👋 <b>Добро пожаловать в Т-Инвест Технический Анализатор!</b>\n\n"
        "Отправьте команду:\n"
        "<code>/analyze &lt;TICKER&gt; [таймфрейм]</code>\n\n"
        "<b>Примеры:</b>\n"
        "• <code>/analyze SBER D</code> (Акции Сбера, дневной ТФ)\n"
        "• <code>/analyze GAZP 1h</code> (Газпром, часовой ТФ)\n"
        "• <code>/analyze SU26238RMFS4 D</code> (ОФЗ Облигация)\n\n"
        "<i>Доступные таймфреймы: 1m, 5m, 15m, 1h, 4h, D, W</i>",
        parse_mode=ParseMode.HTML,
    )


@dp.message(Command("analyze"))
async def cmd_analyze(message: types.Message):
    args = message.text.split()[1:]
    if not args:
        await message.reply(
            "⚠️ Пожалуйста, укажите тикер инструмента.\nПример: <code>/analyze SBER D</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    ticker = args[0].strip().upper()
    timeframe = args[1].strip() if len(args) > 1 else "1D"

    status_msg = await message.reply(f"🔍 Ищу инструмент <b>{ticker}</b> и собираю данные биржи...", parse_mode=ParseMode.HTML)

    try:
        # 1. Поиск инструмента
        instrument = await tbank_service.find_instrument(ticker)
        if not instrument:
            await status_msg.edit_text(
                f"❌ Инструмент с тикером <b>{ticker}</b> не найден среди акций и облигаций Т-Банка.",
                parse_mode=ParseMode.HTML,
            )
            return

        await status_msg.edit_text(f"⏳ Загружаю котировки для <b>{instrument['name']}</b> ({instrument['type']})...", parse_mode=ParseMode.HTML)

        # 2. Загрузка свечей
        df, resolved_tf = await tbank_service.get_candles_df(
            figi=instrument["figi"],
            timeframe_str=timeframe,
            target_count=settings.default_candles_count,
        )

        if df.empty or len(df) < 20:
            await status_msg.edit_text(
                f"⚠️ Недостаточно свечей для анализа {ticker} на таймфрейме {timeframe} (получено: {len(df)} свечей).",
                parse_mode=ParseMode.HTML,
            )
            return

        await status_msg.edit_text("⚙️ Выполняю технический расчет и строю график...", parse_mode=ParseMode.HTML)

        # 3. Асинхронный расчет индикаторов и генерация графика через to_thread
        analysis_result = await asyncio.to_thread(
            TechnicalAnalyzer.analyze, df, instrument, resolved_tf
        )
        chart_buffer = await asyncio.to_thread(
            ChartGenerator.generate_chart, df, ticker, resolved_tf
        )

        # 4. Отправка графика с резюме
        caption_text = format_summary_message(analysis_result)
        photo_file = BufferedInputFile(
            file=chart_buffer.getvalue(),
            filename=f"{ticker}_{resolved_tf}.png",
        )

        await message.reply_photo(
            photo=photo_file,
            caption=caption_text,
            parse_mode=ParseMode.HTML,
        )
        await status_msg.delete()

    except Exception as e:
        logger.exception(f"Ошибка при анализе {ticker}: {e}")
        await status_msg.edit_text(
            f"❌ Произошла ошибка при анализе инструмента: <code>{str(e)}</code>",
            parse_mode=ParseMode.HTML,
        )


async def main():
    logger.info("Запуск Telegram-бота технического анализа...")
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
