import asyncio
import logging

import uvicorn
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from .bot import router
from .config import Settings, load_settings
from .web import create_app

logger = logging.getLogger(__name__)


async def run_bot(settings: Settings) -> None:
    bot = Bot(
        token=settings.telegram_token,
        default=DefaultBotProperties(parse_mode=ParseMode.MARKDOWN),
    )
    dp = Dispatcher()
    dp.include_router(router)

    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot, settings=settings)


async def run_web(settings: Settings) -> None:
    app = create_app(settings)
    config = uvicorn.Config(app, host=settings.web_host, port=settings.web_port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    settings = load_settings()

    tasks = [asyncio.create_task(run_web(settings))]
    logger.info("Веб-интерфейс: http://%s:%s", settings.web_host, settings.web_port)

    if settings.telegram_token:
        tasks.append(asyncio.create_task(run_bot(settings)))
        logger.info("Telegram-бот запущен")
    else:
        logger.warning("TELEGRAM_BOT_TOKEN не задан — работает только веб-интерфейс")

    await asyncio.gather(*tasks)


def run() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()
