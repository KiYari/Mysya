import asyncio
import contextlib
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

    # FIRST_EXCEPTION (not gather()) so one task dying doesn't just abandon
    # the other mid-run when asyncio.run() tears down the loop.
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    for task in pending:
        task.cancel()
    for task in pending:
        with contextlib.suppress(asyncio.CancelledError):
            await task
    for task in done:
        exc = task.exception()
        if exc is not None:
            raise exc


def run() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()
