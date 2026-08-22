import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    tbank_token: str
    telegram_token: str | None = None
    web_host: str = "127.0.0.1"
    web_port: int = 8000


def load_settings() -> Settings:
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN") or None
    tbank_token = os.getenv("TBANK_TOKEN")
    web_host = os.getenv("WEB_HOST", "127.0.0.1")
    web_port_raw = os.getenv("WEB_PORT", "8000")

    if not tbank_token:
        raise RuntimeError(
            "Отсутствует переменная окружения: TBANK_TOKEN. "
            "Заполните .env (см. .env.example)."
        )

    try:
        web_port = int(web_port_raw)
    except ValueError as exc:
        raise RuntimeError(f"WEB_PORT должен быть числом, получено: {web_port_raw!r}") from exc

    return Settings(
        tbank_token=tbank_token,
        telegram_token=telegram_token,
        web_host=web_host,
        web_port=web_port,
    )
