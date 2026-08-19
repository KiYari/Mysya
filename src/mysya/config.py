import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    telegram_token: str
    tbank_token: str


def load_settings() -> Settings:
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
    tbank_token = os.getenv("TBANK_TOKEN")

    missing = [
        name
        for name, value in (
            ("TELEGRAM_BOT_TOKEN", telegram_token),
            ("TBANK_TOKEN", tbank_token),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Отсутствуют переменные окружения: "
            + ", ".join(missing)
            + ". Заполните .env (см. .env.example)."
        )

    return Settings(telegram_token=telegram_token, tbank_token=tbank_token)
