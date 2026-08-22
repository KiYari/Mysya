# Mysya

Технический анализ акций и облигаций через официальный T-Bank Invest API —
доступен и как Telegram-бот (`aiogram 3.x`), и как веб-интерфейс (`FastAPI`).
Оба используют один и тот же пайплайн анализа (`mysya.service`), поэтому
результат в Telegram и в браузере всегда совпадает.

## Возможности

- Ввод: `/analyze <TICKER> [D|W|1h]` в Telegram, либо форма «Тикер +
  Таймфрейм» на веб-странице.
- Вывод: свечной график (EMA 20/50/200, полосы Боллинджера, RSI) + разбор —
  тренд, RSI, MACD, уровни поддержки/сопротивления, вердикт (`STRONG BUY` …
  `STRONG SELL`), Stop-Loss/Take-Profit.
- Работает и с акциями (`SBER`), и с облигациями (`SU26238RMFS4`) — для
  облигаций дополнительно считается дисконт/премия к номиналу и текущая
  доходность.
- Бот и веб-интерфейс запускаются одной командой и работают независимо друг
  от друга: если `TELEGRAM_BOT_TOKEN` не задан, бот просто выключен, а
  веб-интерфейс работает как обычно.

## Требования

- Python 3.11+
- Токен T-Bank Invest API — получить на
  https://www.tbank.ru/invest/settings/api/
- Токен Telegram-бота от [@BotFather](https://t.me/BotFather) — нужен только
  если хотите пользоваться Telegram-ботом, для веб-интерфейса не обязателен

## Установка

Официальный SDK T-Bank Invest API (`t-tech-investments`, наследник
`tinkoff-investments`) не публикуется на публичном PyPI — он ставится из
приватного индекса T-Bank. Ссылка на этот индекс уже указана первой строкой
в `requirements.txt`, поэтому достаточно обычного `pip install`:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --extra-index-url https://opensource.tbank.ru/api/v4/projects/238/packages/pypi/simple
copy .env.example .env
```

`pip install -e .` устанавливает сам пакет `mysya` в режиме editable — без
этого шага `python -m mysya.main` упадёт с `ModuleNotFoundError: No module
named 'mysya'`, так как код лежит в `src/mysya`, а не в корне проекта.

Импортируется пакет как `t_tech.invest` (а не `tinkoff.invest` — это старое,
снятое с публикации имя).

## Настройка

Заполните `.env` (создаётся копированием `.env.example` на шаге установки):

```
TELEGRAM_BOT_TOKEN=токен от @BotFather (необязательно)
TBANK_TOKEN=токен T-Bank Invest API (обязательно)
WEB_HOST=127.0.0.1
WEB_PORT=8000
```

- `TBANK_TOKEN` обязателен всегда — без него не работают ни бот, ни
  веб-интерфейс.
- `TELEGRAM_BOT_TOKEN` можно оставить пустым — тогда запустится только
  веб-интерфейс.
- `WEB_HOST`/`WEB_PORT` можно не трогать, значения по умолчанию —
  `127.0.0.1:8000`.

## Запуск

```bash
python -m mysya.main
```

Одна команда поднимает сразу оба интерфейса:

- **Веб-интерфейс** — откройте `http://127.0.0.1:8000` (или свой
  `WEB_HOST:WEB_PORT`) в браузере, введите тикер, выберите таймфрейм и
  нажмите «Проанализировать».
- **Telegram-бот** — если задан `TELEGRAM_BOT_TOKEN`, бот сразу начинает
  поллинг; напишите ему `/start` и затем `/analyze SBER`.

Остановить — `Ctrl+C`.

## Тесты

```bash
pip install -e .[dev] --extra-index-url https://opensource.tbank.ru/api/v4/projects/238/packages/pypi/simple
pytest
```

Тесты покрывают чистую логику (без сети к T-Bank): конвертацию величин,
тренд/MACD/скоринг вердикта, уровни поддержки-сопротивления,
Stop-Loss/Take-Profit, метрики облигаций, форматирование ответа бота, рендер
графика в валидный PNG и HTTP-эндпоинты веб-интерфейса (форма, результат,
ошибки).

## Структура

```
src/mysya/
  config.py          загрузка и валидация переменных окружения
  tbank_client.py     обёртка над t_tech.invest.AsyncClient
  analyzer.py          индикаторы (ta) + rule-based скоринг
  chart_builder.py     рендер свечного графика (mplfinance -> PNG bytes)
  service.py           общий пайплайн анализа (используют и bot.py, и web.py)
  bot.py                aiogram-хендлеры (Telegram)
  web.py                FastAPI-приложение (веб-интерфейс)
  templates/            Jinja2-шаблон веб-интерфейса
  main.py               точка входа — запускает бота и веб-сервер вместе
tests/                  pytest-тесты (analyzer, tbank_client, chart_builder, bot, service, web)
```
