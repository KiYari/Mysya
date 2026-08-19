# Mysya

Асинхронный Telegram-бот на `aiogram 3.x` для технического анализа акций и
облигаций через официальный T-Bank Invest API.

## Возможности

- `/analyze <TICKER> [D|W|1h]` — свечной график (EMA 20/50/200, полосы
  Боллинджера, RSI) + текстовый разбор: тренд, RSI, MACD, уровни
  поддержки/сопротивления, вердикт (`STRONG BUY` … `STRONG SELL`),
  Stop-Loss/Take-Profit.
- Работает и с акциями (`SBER`), и с облигациями (`SU26238RMFS4`) — для
  облигаций дополнительно считается дисконт/премия к номиналу и текущая
  доходность.

## Установка

Официальный SDK T-Bank Invest API (`t-tech-investments`, наследник
`tinkoff-investments`) не публикуется на публичном PyPI — он ставится из
приватного индекса T-Bank. Эта ссылка уже указана первой строкой в
`requirements.txt`, поэтому достаточно обычного `pip install`:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Импортируется пакет как `t_tech.invest` (а не `tinkoff.invest` — это старое,
снятое с публикации имя).

Заполните `.env`:

```
TELEGRAM_BOT_TOKEN=токен от @BotFather
TBANK_TOKEN=токен T-Bank Invest API (https://www.tbank.ru/invest/settings/api/)
```

## Запуск

```bash
python -m mysya.main
```

## Тесты

```bash
pip install -e .[dev] --extra-index-url https://opensource.tbank.ru/api/v4/projects/238/packages/pypi/simple
pytest
```

Тесты покрывают чистую логику (без сети): конвертацию величин, тренд/MACD/
скоринг вердикта, уровни поддержки-сопротивления, Stop-Loss/Take-Profit,
метрики облигаций, форматирование ответа бота и рендер графика в валидный PNG.

## Структура

```
src/mysya/
  config.py        загрузка и валидация переменных окружения
  tbank_client.py  обёртка над t_tech.invest.AsyncClient
  analyzer.py       индикаторы (ta) + rule-based скоринг
  chart_builder.py  рендер свечного графика (mplfinance -> PNG bytes)
  bot.py            aiogram-хендлеры
  main.py           точка входа
tests/              pytest-тесты (analyzer, tbank_client, chart_builder, bot)
```
