from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple
import pandas as pd
from tinkoff.invest import (
    AsyncClient,
    CandleInterval,
    Quotation,
)
from tinkoff.invest.utils import quotation_to_decimal


def cast_money(quotation: Quotation) -> float:
    """Конвертация Quotation/MoneyValue в float."""
    if quotation is None:
        return 0.0
    return float(quotation_to_decimal(quotation))


TIMEFRAME_MAP = {
    "1M": (CandleInterval.CANDLE_INTERVAL_1_MIN, timedelta(days=2)),
    "5M": (CandleInterval.CANDLE_INTERVAL_5_MIN, timedelta(days=7)),
    "15M": (CandleInterval.CANDLE_INTERVAL_15_MIN, timedelta(days=20)),
    "1H": (CandleInterval.CANDLE_INTERVAL_HOUR, timedelta(days=60)),
    "4H": (CandleInterval.CANDLE_INTERVAL_4_HOUR, timedelta(days=180)),
    "D": (CandleInterval.CANDLE_INTERVAL_DAY, timedelta(days=365)),
    "1D": (CandleInterval.CANDLE_INTERVAL_DAY, timedelta(days=365)),
    "W": (CandleInterval.CANDLE_INTERVAL_WEEK, timedelta(days=365 * 3)),
}


class TBankService:
    def __init__(self, token: str):
        self.token = token

    async def find_instrument(self, ticker: str) -> Optional[dict]:
        """
        Поиск инструмента по тикеру:
        Сначала среди акций, затем среди облигаций.
        """
        ticker_upper = ticker.strip().upper()
        async with AsyncClient(self.token) as client:
            # 1. Поиск в акциях
            shares_response = await client.instruments.shares()
            for share in shares_response.instruments:
                if share.ticker.upper() == ticker_upper:
                    return {
                        "figi": share.figi,
                        "uid": share.uid,
                        "name": share.name,
                        "ticker": share.ticker,
                        "class_code": share.class_code,
                        "currency": share.currency.upper(),
                        "lot": share.lot,
                        "type": "Акция",
                    }

            # 2. Поиск в облигациях
            bonds_response = await client.instruments.bonds()
            for bond in bonds_response.instruments:
                if bond.ticker.upper() == ticker_upper:
                    return {
                        "figi": bond.figi,
                        "uid": bond.uid,
                        "name": bond.name,
                        "ticker": bond.ticker,
                        "class_code": bond.class_code,
                        "currency": bond.currency.upper(),
                        "lot": bond.lot,
                        "type": "Облигация",
                    }

        return None

    async def get_candles_df(
        self,
        figi: str,
        timeframe_str: str = "1D",
        target_count: int = 180,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Загружает свечи и конвертирует их в pandas.DataFrame.
        Возвращает (DataFrame, нормализованный_таймфрейм).
        """
        tf_key = timeframe_str.strip().upper()
        if tf_key not in TIMEFRAME_MAP:
            tf_key = "1D"

        interval, lookback = TIMEFRAME_MAP[tf_key]
        now_dt = datetime.now(timezone.utc)
        from_dt = now_dt - lookback

        candles = []
        async with AsyncClient(self.token) as client:
            async for candle in client.get_all_candles(
                figi=figi,
                from_=from_dt,
                to=now_dt,
                interval=interval,
            ):
                candles.append(candle)

        if not candles:
            return pd.DataFrame(), tf_key

        data = []
        for c in candles:
            data.append({
                "time": c.time,
                "open": cast_money(c.open),
                "high": cast_money(c.high),
                "low": cast_money(c.low),
                "close": cast_money(c.close),
                "volume": c.volume,
            })

        df = pd.DataFrame(data)
        df.sort_values(by="time", inplace=True)
        df.reset_index(drop=True, inplace=True)

        # Оставляем нужное количество свечей
        if len(df) > target_count:
            df = df.iloc[-target_count:].copy().reset_index(drop=True)

        return df, tf_key
