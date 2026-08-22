import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

import pandas as pd
from t_tech.invest import (
    AsyncClient,
    CandleInterval,
    GetBondCouponsRequest,
    HistoricCandle,
    InstrumentStatus,
    Quotation,
)
from t_tech.invest.exceptions import AioRequestError
from t_tech.invest.schemas import MoneyValue

REQUEST_TIMEOUT = 15.0

InstrumentType = Literal["share", "bond"]
Timeframe = Literal["D", "W", "1h"]


@dataclass(frozen=True)
class TimeframeConfig:
    interval: "CandleInterval"
    chunk_days: int
    target_candles: int
    max_lookback_days: int


TIMEFRAME_CONFIG: dict[str, TimeframeConfig] = {
    "D": TimeframeConfig(CandleInterval.CANDLE_INTERVAL_DAY, chunk_days=365, target_candles=200, max_lookback_days=400),
    "W": TimeframeConfig(CandleInterval.CANDLE_INTERVAL_WEEK, chunk_days=700, target_candles=220, max_lookback_days=1600),
    "1h": TimeframeConfig(CandleInterval.CANDLE_INTERVAL_HOUR, chunk_days=7, target_candles=200, max_lookback_days=60),
}


def _pick_tradable(instruments, ticker_upper: str):
    """Pick the best instrument among all sharing `ticker_upper`.

    T-Bank returns several instruments per ticker (OTC/foreign duplicates
    with class codes like 37M/BEB/SPEQ that have no real trading history),
    plus the actual exchange-listed one. Prefer the one flagged as tradable
    via the API — falls back to the first match if none are flagged, so an
    unknown/delisted ticker still surfaces a real instrument instead of
    silently returning nothing.
    """
    matches = [i for i in instruments if i.ticker.upper() == ticker_upper]
    if not matches:
        return None
    tradable = [i for i in matches if i.api_trade_available_flag]
    return tradable[0] if tradable else matches[0]


class InstrumentNotFoundError(Exception):
    def __init__(self, ticker: str):
        super().__init__(f"Инструмент «{ticker}» не найден среди акций и облигаций")
        self.ticker = ticker


class NoTradingDataError(Exception):
    def __init__(self, ticker: str):
        super().__init__(f"Нет торговых данных по «{ticker}» за выбранный период")
        self.ticker = ticker


def quotation_to_float(q: Quotation | None) -> float:
    if q is None:
        return 0.0
    return q.units + q.nano / 1e9


def money_to_float(m: MoneyValue | None) -> float:
    if m is None:
        return 0.0
    return m.units + m.nano / 1e9


@dataclass
class InstrumentInfo:
    figi: str
    uid: str
    ticker: str
    name: str
    lot: int
    currency: str
    instrument_type: InstrumentType
    nominal: float | None = None
    maturity_date: datetime | None = None
    coupon_quantity_per_year: int | None = None


@dataclass
class Coupon:
    coupon_date: datetime
    pay_one_bond: float
    coupon_period: int


class TBankClient:
    def __init__(self, token: str):
        self._token = token
        self._client: AsyncClient | None = None
        self._ctx = None

    async def __aenter__(self) -> "TBankClient":
        self._ctx = AsyncClient(self._token)
        self._client = await self._ctx.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._ctx is not None:
            await self._ctx.__aexit__(exc_type, exc, tb)

    async def find_instrument(self, ticker: str) -> InstrumentInfo:
        ticker_upper = ticker.strip().upper()

        shares_resp = await asyncio.wait_for(
            self._client.instruments.shares(instrument_status=InstrumentStatus.INSTRUMENT_STATUS_ALL),
            timeout=REQUEST_TIMEOUT,
        )
        share = _pick_tradable(shares_resp.instruments, ticker_upper)
        if share is not None:
            return InstrumentInfo(
                figi=share.figi,
                uid=share.uid,
                ticker=share.ticker,
                name=share.name,
                lot=share.lot,
                currency=share.currency,
                instrument_type="share",
            )

        bonds_resp = await asyncio.wait_for(
            self._client.instruments.bonds(instrument_status=InstrumentStatus.INSTRUMENT_STATUS_ALL),
            timeout=REQUEST_TIMEOUT,
        )
        bond = _pick_tradable(bonds_resp.instruments, ticker_upper)
        if bond is not None:
            return InstrumentInfo(
                figi=bond.figi,
                uid=bond.uid,
                ticker=bond.ticker,
                name=bond.name,
                lot=bond.lot,
                currency=bond.currency,
                instrument_type="bond",
                nominal=money_to_float(bond.nominal),
                maturity_date=bond.maturity_date,
                coupon_quantity_per_year=bond.coupon_quantity_per_year,
            )

        raise InstrumentNotFoundError(ticker)

    async def get_candles_df(self, figi: str, timeframe: Timeframe, display: str | None = None) -> pd.DataFrame:
        cfg = TIMEFRAME_CONFIG[timeframe]
        now = datetime.now(timezone.utc)
        lookback_start = now - timedelta(days=cfg.max_lookback_days)

        candles: list[HistoricCandle] = []
        chunk_to = now
        while chunk_to > lookback_start and len(candles) < cfg.target_candles:
            chunk_from = max(chunk_to - timedelta(days=cfg.chunk_days), lookback_start)
            try:
                response = await asyncio.wait_for(
                    self._client.market_data.get_candles(
                        figi=figi,
                        from_=chunk_from,
                        to=chunk_to,
                        interval=cfg.interval,
                    ),
                    timeout=REQUEST_TIMEOUT,
                )
            except AioRequestError:
                break
            candles = list(response.candles) + candles
            chunk_to = chunk_from
            await asyncio.sleep(0.2)

        if not candles:
            raise NoTradingDataError(display or figi)

        rows = [
            {
                "time": c.time,
                "open": quotation_to_float(c.open),
                "high": quotation_to_float(c.high),
                "low": quotation_to_float(c.low),
                "close": quotation_to_float(c.close),
                "volume": c.volume,
            }
            for c in candles
            if c.is_complete or c is candles[-1]
        ]
        df = pd.DataFrame(rows).drop_duplicates(subset="time").sort_values("time")
        df = df.set_index("time")
        if df.empty:
            raise NoTradingDataError(figi)
        return df.tail(cfg.target_candles)

    async def get_bond_coupons(self, figi: str) -> list[Coupon]:
        now = datetime.now(timezone.utc)
        try:
            response = await asyncio.wait_for(
                self._client.instruments.get_bond_coupons(
                    request=GetBondCouponsRequest(
                        figi=figi,
                        from_=now,
                        to=now + timedelta(days=370),
                    )
                ),
                timeout=REQUEST_TIMEOUT,
            )
        except AioRequestError:
            return []
        return [
            Coupon(
                coupon_date=c.coupon_date,
                pay_one_bond=money_to_float(c.pay_one_bond),
                coupon_period=c.coupon_period,
            )
            for c in response.events
        ]
