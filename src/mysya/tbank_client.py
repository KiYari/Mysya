import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

import pandas as pd
from t_tech.invest import (
    AsyncClient,
    CandleInterval,
    GetAssetFundamentalsRequest,
    HistoricCandle,
    InstrumentStatus,
    Quotation,
)
from t_tech.invest.exceptions import AioRequestError
from t_tech.invest.schemas import (
    ConsensusForecastsItem,
    GetConsensusForecastsRequest,
    MoneyValue,
    Page,
    StatisticResponse,
)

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

# IMOEX index uid, used as the intermarket benchmark for MOEX shares. Resolved
# once via the (deprecated but functional) instruments.indicatives() call and
# hardcoded here to avoid an extra request on every analysis. Indices aren't
# found via find_instrument() (shares()/bonds() only), and get_candles needs
# instrument_id for them — figi alone returns NOT_FOUND.
IMOEX_UID = "4821c9aa-36e8-4743-b37c-861e58581b25"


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
    asset_uid: str | None = None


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
                asset_uid=share.asset_uid or None,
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
        return await self._fetch_candles_df(timeframe, display=display or figi, figi=figi)

    async def get_benchmark_df(self, timeframe: Timeframe) -> pd.DataFrame | None:
        """IMOEX index candles for the intermarket trend-filter model.

        Returns None on any failure — the benchmark is optional context, so
        callers must skip the intermarket model rather than fail the whole
        analysis over it.
        """
        try:
            return await self._fetch_candles_df(timeframe, display="IMOEX", instrument_id=IMOEX_UID)
        except (NoTradingDataError, AioRequestError, asyncio.TimeoutError):
            return None

    async def _fetch_candles_df(
        self, timeframe: Timeframe, *, display: str, figi: str = "", instrument_id: str = ""
    ) -> pd.DataFrame:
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
                        instrument_id=instrument_id,
                        from_=chunk_from,
                        to=chunk_to,
                        interval=cfg.interval,
                    ),
                    timeout=REQUEST_TIMEOUT,
                )
            except (AioRequestError, asyncio.TimeoutError):
                break
            candles = list(response.candles) + candles
            chunk_to = chunk_from
            await asyncio.sleep(0.2)

        if not candles:
            raise NoTradingDataError(display)

        rows = [
            {
                "time": c.time,
                "open": quotation_to_float(c.open),
                "high": quotation_to_float(c.high),
                "low": quotation_to_float(c.low),
                "close": quotation_to_float(c.close),
                "volume": c.volume,
                # Real exchange-reported aggressor-side volumes (not derived
                # from OHLC) — used by the order-flow / cumulative-delta
                # model. Zero for indices like IMOEX, which have no traded
                # volume of their own.
                "volume_buy": c.volume_buy,
                "volume_sell": c.volume_sell,
            }
            for c in candles
            if c.is_complete or c is candles[-1]
        ]
        df = pd.DataFrame(rows).drop_duplicates(subset="time").sort_values("time")
        df = df.set_index("time")
        if df.empty:
            raise NoTradingDataError(display)
        return df.tail(cfg.target_candles)

    async def get_bond_coupons(self, figi: str) -> list[Coupon]:
        now = datetime.now(timezone.utc)
        try:
            response = await asyncio.wait_for(
                self._client.instruments.get_bond_coupons(
                    figi=figi,
                    from_=now,
                    to=now + timedelta(days=370),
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

    async def get_asset_fundamentals(self, asset_uid: str) -> StatisticResponse | None:
        """Raw T-Bank fundamentals (P/E, ROE, debt ratios, ...) for one asset.

        Returns None on any failure — fundamentals are supplementary
        context, never required for the main technical analysis to succeed.
        """
        try:
            response = await asyncio.wait_for(
                self._client.instruments.get_asset_fundamentals(
                    GetAssetFundamentalsRequest(assets=[asset_uid])
                ),
                timeout=REQUEST_TIMEOUT,
            )
        except (AioRequestError, asyncio.TimeoutError):
            return None
        return response.fundamentals[0] if response.fundamentals else None

    async def get_consensus_forecast(self, asset_uid: str) -> ConsensusForecastsItem | None:
        """Analyst consensus (target price, buy/hold/sell counts) for one asset.

        The API has no per-asset filter — it's paged over the whole
        ~130-item covered-universe (verified live), so one large page
        covers everything in a single call. Returns None on any failure or
        if this asset simply isn't covered by analysts.
        """
        try:
            response = await asyncio.wait_for(
                self._client.instruments.get_consensus_forecasts(
                    GetConsensusForecastsRequest(paging=Page(limit=1000, page_number=0))
                ),
                timeout=REQUEST_TIMEOUT,
            )
        except (AioRequestError, asyncio.TimeoutError):
            return None
        return next((item for item in response.items if item.asset_uid == asset_uid), None)
