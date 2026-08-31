"""MOEX ISS client — free, public, no-auth market/bond analytics from the
Moscow Exchange's own Information & Statistics Server (iss.moex.com).

A separate, independent data source from T-Bank Invest API, used to enrich
bond analysis with real exchange-computed analytics (YTM, duration, accrued
coupon interest / НКД, coupon schedule, amortization schedule) that T-Bank's
API doesn't provide at all — verified live against real ISS responses:
GetAssetFundamentals/candles give none of this for bonds. For shares it
mainly duplicates what T-Bank already gives (last price, market cap), so
it's used as a bond-analytics source, not wired into the equity pipeline.

Two related-but-not-identical numbers matter here: MOEX's own `DURATION`
field is Macaulay duration in days; Modified Duration is not provided
directly and is computed from it (a standard, deterministic conversion, not
a re-derivation of duration/YTM from scratch).
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import date

import httpx

logger = logging.getLogger(__name__)

BASE_URL = "https://iss.moex.com/iss"
REQUEST_TIMEOUT = 15.0
MAX_RETRIES = 3
RETRY_BASE_DELAY = 0.5

SHARE_BOARD = "TQBR"
BOND_BOARDS = ("TQCB", "TQOB")  # corporate bonds first, then OFZ (govt)


class MoexApiError(Exception):
    """Raised after exhausting retries against MOEX ISS (429/5xx or a
    transport failure) — never raised for a merely-unknown SECID, which
    MOEX itself reports as 200 OK with an empty data array."""


@dataclass
class ShareSnapshot:
    secid: str
    last_price: float | None
    market_cap: float | None
    volume_today: float | None
    value_today: float | None
    trading_status: str | None
    board_status: str | None


@dataclass
class BondAnalyticsView:
    secid: str
    board: str
    last_price_pct: float | None  # % of face value, MOEX's own quoting convention
    face_value: float | None
    currency: str | None
    ytm_pct: float | None  # EFFECTIVEYIELD
    macaulay_duration_days: int | None
    macaulay_duration_years: float | None
    modified_duration_years: float | None
    accrued_interest: float | None  # НКД
    coupon_value: float | None
    coupon_period_days: int | None
    coupon_percent: float | None
    next_coupon_date: date | None
    offer_date: date | None
    call_option_date: date | None
    put_option_date: date | None
    maturity_date: date | None


@dataclass
class OfzCurvePoint:
    secid: str
    ytm_pct: float
    duration_years: float


@dataclass
class AmortizationEvent:
    amort_date: date
    face_value_before: float
    value_paid: float
    value_paid_pct: float


def _modified_duration(
    macaulay_years: float | None, ytm_pct: float | None, coupon_period_days: int | None
) -> float | None:
    """Modified Duration = Macaulay Duration / (1 + YTM/n), n = coupons/year."""
    if macaulay_years is None or ytm_pct is None:
        return None
    n = 365 / coupon_period_days if coupon_period_days else 2  # fallback: semi-annual
    return macaulay_years / (1 + (ytm_pct / 100) / n)


def _row_dict(block: dict | None) -> dict | None:
    """MOEX ISS's {columns: [...], data: [[...]]} shape -> one dict for the
    first (only) data row, or None if the block is missing/empty."""
    if not block or not block.get("data"):
        return None
    return dict(zip(block["columns"], block["data"][0]))


def _parse_date(value: str | None) -> date | None:
    if not value or value == "0000-00-00":
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


async def _get_json(client: httpx.AsyncClient, url: str, params: dict | None = None) -> dict:
    delay = RETRY_BASE_DELAY
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.get(url, params=params, timeout=REQUEST_TIMEOUT)
        except httpx.TransportError as exc:
            last_exc = exc
        else:
            if response.status_code == 200:
                return response.json()
            if response.status_code == 429 or response.status_code >= 500:
                last_exc = MoexApiError(f"MOEX ISS {response.status_code} for {url}")
            else:
                response.raise_for_status()
        if attempt < MAX_RETRIES - 1:
            await asyncio.sleep(delay)
            delay *= 2
    raise MoexApiError(f"MOEX ISS request failed after {MAX_RETRIES} attempts: {url}") from last_exc


class MoexClient:
    def __init__(self, base_url: str = BASE_URL):
        self._base_url = base_url
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "MoexClient":
        self._client = httpx.AsyncClient()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._client is not None:
            await self._client.aclose()

    async def get_share_snapshot(self, secid: str, board: str = SHARE_BOARD) -> ShareSnapshot | None:
        url = f"{self._base_url}/engines/stock/markets/shares/boards/{board}/securities/{secid}.json"
        try:
            payload = await _get_json(self._client, url)
        except MoexApiError:
            logger.exception("MOEX ISS share snapshot failed for %s", secid)
            return None

        securities = _row_dict(payload.get("securities"))
        marketdata = _row_dict(payload.get("marketdata")) or {}
        if securities is None:
            return None

        return ShareSnapshot(
            secid=secid,
            last_price=marketdata.get("LAST"),
            market_cap=marketdata.get("ISSUECAPITALIZATION"),
            volume_today=marketdata.get("VOLTODAY"),
            value_today=marketdata.get("VALTODAY"),
            trading_status=marketdata.get("TRADINGSTATUS"),
            board_status=securities.get("STATUS"),
        )

    async def get_bond_analytics(
        self, secid: str, boards: tuple[str, ...] = BOND_BOARDS
    ) -> BondAnalyticsView | None:
        """Tries each board in turn (corporate TQCB, then OFZ TQOB) since a
        bond's board isn't known upfront from just its ticker."""
        for board in boards:
            view = await self._get_bond_analytics_for_board(secid, board)
            if view is not None:
                return view
        return None

    async def _get_bond_analytics_for_board(self, secid: str, board: str) -> BondAnalyticsView | None:
        url = f"{self._base_url}/engines/stock/markets/bonds/boards/{board}/securities/{secid}.json"
        try:
            payload = await _get_json(self._client, url)
        except MoexApiError:
            logger.exception("MOEX ISS bond analytics failed for %s (%s)", secid, board)
            return None

        securities = _row_dict(payload.get("securities"))
        yields = _row_dict(payload.get("marketdata_yields")) or {}
        marketdata = _row_dict(payload.get("marketdata")) or {}
        if securities is None:
            return None

        duration_days = yields.get("DURATION")
        ytm = yields.get("EFFECTIVEYIELD")
        coupon_period = securities.get("COUPONPERIOD")
        macaulay_years = duration_days / 365 if duration_days is not None else None

        return BondAnalyticsView(
            secid=secid,
            board=board,
            last_price_pct=marketdata.get("LAST") if marketdata.get("LAST") is not None else securities.get("PREVPRICE"),
            face_value=securities.get("FACEVALUE"),
            currency=securities.get("FACEUNIT"),
            ytm_pct=ytm,
            macaulay_duration_days=duration_days,
            macaulay_duration_years=macaulay_years,
            modified_duration_years=_modified_duration(macaulay_years, ytm, coupon_period),
            accrued_interest=securities.get("ACCRUEDINT"),
            coupon_value=securities.get("COUPONVALUE"),
            coupon_period_days=coupon_period,
            coupon_percent=securities.get("COUPONPERCENT"),
            next_coupon_date=_parse_date(securities.get("NEXTCOUPON")),
            offer_date=_parse_date(securities.get("OFFERDATE")),
            call_option_date=_parse_date(securities.get("CALLOPTIONDATE")),
            put_option_date=_parse_date(securities.get("PUTOPTIONDATE")),
            maturity_date=_parse_date(securities.get("MATDATE")),
        )

    async def get_bond_amortization_schedule(self, secid: str) -> list[AmortizationEvent]:
        url = f"{self._base_url}/securities/{secid}/bondization.json"
        try:
            payload = await _get_json(self._client, url, params={"iss.only": "amortizations"})
        except MoexApiError:
            logger.exception("MOEX ISS amortization schedule failed for %s", secid)
            return []

        block = payload.get("amortizations") or {}
        columns = block.get("columns", [])
        events = []
        for row in block.get("data", []):
            item = dict(zip(columns, row))
            amort_date = _parse_date(item.get("amortdate"))
            if amort_date is None:
                continue
            events.append(
                AmortizationEvent(
                    amort_date=amort_date,
                    face_value_before=item.get("initialfacevalue") or 0.0,
                    value_paid=item.get("value") or 0.0,
                    value_paid_pct=item.get("valueprc") or 0.0,
                )
            )
        return events

    async def get_ofz_curve(self, board: str = "TQOB") -> list[OfzCurvePoint]:
        """Real OFZ (Russian govt bond) yield curve, built from every
        currently-traded issue on `board` — used as the risk-free benchmark
        for corporate-bond G-spread. Genuine live market data (verified: ~90
        issues), not a fabricated or modeled curve; sorted by duration for
        interpolation.
        """
        url = f"{self._base_url}/engines/stock/markets/bonds/boards/{board}/securities.json"
        try:
            payload = await _get_json(self._client, url, params={"iss.only": "marketdata_yields"})
        except MoexApiError:
            logger.exception("MOEX ISS OFZ curve fetch failed (board=%s)", board)
            return []

        block = payload.get("marketdata_yields") or {}
        columns = block.get("columns", [])
        points: list[OfzCurvePoint] = []
        for row in block.get("data", []):
            item = dict(zip(columns, row))
            ytm = item.get("EFFECTIVEYIELD")
            duration_days = item.get("DURATION")
            secid = item.get("SECID")
            if ytm is None or not duration_days or not secid:
                continue
            points.append(OfzCurvePoint(secid=secid, ytm_pct=ytm, duration_years=duration_days / 365))
        return sorted(points, key=lambda p: p.duration_years)
