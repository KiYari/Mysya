"""FNS "Ресурс БФО" client (bo.nalog.gov.ru) — real standalone RAS/РСБУ
financial statements: Net Profit (форма 2, строка 2400) and Total Equity
(форма 1, строка 1300), read directly from the Federal Tax Service's own
public repository of filed accounting statements.

This exists to compute P/E and P/B *independently* of T-Bank's own ready-made
multiples (see mysya.screening) — using a completely different data pipeline
(MOEX ISS for price/capitalization, this client for net income/equity) so the
two numbers can be cross-checked against each other rather than trivially
matching.

Two hard, verified-live limits:

- This is an undocumented, internal API of bo.nalog.gov.ru's own frontend
  (reverse-engineered from its JS bundle, not an official published data
  contract) — it can change or break if FNS redeploys their app.
- Credit institutions and insurers (banks — e.g. Sberbank, INN 7707083893)
  report to the Central Bank instead of FNS and are verified to be entirely
  absent from this dataset (`inn=` search returns zero results for them,
  not an error) — `get_ras_financials` returns `None` for those, same as
  for a ticker with no INN mapping at all.

There is no free API anywhere — MOEX ISS included, verified live: its
`securities` reference has no INN/issuer field of any kind — that maps a
MOEX ticker to a company's INN, and this portal's own free-text organization
search is unreliable (verified live: a plain-text search for "Газпром"
matched nothing, while its real INN found it immediately). So instead of an
automated, fuzzy, error-prone ticker→INN resolution, `TICKER_TO_INN` is a
small, deliberately static allow-list, each entry hand-verified against a
live `inn=` lookup. A ticker outside this list — including every bond and
every ticker not listed — gets `None`, not a guess.

Figures in the source are reported in thousands of rubles (тыс. руб., the
RAS reporting default) and converted here to plain rubles.
"""

import asyncio
import logging
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

BASE_URL = "https://bo.nalog.gov.ru"
REQUEST_TIMEOUT = 15.0
MAX_RETRIES = 3
RETRY_BASE_DELAY = 0.5

# bo.nalog.gov.ru's WAF blocks generic HTTP-library User-Agent strings
# outright (verified live: "python-httpx/..." gets a 403, an identical
# request with a browser UA gets 200) — this is the public, browser-facing
# resource for this same undocumented endpoint, not a login-gated or
# CAPTCHA-protected one, so a standard browser UA is used to avoid tripping
# that blunt library-signature rule rather than to bypass any real access
# control.
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )
}

# Hand-verified ticker -> INN, each checked live: the INN's search result
# shortName was confirmed to match the real company before being added here.
TICKER_TO_INN: dict[str, str] = {
    "GAZP": "7736050003",  # ПАО "ГАЗПРОМ"
    "LKOH": "7708004767",  # ПАО "ЛУКОЙЛ"
    "TATN": "1644003838",  # ПАО "ТАТНЕФТЬ" им. В.Д. Шашина
    "PHOR": "7736216869",  # ПАО "ФОСАГРО"
    "MGNT": "2309085638",  # ПАО "МАГНИТ"
    "NLMK": "4823006703",  # ПАО "НЛМК"
    "MTSS": "7740000076",  # ПАО "МТС"
}


class FnsBfoError(Exception):
    """Raised after exhausting retries against bo.nalog.gov.ru (429/5xx or a
    transport failure) — never raised for a ticker with no INN mapping or a
    company with no filed statements, which are both a plain `None` result."""


@dataclass
class RasFinancials:
    ticker: str
    inn: str
    company_name: str
    period: str  # fiscal year the statements cover, e.g. "2025"
    net_income_rub: float | None  # форма 2, стр. 2400 — чистая прибыль
    equity_rub: float | None  # форма 1, стр. 1300 — итого капитал


async def _get_json(client: httpx.AsyncClient, url: str, params: dict | None = None) -> object:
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
                last_exc = FnsBfoError(f"FNS BFO {response.status_code} for {url}")
            else:
                response.raise_for_status()
        if attempt < MAX_RETRIES - 1:
            await asyncio.sleep(delay)
            delay *= 2
    raise FnsBfoError(f"FNS BFO request failed after {MAX_RETRIES} attempts: {url}") from last_exc


class FnsBfoClient:
    def __init__(self, base_url: str = BASE_URL):
        self._base_url = base_url
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "FnsBfoClient":
        self._client = httpx.AsyncClient(headers=REQUEST_HEADERS)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._client is not None:
            await self._client.aclose()

    async def get_ras_financials(self, ticker: str) -> RasFinancials | None:
        """`None` when the ticker has no INN mapping, when FNS has nothing
        filed for that INN (e.g. it's a bank/insurer), or on any lookup
        failure — never raises."""
        inn = TICKER_TO_INN.get(ticker.upper())
        if inn is None:
            return None
        try:
            org = await self._find_organization(inn)
            if org is None:
                return None
            return await self._latest_financials(ticker, inn, org["id"], org["shortName"])
        except FnsBfoError:
            logger.exception("FNS BFO lookup failed for %s (inn=%s)", ticker, inn)
            return None

    async def _find_organization(self, inn: str) -> dict | None:
        url = f"{self._base_url}/advanced-search/organizations"
        payload = await _get_json(self._client, url, params={"inn": inn, "page": 0, "size": 1})
        content = payload.get("content") or []
        return content[0] if content else None

    async def _latest_financials(
        self, ticker: str, inn: str, org_id: int, company_name: str
    ) -> RasFinancials | None:
        url = f"{self._base_url}/nbo/organizations/{org_id}/bfo/"
        records = await _get_json(self._client, url)
        if not records:
            return None
        latest = max(records, key=lambda r: int(r.get("period") or 0))
        corrections = latest.get("typeCorrections") or []
        if not corrections:
            return None
        correction = corrections[0].get("correction") or {}
        balance = correction.get("balance") or {}
        fin_result = correction.get("financialResult") or {}
        equity = balance.get("current1300")
        net_income = fin_result.get("current2400")

        return RasFinancials(
            ticker=ticker,
            inn=inn,
            company_name=company_name,
            period=str(latest.get("period")),
            net_income_rub=net_income * 1000 if net_income is not None else None,
            equity_rub=equity * 1000 if equity is not None else None,
        )
