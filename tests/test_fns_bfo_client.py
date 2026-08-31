import asyncio

from mysya.fns_bfo_client import TICKER_TO_INN, FnsBfoClient


class FakeResponse:
    def __init__(self, status_code: int, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        raise RuntimeError(f"unexpected status {self.status_code}")


class FakeHttpxClient:
    """Hand-rolled fake matching this repo's existing pattern (see
    FakeHttpxClient in test_moex_client.py) — `responses_by_url` is a list
    consumed in order per URL."""

    def __init__(self, responses_by_url=None):
        self.responses_by_url = responses_by_url or {}
        self.calls: list[str] = []

    async def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        queue = self.responses_by_url.get(url)
        if queue:
            return queue.pop(0)
        raise AssertionError(f"no fake response configured for {url}")


def _make_client(fake_httpx: FakeHttpxClient) -> FnsBfoClient:
    client = FnsBfoClient()
    client._client = fake_httpx
    return client


SEARCH_URL = "https://bo.nalog.gov.ru/advanced-search/organizations"
BFO_URL = "https://bo.nalog.gov.ru/nbo/organizations/6622458/bfo/"


def _search_payload(content):
    return {"content": content}


def _org_row(org_id=6622458, short_name='ПАО "ГАЗПРОМ"'):
    return {"id": org_id, "inn": "7736050003", "shortName": short_name}


def _bfo_record(period="2025", net_income=11284564.0, equity=16432222886.0):
    return {
        "id": 26949059,
        "period": period,
        "typeCorrections": [
            {
                "type": 12,
                "correction": {
                    "balance": {"current1300": equity},
                    "financialResult": {"current2400": net_income},
                },
            }
        ],
    }


class TestGetRasFinancials:
    def test_returns_none_immediately_for_a_ticker_with_no_inn_mapping(self):
        fake = FakeHttpxClient()
        client = _make_client(fake)

        result = asyncio.run(client.get_ras_financials("UNKNOWNTICKER"))

        assert result is None
        assert fake.calls == []  # no HTTP calls at all

    def test_returns_none_when_organization_search_is_empty(self):
        fake = FakeHttpxClient({SEARCH_URL: [FakeResponse(200, _search_payload([]))]})
        client = _make_client(fake)

        result = asyncio.run(client.get_ras_financials("GAZP"))

        assert result is None

    def test_returns_none_when_no_bfo_records_exist(self):
        fake = FakeHttpxClient(
            {
                SEARCH_URL: [FakeResponse(200, _search_payload([_org_row()]))],
                BFO_URL: [FakeResponse(200, [])],
            }
        )
        client = _make_client(fake)

        result = asyncio.run(client.get_ras_financials("GAZP"))

        assert result is None

    def test_parses_a_real_shaped_response(self):
        fake = FakeHttpxClient(
            {
                SEARCH_URL: [FakeResponse(200, _search_payload([_org_row()]))],
                BFO_URL: [FakeResponse(200, [_bfo_record()])],
            }
        )
        client = _make_client(fake)

        result = asyncio.run(client.get_ras_financials("GAZP"))

        assert result is not None
        assert result.ticker == "GAZP"
        assert result.inn == TICKER_TO_INN["GAZP"]
        assert result.company_name == 'ПАО "ГАЗПРОМ"'
        assert result.period == "2025"
        assert result.net_income_rub == 11284564.0 * 1000
        assert result.equity_rub == 16432222886.0 * 1000

    def test_picks_the_latest_period_among_several(self):
        fake = FakeHttpxClient(
            {
                SEARCH_URL: [FakeResponse(200, _search_payload([_org_row()]))],
                BFO_URL: [
                    FakeResponse(
                        200,
                        [
                            _bfo_record(period="2023", net_income=1.0, equity=1.0),
                            _bfo_record(period="2025", net_income=2.0, equity=2.0),
                            _bfo_record(period="2024", net_income=3.0, equity=3.0),
                        ],
                    )
                ],
            }
        )
        client = _make_client(fake)

        result = asyncio.run(client.get_ras_financials("GAZP"))

        assert result.period == "2025"
        assert result.net_income_rub == 2000.0

    def test_swallows_exhausted_retries_and_returns_none(self):
        fake = FakeHttpxClient({SEARCH_URL: [FakeResponse(500) for _ in range(3)]})
        client = _make_client(fake)

        result = asyncio.run(client.get_ras_financials("GAZP"))  # must not raise

        assert result is None

    def test_ticker_lookup_is_case_insensitive(self):
        fake = FakeHttpxClient(
            {
                SEARCH_URL: [FakeResponse(200, _search_payload([_org_row()]))],
                BFO_URL: [FakeResponse(200, [_bfo_record()])],
            }
        )
        client = _make_client(fake)

        result = asyncio.run(client.get_ras_financials("gazp"))

        assert result is not None
        assert result.ticker == "gazp"
