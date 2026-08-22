import asyncio

import pytest

from mysya.moex_client import (
    MoexApiError,
    MoexClient,
    _modified_duration,
)


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        raise RuntimeError(f"unexpected status {self.status_code}")


class FakeHttpxClient:
    """Hand-rolled fake matching this repo's existing pattern (see
    FakeSdkClient in test_tbank_client.py) rather than pulling in a new
    HTTP-mocking dependency. `responses` is a list consumed in order per URL;
    a shorthand single-response-per-call also works via `default`."""

    def __init__(self, responses_by_url: dict[str, list[FakeResponse]] | None = None, default: FakeResponse | None = None):
        self.responses_by_url = responses_by_url or {}
        self.default = default
        self.calls: list[str] = []

    async def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        queue = self.responses_by_url.get(url)
        if queue:
            return queue.pop(0)
        if self.default is not None:
            return self.default
        raise AssertionError(f"no fake response configured for {url}")


def _make_client(fake_httpx: FakeHttpxClient) -> MoexClient:
    client = MoexClient()
    client._client = fake_httpx
    return client


SHARE_URL = "https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/SBER.json"


def _share_payload(last=272.16, cap=5_872_513_333_920.0, status="A"):
    return {
        "securities": {"columns": ["SECID", "STATUS"], "data": [["SBER", status]]},
        "marketdata": {
            "columns": ["SECID", "LAST", "ISSUECAPITALIZATION", "VOLTODAY", "VALTODAY", "TRADINGSTATUS"],
            "data": [["SBER", last, cap, 1587439, 432231686, "T"]],
        },
    }


class TestGetShareSnapshot:
    def test_parses_a_real_shaped_response(self):
        fake = FakeHttpxClient({SHARE_URL: [FakeResponse(200, _share_payload())]})
        client = _make_client(fake)

        snapshot = asyncio.run(client.get_share_snapshot("SBER"))

        assert snapshot is not None
        assert snapshot.last_price == pytest.approx(272.16)
        assert snapshot.market_cap == pytest.approx(5_872_513_333_920.0)
        assert snapshot.trading_status == "T"
        assert snapshot.board_status == "A"

    def test_returns_none_for_unknown_secid(self):
        empty_payload = {
            "securities": {"columns": ["SECID", "STATUS"], "data": []},
            "marketdata": {"columns": ["SECID", "LAST"], "data": []},
        }
        url = "https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/NOPE.json"
        fake = FakeHttpxClient({url: [FakeResponse(200, empty_payload)]})
        client = _make_client(fake)

        assert asyncio.run(client.get_share_snapshot("NOPE")) is None


BOND_TQCB_URL = "https://iss.moex.com/iss/engines/stock/markets/bonds/boards/TQCB/securities/SU26238RMFS4.json"
BOND_TQOB_URL = "https://iss.moex.com/iss/engines/stock/markets/bonds/boards/TQOB/securities/SU26238RMFS4.json"


def _bond_payload():
    sec_cols = [
        "SECID", "FACEVALUE", "FACEUNIT", "ACCRUEDINT", "COUPONVALUE",
        "COUPONPERIOD", "COUPONPERCENT", "NEXTCOUPON", "OFFERDATE",
        "CALLOPTIONDATE", "PUTOPTIONDATE", "MATDATE", "PREVPRICE",
    ]
    sec_row = [
        "SU26238RMFS4", 1000.0, "SUR", 12.34, 33.90,
        182, 6.78, "2026-09-03", "0000-00-00",
        "0000-00-00", "0000-00-00", "2041-05-15", 53.28,
    ]
    return {
        "securities": {"columns": sec_cols, "data": [sec_row]},
        "marketdata": {"columns": ["SECID", "LAST"], "data": [["SU26238RMFS4", 53.334]]},
        "marketdata_yields": {
            "columns": ["SECID", "EFFECTIVEYIELD", "DURATION"],
            "data": [["SU26238RMFS4", 15.6277, 2583]],
        },
    }


class TestGetBondAnalytics:
    def test_parses_real_shaped_response_and_computes_modified_duration(self):
        fake = FakeHttpxClient({BOND_TQCB_URL: [FakeResponse(200, _bond_payload())]})
        client = _make_client(fake)

        view = asyncio.run(client.get_bond_analytics("SU26238RMFS4"))

        assert view is not None
        assert view.board == "TQCB"
        assert view.ytm_pct == pytest.approx(15.6277)
        assert view.macaulay_duration_days == 2583
        assert view.macaulay_duration_years == pytest.approx(2583 / 365)
        assert view.modified_duration_years == pytest.approx(
            _modified_duration(2583 / 365, 15.6277, 182)
        )
        assert view.accrued_interest == pytest.approx(12.34)
        assert view.face_value == pytest.approx(1000.0)
        assert view.maturity_date is not None and view.maturity_date.isoformat() == "2041-05-15"
        assert view.offer_date is None  # "0000-00-00" -> None

    def test_falls_back_to_second_board_when_first_is_empty(self):
        empty = {
            "securities": {"columns": ["SECID"], "data": []},
            "marketdata": {"columns": ["SECID"], "data": []},
            "marketdata_yields": {"columns": ["SECID"], "data": []},
        }
        fake = FakeHttpxClient({
            BOND_TQCB_URL: [FakeResponse(200, empty)],
            BOND_TQOB_URL: [FakeResponse(200, _bond_payload())],
        })
        client = _make_client(fake)

        view = asyncio.run(client.get_bond_analytics("SU26238RMFS4"))

        assert view is not None
        assert view.board == "TQOB"
        assert fake.calls == [BOND_TQCB_URL, BOND_TQOB_URL]

    def test_returns_none_when_neither_board_has_data(self):
        empty = {
            "securities": {"columns": ["SECID"], "data": []},
            "marketdata": {"columns": ["SECID"], "data": []},
            "marketdata_yields": {"columns": ["SECID"], "data": []},
        }
        fake = FakeHttpxClient({
            BOND_TQCB_URL: [FakeResponse(200, empty)],
            BOND_TQOB_URL: [FakeResponse(200, empty)],
        })
        client = _make_client(fake)

        assert asyncio.run(client.get_bond_analytics("SU26238RMFS4")) is None


class TestAmortizationSchedule:
    def test_parses_amortization_events(self):
        url = "https://iss.moex.com/iss/securities/SU26238RMFS4/bondization.json"
        payload = {
            "amortizations": {
                "columns": ["amortdate", "initialfacevalue", "value", "valueprc"],
                "data": [["2041-05-15", 1000.0, 1000.0, 100.0]],
            }
        }
        fake = FakeHttpxClient({url: [FakeResponse(200, payload)]})
        client = _make_client(fake)

        events = asyncio.run(client.get_bond_amortization_schedule("SU26238RMFS4"))

        assert len(events) == 1
        assert events[0].amort_date.isoformat() == "2041-05-15"
        assert events[0].value_paid == pytest.approx(1000.0)
        assert events[0].value_paid_pct == pytest.approx(100.0)


class TestRetryAndErrorHandling:
    def test_retries_on_429_then_succeeds(self, monkeypatch):
        async def instant_sleep(_seconds):
            return None

        monkeypatch.setattr("mysya.moex_client.asyncio.sleep", instant_sleep)

        fake = FakeHttpxClient({
            SHARE_URL: [FakeResponse(429), FakeResponse(200, _share_payload())],
        })
        client = _make_client(fake)

        snapshot = asyncio.run(client.get_share_snapshot("SBER"))

        assert snapshot is not None
        assert len(fake.calls) == 2

    def test_gives_up_after_max_retries_and_public_methods_return_none(self, monkeypatch):
        async def instant_sleep(_seconds):
            return None

        monkeypatch.setattr("mysya.moex_client.asyncio.sleep", instant_sleep)

        fake = FakeHttpxClient(default=FakeResponse(500))
        client = _make_client(fake)

        snapshot = asyncio.run(client.get_share_snapshot("SBER"))

        assert snapshot is None

    def test_get_json_raises_moex_api_error_after_exhausting_retries(self, monkeypatch):
        from mysya.moex_client import _get_json

        async def instant_sleep(_seconds):
            return None

        monkeypatch.setattr("mysya.moex_client.asyncio.sleep", instant_sleep)

        fake = FakeHttpxClient(default=FakeResponse(503))

        async def run():
            with pytest.raises(MoexApiError):
                await _get_json(fake, "https://example.invalid/x")

        asyncio.run(run())


class TestModifiedDuration:
    def test_matches_hand_calculation(self):
        # Macaulay 7.07 years, YTM 15.6277%, semi-annual coupons (182-day period)
        result = _modified_duration(2583 / 365, 15.6277, 182)
        n = 365 / 182
        expected = (2583 / 365) / (1 + (15.6277 / 100) / n)
        assert result == pytest.approx(expected)

    def test_none_when_inputs_missing(self):
        assert _modified_duration(None, 15.0, 182) is None
        assert _modified_duration(7.0, None, 182) is None

    def test_falls_back_to_semiannual_when_coupon_period_missing(self):
        result = _modified_duration(7.0, 10.0, None)
        assert result == pytest.approx(7.0 / (1 + 0.10 / 2))
