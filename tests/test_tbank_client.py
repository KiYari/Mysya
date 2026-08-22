import asyncio

import pytest
from t_tech.invest import Quotation
from t_tech.invest.schemas import MoneyValue

from mysya.tbank_client import (
    TIMEFRAME_CONFIG,
    InstrumentNotFoundError,
    NoTradingDataError,
    TBankClient,
    _pick_tradable,
    money_to_float,
    quotation_to_float,
)


class FakeInstrument:
    def __init__(self, ticker: str, figi: str, api_trade_available_flag: bool):
        self.ticker = ticker
        self.figi = figi
        self.api_trade_available_flag = api_trade_available_flag


class TestQuotationToFloat:
    def test_none_is_zero(self):
        assert quotation_to_float(None) == 0.0

    def test_combines_units_and_nano(self):
        q = Quotation(units=100, nano=500_000_000)
        assert quotation_to_float(q) == pytest.approx(100.5)

    def test_zero(self):
        assert quotation_to_float(Quotation(units=0, nano=0)) == 0.0


class TestMoneyToFloat:
    def test_none_is_zero(self):
        assert money_to_float(None) == 0.0

    def test_combines_units_and_nano(self):
        m = MoneyValue(currency="rub", units=1000, nano=250_000_000)
        assert money_to_float(m) == pytest.approx(1000.25)


class TestTimeframeConfig:
    def test_all_supported_timeframes_present(self):
        assert set(TIMEFRAME_CONFIG.keys()) == {"D", "W", "1h"}

    def test_target_candles_meet_minimum_for_indicators(self):
        # analyzer.py computes EMA200 — a timeframe that keeps fewer candles
        # than that leaves EMA200 all-NaN (crashes chart rendering; see
        # test_chart_builder's all-NaN-column test for the offline repro).
        for cfg in TIMEFRAME_CONFIG.values():
            assert cfg.target_candles >= 200


class TestPickTradable:
    def test_prefers_tradable_instrument_among_duplicates(self):
        # T-Bank returns multiple instruments per ticker (OTC/foreign
        # duplicates with no real trading history) alongside the real
        # exchange-listed one — must not just grab the first match.
        instruments = [
            FakeInstrument("SBER", "TCS019029540", api_trade_available_flag=False),
            FakeInstrument("SBER", "TCS704730N88", api_trade_available_flag=False),
            FakeInstrument("SBER", "BBG004730N88", api_trade_available_flag=True),
            FakeInstrument("SBER", "TCS109029540", api_trade_available_flag=False),
        ]
        picked = _pick_tradable(instruments, "SBER")
        assert picked.figi == "BBG004730N88"

    def test_falls_back_to_first_match_when_none_tradable(self):
        instruments = [
            FakeInstrument("XYZ", "FIGI1", api_trade_available_flag=False),
            FakeInstrument("XYZ", "FIGI2", api_trade_available_flag=False),
        ]
        picked = _pick_tradable(instruments, "XYZ")
        assert picked.figi == "FIGI1"

    def test_returns_none_when_no_ticker_match(self):
        instruments = [FakeInstrument("SBER", "FIGI1", api_trade_available_flag=True)]
        assert _pick_tradable(instruments, "GAZP") is None

    def test_ticker_match_is_case_insensitive(self):
        instruments = [FakeInstrument("SBER", "FIGI1", api_trade_available_flag=True)]
        assert _pick_tradable(instruments, "sber".upper()) is not None


class FakeBondCouponsResponse:
    def __init__(self, events):
        self.events = events


class FakeInstrumentsService:
    def __init__(self):
        self.calls = []

    async def get_bond_coupons(self, *, figi, from_, to, instrument_id=""):
        # Signature deliberately matches the real (keyword-only) SDK method —
        # a `request=SomeRequest(...)` call shape raises TypeError here, same
        # as it did against the real SDK.
        self.calls.append({"figi": figi, "from_": from_, "to": to})
        return FakeBondCouponsResponse(events=[])


class FakeSdkClient:
    def __init__(self):
        self.instruments = FakeInstrumentsService()


class TestGetBondCoupons:
    def test_calls_sdk_with_matching_keyword_signature(self):
        # Regression test: get_bond_coupons() used to call the SDK with
        # `request=GetBondCouponsRequest(...)`, but the installed SDK takes
        # figi/from_/to as direct keyword args. That raised an uncaught
        # TypeError in production despite the mocked test suite passing.
        client = TBankClient(token="fake-token")
        client._client = FakeSdkClient()

        coupons = asyncio.run(client.get_bond_coupons("BBG011FJ4HS6"))

        assert coupons == []
        assert client._client.instruments.calls[0]["figi"] == "BBG011FJ4HS6"


class TestErrors:
    def test_instrument_not_found_message_contains_ticker(self):
        exc = InstrumentNotFoundError("SBER")
        assert "SBER" in str(exc)
        assert exc.ticker == "SBER"

    def test_no_trading_data_message_contains_ticker(self):
        exc = NoTradingDataError("SU26238RMFS4")
        assert "SU26238RMFS4" in str(exc)
