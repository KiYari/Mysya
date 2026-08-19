import pytest
from t_tech.invest import Quotation
from t_tech.invest.schemas import MoneyValue

from mysya.tbank_client import (
    TIMEFRAME_CONFIG,
    InstrumentNotFoundError,
    NoTradingDataError,
    money_to_float,
    quotation_to_float,
)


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
        # EMA200 needs enough history — spec requires at least 120-200 candles
        for cfg in TIMEFRAME_CONFIG.values():
            assert cfg.target_candles >= 120


class TestErrors:
    def test_instrument_not_found_message_contains_ticker(self):
        exc = InstrumentNotFoundError("SBER")
        assert "SBER" in str(exc)
        assert exc.ticker == "SBER"

    def test_no_trading_data_message_contains_ticker(self):
        exc = NoTradingDataError("SU26238RMFS4")
        assert "SU26238RMFS4" in str(exc)
