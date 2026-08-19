from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from mysya.analyzer import (
    _classify_trend,
    _find_support_resistance,
    _macd_crossover,
    _score_verdict,
    _trade_levels,
    _bond_metrics,
    analyze_instrument,
)
from mysya.tbank_client import Coupon, InstrumentInfo


def make_share() -> InstrumentInfo:
    return InstrumentInfo(
        figi="FIGI", uid="UID", ticker="TEST", name="Test Share", lot=1,
        currency="rub", instrument_type="share",
    )


def make_bond(nominal=1000.0, maturity_in_days=180) -> InstrumentInfo:
    return InstrumentInfo(
        figi="FIGI", uid="UID", ticker="SU00000RMFS0", name="Test Bond", lot=1,
        currency="rub", instrument_type="bond", nominal=nominal,
        maturity_date=datetime.now(timezone.utc) + timedelta(days=maturity_in_days),
        coupon_quantity_per_year=2,
    )


class TestClassifyTrend:
    def test_bullish(self):
        assert _classify_trend(price=110, ema50=105, ema200=100) == "Бычий"

    def test_bearish(self):
        assert _classify_trend(price=90, ema50=95, ema200=100) == "Медвежий"

    def test_flat_when_order_broken(self):
        assert _classify_trend(price=105, ema50=100, ema200=110) == "Флэт"


class TestMacdCrossover:
    def test_bullish_cross(self):
        assert _macd_crossover(prev_macd=-1, prev_signal=0, macd=1, signal=0) == "bullish"

    def test_bearish_cross(self):
        assert _macd_crossover(prev_macd=1, prev_signal=0, macd=-1, signal=0) == "bearish"

    def test_no_cross(self):
        assert _macd_crossover(prev_macd=1, prev_signal=0, macd=2, signal=0) is None


class TestScoreVerdict:
    def test_strong_buy(self):
        score, verdict, reasons = _score_verdict("Бычий", rsi=25, crossover="bullish")
        assert score == 4
        assert verdict == "STRONG BUY"
        assert len(reasons) == 3

    def test_buy(self):
        score, verdict, _ = _score_verdict("Бычий", rsi=50, crossover=None)
        assert score == 2
        assert verdict == "BUY"

    def test_neutral(self):
        score, verdict, reasons = _score_verdict("Флэт", rsi=50, crossover=None)
        assert score == 0
        assert verdict == "NEUTRAL"
        assert reasons == []

    def test_strong_sell(self):
        score, verdict, _ = _score_verdict("Медвежий", rsi=75, crossover="bearish")
        assert score == -4
        assert verdict == "STRONG SELL"

    def test_sell(self):
        score, verdict, _ = _score_verdict("Медвежий", rsi=50, crossover=None)
        assert score == -2
        assert verdict == "SELL"


class TestTradeLevels:
    def test_uses_atr_stop_when_no_support(self):
        levels = _trade_levels(entry=100, atr=2, support=None)
        assert levels.stop_loss == pytest.approx(97.0)
        assert levels.take_profit == pytest.approx(106.0)
        assert levels.risk_reward == pytest.approx(2.0)

    def test_uses_closer_support_when_available(self):
        # support (98) is closer to entry than the ATR stop (97) -> takes precedence
        levels = _trade_levels(entry=100, atr=2, support=98)
        assert levels.stop_loss == pytest.approx(98.0)

    def test_ignores_support_farther_than_atr_stop(self):
        # support (90) is farther than the ATR stop (97) -> ATR stop wins (less risk)
        levels = _trade_levels(entry=100, atr=2, support=90)
        assert levels.stop_loss == pytest.approx(97.0)

    def test_risk_reward_at_least_two(self):
        levels = _trade_levels(entry=100, atr=3, support=None)
        assert levels.risk_reward >= 2.0


class TestSupportResistance:
    def test_finds_isolated_extremes(self):
        n = 21
        lows = [100.0] * n
        highs = [100.0] * n
        lows[5] = 70.0
        highs[15] = 130.0
        df = pd.DataFrame({"low": lows, "high": highs})

        support, resistance = _find_support_resistance(df, current_price=100.0)
        assert support == pytest.approx(70.0)
        assert resistance == pytest.approx(130.0)

    def test_no_support_below_price(self):
        n = 21
        df = pd.DataFrame({"low": [100.0] * n, "high": [100.0] * n})
        support, resistance = _find_support_resistance(df, current_price=50.0)
        assert support is None


class TestBondMetrics:
    def test_premium_and_yield(self):
        bond = make_bond(nominal=1000.0, maturity_in_days=365)
        coupons = [
            Coupon(coupon_date=datetime.now(timezone.utc), pay_one_bond=40.0, coupon_period=182),
            Coupon(coupon_date=datetime.now(timezone.utc), pay_one_bond=40.0, coupon_period=182),
        ]
        metrics = _bond_metrics(price_pct=102.0, instrument=bond, coupons=coupons)
        assert metrics.discount_pct == pytest.approx(2.0)
        market_price = 1000.0 * 102.0 / 100
        assert metrics.current_yield == pytest.approx(80.0 / market_price * 100)
        assert metrics.days_to_maturity is not None and metrics.days_to_maturity > 360

    def test_discount_when_below_par(self):
        bond = make_bond()
        metrics = _bond_metrics(price_pct=95.0, instrument=bond, coupons=[])
        assert metrics.discount_pct == pytest.approx(-5.0)
        assert metrics.current_yield is None


class TestAnalyzeInstrument:
    def test_uptrend_yields_buy_signal(self, uptrend_df):
        result = analyze_instrument(uptrend_df, make_share(), "D")
        assert result.trend == "Бычий"
        assert result.verdict in ("BUY", "STRONG BUY")
        assert result.trade_levels is not None
        assert result.trade_levels.stop_loss < result.close < result.trade_levels.take_profit

    def test_downtrend_yields_sell_signal(self, downtrend_df):
        result = analyze_instrument(downtrend_df, make_share(), "D")
        assert result.trend == "Медвежий"
        assert result.verdict in ("SELL", "STRONG SELL")
        assert result.trade_levels is None

    def test_bond_gets_bond_metrics(self, uptrend_df):
        bond = make_bond()
        result = analyze_instrument(uptrend_df, bond, "D", bond_coupons=[])
        assert result.bond_metrics is not None

    def test_share_has_no_bond_metrics(self, uptrend_df):
        result = analyze_instrument(uptrend_df, make_share(), "D")
        assert result.bond_metrics is None

    def test_rejects_too_few_candles(self):
        short_df = pd.DataFrame(
            {"open": [1] * 10, "high": [1] * 10, "low": [1] * 10, "close": [1] * 10, "volume": [1] * 10}
        )
        with pytest.raises(ValueError):
            analyze_instrument(short_df, make_share(), "D")

    def test_indicator_columns_present(self, uptrend_df):
        result = analyze_instrument(uptrend_df, make_share(), "D")
        for col in ("ema_20", "ema_50", "ema_200", "rsi", "macd", "macd_signal", "bb_upper", "bb_lower", "atr"):
            assert col in result.df.columns
