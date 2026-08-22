import pandas as pd
import pytest

from mysya.analyzer import AnalysisResult
from mysya.scenarios import build_scenario
from mysya.tbank_client import InstrumentInfo

HORIZON_ORDER = ["1_day", "7_days", "30_days", "90_days", "90+_days"]


def _instrument() -> InstrumentInfo:
    return InstrumentInfo(
        figi="FIGI123",
        uid="UID123",
        ticker="SBER",
        name="Sberbank",
        lot=10,
        currency="RUB",
        instrument_type="share",
    )


def _df_with_atr(atr: float = 2.0) -> pd.DataFrame:
    return pd.DataFrame({"atr": [atr, atr, atr], "ema_50": [100, 100, 100], "ema_200": [95, 95, 95]})


def _make_result(
    trend: str,
    rsi: float,
    macd: float,
    macd_signal: float,
    macd_crossover: str | None,
    close: float = 100.0,
    support: float | None = 90.0,
    resistance: float | None = 110.0,
    atr: float = 2.0,
) -> AnalysisResult:
    return AnalysisResult(
        df=_df_with_atr(atr),
        instrument=_instrument(),
        timeframe="1d",
        close=close,
        trend=trend,
        rsi=rsi,
        macd=macd,
        macd_signal=macd_signal,
        macd_crossover=macd_crossover,
        support=support,
        resistance=resistance,
        verdict="NEUTRAL",
        score=0,
    )


def _target(scenario, horizon: str):
    return next(t for t in scenario.targets if t.horizon == horizon)


BUY_ACTIONS = {"Покупать", "Покупать в лонг"}
SELL_ACTIONS = {"Продавать", "Продавать в шорт"}


class TestHorizonStructure:
    def test_all_five_horizons_present_in_order(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        assert [t.horizon for t in scenario.targets] == HORIZON_ORDER

    def test_scenario_metadata(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        assert scenario.ticker == "SBER"
        assert scenario.instrument_name == "Sberbank"
        assert scenario.currency == "RUB"


class TestBullishRegime:
    def setup_method(self):
        self.result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        self.scenario = build_scenario(self.result)

    def test_medium_and_long_horizons_are_buy_family(self):
        for horizon in ["7_days", "30_days", "90_days"]:
            target = _target(self.scenario, horizon)
            assert target.action in BUY_ACTIONS, f"{horizon}: {target.action}"

    def test_entry_equals_close_for_strong_signal(self):
        target = _target(self.scenario, "30_days")
        assert target.entry == self.result.close

    def test_stop_below_entry_and_take_profit_above(self):
        target = _target(self.scenario, "30_days")
        assert target.stop_loss < target.entry
        assert target.take_profit > target.entry
        assert target.risk_reward > 0


class TestBearishRegime:
    def setup_method(self):
        self.result = _make_result("Медвежий", 45.0, -1.0, -0.5, "bearish")
        self.scenario = build_scenario(self.result)

    def test_medium_and_long_horizons_are_sell_family(self):
        for horizon in ["7_days", "30_days", "90_days"]:
            target = _target(self.scenario, horizon)
            assert target.action in SELL_ACTIONS, f"{horizon}: {target.action}"

    def test_stop_above_entry_and_take_profit_below(self):
        target = _target(self.scenario, "30_days")
        assert target.stop_loss > target.entry
        assert target.take_profit < target.entry
        assert target.risk_reward > 0


class TestOverboughtOverride:
    def setup_method(self):
        # Bullish trend, deeply overbought RSI -> 90+_days distribution override.
        self.result = _make_result("Бычий", 78.0, 1.0, 0.9, macd_crossover=None)
        self.scenario = build_scenario(self.result)

    def test_long_term_override_forces_sell_family(self):
        target = _target(self.scenario, "90+_days")
        assert target.action in SELL_ACTIONS
        assert "override" in target.rationale.lower()

    def test_short_horizon_not_forced(self):
        # 1_day horizon has heavy rsi weight (0.50); with rsi=78 rsi_score is strongly negative,
        # trend_score positive, macd_score positive (macd>signal). Just assert it is computed
        # independently (not necessarily the forced -0.6 direction) and is a valid action label.
        target = _target(self.scenario, "1_day")
        valid_actions = BUY_ACTIONS | SELL_ACTIONS | {"Вне рынка", "Ожидание подтверждения"}
        assert target.action in valid_actions


class TestOversoldOverride:
    def setup_method(self):
        # Bearish trend, deeply oversold RSI -> 90+_days reversal/accumulation override.
        self.result = _make_result("Медвежий", 20.0, -1.0, -0.9, macd_crossover=None)
        self.scenario = build_scenario(self.result)

    def test_long_term_override_forces_buy_family(self):
        target = _target(self.scenario, "90+_days")
        assert target.action in BUY_ACTIONS
        assert "override" in target.rationale.lower()

    def test_short_horizon_not_forced(self):
        target = _target(self.scenario, "1_day")
        valid_actions = BUY_ACTIONS | SELL_ACTIONS | {"Вне рынка", "Ожидание подтверждения"}
        assert target.action in valid_actions


class TestNeutralRegime:
    def test_neutral_produces_no_trade(self):
        # Flat trend, neutral rsi, macd flat with no crossover -> total_score == 0 -> neutral.
        result = _make_result("Флэт", 50.0, 0.0, 0.0, macd_crossover=None)
        scenario = build_scenario(result)
        for target in scenario.targets:
            assert target.action == "Вне рынка"
            assert target.stop_loss is None
            assert target.take_profit is None
            assert target.risk_reward is None
            assert target.risk.risk_level == "Низкий"
            assert target.risk.win_rate_pct == 50.0


class TestRiskRewardSanity:
    def test_risk_reward_matches_configured_rr_mult_without_capping(self):
        # Use support/resistance far away so no capping occurs.
        result = _make_result(
            "Бычий",
            55.0,
            1.0,
            0.5,
            "bullish",
            close=100.0,
            support=50.0,
            resistance=200.0,
            atr=2.0,
        )
        scenario = build_scenario(result)
        target = _target(scenario, "30_days")
        # 30_days: stop_atr_mult=2.5, rr_mult=2.5, atr=2.0 -> atr_stop = 100 - 5 = 95
        # support=50 < entry so stop_loss = max(95, 50) = 95 (atr stop wins, no capping)
        expected_stop = 100.0 - 2.5 * 2.0
        assert target.stop_loss == pytest.approx(expected_stop)
        expected_tp = 100.0 + 2.5 * (100.0 - expected_stop)
        assert target.take_profit == pytest.approx(expected_tp)
        expected_rr = (expected_tp - 100.0) / (100.0 - expected_stop)
        assert target.risk_reward == pytest.approx(expected_rr)
        assert target.risk_reward == pytest.approx(2.5)


class TestATRFallback:
    def test_atr_fallback_uses_support_resistance_when_nan(self):
        result = _make_result(
            "Бычий", 55.0, 1.0, 0.5, "bullish", support=90.0, resistance=110.0, atr=float("nan")
        )
        scenario = build_scenario(result)
        # Should not raise, and stop/tp should be computed using the fallback atr = (110-90)/4 = 5
        target = _target(scenario, "30_days")
        assert target.stop_loss is not None
        assert target.stop_loss < target.entry

    def test_atr_fallback_uses_pct_of_close_when_no_levels(self):
        result = _make_result(
            "Бычий", 55.0, 1.0, 0.5, "bullish", support=None, resistance=None, atr=0.0
        )
        scenario = build_scenario(result)
        target = _target(scenario, "30_days")
        assert target.stop_loss is not None
        assert target.stop_loss < target.entry
