import numpy as np
import pandas as pd
import pytest

from mysya.analyzer import AnalysisResult
from mysya.scenarios import build_scenario
from mysya.tbank_client import InstrumentInfo

HORIZON_ORDER = ["short_term", "medium_term", "long_term"]

BUY_ACTIONS = {"Покупать", "Покупать в лонг"}
SELL_ACTIONS = {"Продавать", "Продавать в шорт"}
NO_TRADE_ACTIONS = {"Вне рынка", "Ожидание подтверждения"}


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


def _make_df(
    n: int = 40,
    close: float = 100.0,
    atr: float = 2.0,
    macd_hist_now: float = 0.0,
    macd_hist_prev: float = 0.0,
    bb_width_now: float = 0.10,
    bb_width_avg: float = 0.10,
) -> pd.DataFrame:
    # Flat OHLC history except the last two macd_hist points (for the trend
    # model's histogram-slope nudge) and the last bollinger-band point (for
    # the squeeze/expansion model) — everything else stays constant so the
    # rolling averages used by the engine are predictable in tests.
    high = np.full(n, close + 1.0)
    low = np.full(n, close - 1.0)
    close_arr = np.full(n, close)
    atr_arr = np.full(n, atr)
    macd_hist = np.full(n, macd_hist_prev)
    macd_hist[-1] = macd_hist_now

    bb_mid = np.full(n, close)
    half_width_avg = bb_width_avg * close / 2
    bb_upper = np.full(n, close + half_width_avg)
    bb_lower = np.full(n, close - half_width_avg)
    half_width_now = bb_width_now * close / 2
    bb_upper[-1] = close + half_width_now
    bb_lower[-1] = close - half_width_now

    return pd.DataFrame(
        {
            "high": high,
            "low": low,
            "close": close_arr,
            "atr": atr_arr,
            "macd_hist": macd_hist,
            "bb_mid": bb_mid,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
        }
    )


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
    **df_kwargs,
) -> AnalysisResult:
    return AnalysisResult(
        df=_make_df(close=close, atr=atr, **df_kwargs),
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


def _horizon(scenario, key: str):
    return next(h for h in scenario.horizons if h.horizon == key)


class TestHorizonStructure:
    def test_all_three_horizons_present_in_order(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        assert [h.horizon for h in scenario.horizons] == HORIZON_ORDER

    def test_scenario_metadata(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        assert scenario.ticker == "SBER"
        assert scenario.instrument_name == "Sberbank"
        assert scenario.currency == "RUB"

    def test_each_horizon_has_four_algorithm_rows(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        for h in scenario.horizons:
            assert len(h.algorithms) == 4
            assert {a.model for a in h.algorithms} == {"trend", "volatility", "oscillator", "bollinger"}


class TestMostProbableSelection:
    def test_exactly_one_horizon_is_flagged_most_probable(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        flagged = [h for h in scenario.horizons if h.is_most_probable]
        assert len(flagged) == 1

    def test_most_probable_has_the_highest_probability(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        winner = next(h for h in scenario.horizons if h.is_most_probable)
        assert winner.probability_pct == max(h.probability_pct for h in scenario.horizons)

    def test_only_most_probable_carries_an_explanation(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        for h in scenario.horizons:
            if h.is_most_probable:
                assert h.explanation != ""
            else:
                assert h.explanation == ""


class TestBullishRegime:
    def setup_method(self):
        self.result = _make_result(
            "Бычий", 25.0, 1.0, 0.5, "bullish", macd_hist_now=0.3, macd_hist_prev=0.0
        )
        self.scenario = build_scenario(self.result)

    def test_all_horizons_are_buy_family_or_no_trade(self):
        for h in self.scenario.horizons:
            assert h.action in BUY_ACTIONS | NO_TRADE_ACTIONS, f"{h.horizon}: {h.action}"

    def test_medium_term_stop_below_entry_and_take_profit_above(self):
        h = _horizon(self.scenario, "medium_term")
        if h.action in BUY_ACTIONS:
            assert h.stop_loss < h.entry
            assert h.take_profit > h.entry
            assert h.risk_reward > 0


class TestBearishRegime:
    def setup_method(self):
        self.result = _make_result(
            "Медвежий", 75.0, -1.0, -0.5, "bearish", macd_hist_now=-0.3, macd_hist_prev=0.0
        )
        self.scenario = build_scenario(self.result)

    def test_all_horizons_are_sell_family_or_no_trade(self):
        for h in self.scenario.horizons:
            assert h.action in SELL_ACTIONS | NO_TRADE_ACTIONS, f"{h.horizon}: {h.action}"

    def test_medium_term_stop_above_entry_and_take_profit_below(self):
        h = _horizon(self.scenario, "medium_term")
        if h.action in SELL_ACTIONS:
            assert h.stop_loss > h.entry
            assert h.take_profit < h.entry
            assert h.risk_reward > 0


class TestNeutralRegime:
    def test_flat_everything_produces_no_trade(self):
        result = _make_result("Флэт", 50.0, 0.0, 0.0, macd_crossover=None)
        scenario = build_scenario(result)
        for h in scenario.horizons:
            assert h.action in NO_TRADE_ACTIONS
            if h.action == "Вне рынка":
                assert h.stop_loss is None
                assert h.take_profit is None
                assert h.risk_reward is None


class TestBollingerSqueeze:
    def test_squeeze_state_gives_high_probability_trigger(self):
        result = _make_result(
            "Бычий", 55.0, 1.0, 0.5, "bullish", bb_width_now=0.05, bb_width_avg=0.15
        )
        scenario = build_scenario(result)
        for h in scenario.horizons:
            bollinger = next(a for a in h.algorithms if a.model == "bollinger")
            assert "Сжатие" in bollinger.trigger


class TestBollingerExpansion:
    def test_expansion_state_targets_the_mid_band(self):
        result = _make_result(
            "Бычий", 55.0, 1.0, 0.5, "bullish", bb_width_now=0.20, bb_width_avg=0.10
        )
        scenario = build_scenario(result)
        for h in scenario.horizons:
            bollinger = next(a for a in h.algorithms if a.model == "bollinger")
            assert "Расширение" in bollinger.trigger


class TestATRFallback:
    def test_atr_fallback_uses_support_resistance_when_nan(self):
        result = _make_result(
            "Бычий", 55.0, 1.0, 0.5, "bullish", support=90.0, resistance=110.0, atr=float("nan")
        )
        scenario = build_scenario(result)
        h = _horizon(scenario, "medium_term")
        assert h.entry == 100.0

    def test_atr_fallback_uses_pct_of_close_when_no_levels(self):
        result = _make_result(
            "Бычий", 55.0, 1.0, 0.5, "bullish", support=None, resistance=None, atr=0.0
        )
        scenario = build_scenario(result)
        h = _horizon(scenario, "medium_term")
        assert h.entry == 100.0


class TestRiskAnalytics:
    def test_risk_level_is_one_of_the_three_russian_labels(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        for h in scenario.horizons:
            assert h.risk.risk_level in {"Низкий", "Умеренный", "Высокий"}

    def test_invalidation_is_nonempty_text(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        for h in scenario.horizons:
            assert h.risk.invalidation


class TestCalculationBreakdown:
    def test_every_algorithm_row_carries_inputs_and_formula(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        for h in scenario.horizons:
            for algo in h.algorithms:
                assert len(algo.inputs) > 0
                assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in algo.inputs)
                assert algo.formula

    def test_probability_breakdown_has_one_row_per_algorithm(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        for h in scenario.horizons:
            assert {f.model for f in h.probability_breakdown} == {"trend", "volatility", "oscillator", "bollinger"}

    def test_probability_breakdown_contribution_matches_weight_times_probability(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        h = _horizon(scenario, "medium_term")
        for factor in h.probability_breakdown:
            expected = round(factor.weight_pct / 100 * factor.model_probability_pct, 1)
            assert factor.contribution_pp == pytest.approx(expected, abs=0.05)

    def test_probability_and_consensus_formulas_are_nonempty(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        for h in scenario.horizons:
            assert h.probability_formula
            assert h.consensus_formula
            assert h.probability_summary

    def test_only_most_probable_horizon_has_starred_explanation(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        for h in scenario.horizons:
            if h.is_most_probable:
                assert h.explanation.startswith("★")
            else:
                assert h.explanation == ""
