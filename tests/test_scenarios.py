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

    # Flat, balanced volume (buy == sell) by default: the volume and
    # order-flow models both score ~0 here and stay out of the way of
    # tests that are really about the trend/oscillator/bollinger models.
    volume = np.full(n, 1000.0)
    volume_buy = np.full(n, 500.0)
    volume_sell = np.full(n, 500.0)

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
            "volume": volume,
            "volume_buy": volume_buy,
            "volume_sell": volume_sell,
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

    def test_each_horizon_has_seven_algorithm_rows(self):
        result = _make_result("Бычий", 55.0, 1.0, 0.5, "bullish")
        scenario = build_scenario(result)
        for h in scenario.horizons:
            assert len(h.algorithms) == 7
            assert {a.model for a in h.algorithms} == {
                "trend", "volatility", "oscillator", "bollinger", "volume", "orderflow", "fundamental",
            }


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
        assert h.entry == pytest.approx(100.0)

    def test_atr_fallback_uses_pct_of_close_when_no_levels(self):
        result = _make_result(
            "Бычий", 55.0, 1.0, 0.5, "bullish", support=None, resistance=None, atr=0.0
        )
        scenario = build_scenario(result)
        h = _horizon(scenario, "medium_term")
        assert h.entry == pytest.approx(100.0)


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
            assert {f.model for f in h.probability_breakdown} == {
                "trend", "volatility", "oscillator", "bollinger", "volume", "orderflow", "fundamental",
            }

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


def _flat_result(close: float, high: float, low: float, support=90.0, resistance=120.0):
    """A share with a flat trend/RSI/MACD (so trend/oscillator/bollinger stay
    near-neutral) and constant high/low/close, isolating the volume model's
    own VWAP/CMF/POC read on where `close` sits within the [low, high] range."""
    n = 30
    close_arr = np.full(n, close)
    df = pd.DataFrame(
        {
            "high": np.full(n, high),
            "low": np.full(n, low),
            "close": close_arr,
            "atr": np.full(n, 2.0),
            "macd_hist": np.zeros(n),
            "bb_mid": close_arr,
            "bb_upper": close_arr + 2,
            "bb_lower": close_arr - 2,
            "volume": np.full(n, 1000.0),
            "volume_buy": np.full(n, 500.0),
            "volume_sell": np.full(n, 500.0),
        }
    )
    return AnalysisResult(
        df=df, instrument=_instrument(), timeframe="1d", close=close,
        trend="Флэт", rsi=50.0, macd=0.0, macd_signal=0.0, macd_crossover=None,
        support=support, resistance=resistance, verdict="NEUTRAL", score=0,
    )


class TestVolumeModel:
    def test_close_near_the_high_of_its_range_scores_bullish(self):
        # close sits near the high -> positive CMF, and above the
        # volume-weighted typical price -> positive VWAP/POC components too.
        result = _flat_result(close=104.0, high=105.0, low=95.0)
        scenario = build_scenario(result)
        volume_algo = next(a for a in _horizon(scenario, "medium_term").algorithms if a.model == "volume")
        assert volume_algo.action == "Покупать"

    def test_close_near_the_low_of_its_range_scores_bearish(self):
        result = _flat_result(close=96.0, high=105.0, low=95.0, support=80.0, resistance=100.0)
        scenario = build_scenario(result)
        volume_algo = next(a for a in _horizon(scenario, "medium_term").algorithms if a.model == "volume")
        assert volume_algo.action == "Продавать"


def _orderflow_result(price_direction: str):
    """25 bars with a monotonic price move and a one-sided buy/sell split
    that either agrees with the move (confirming) or opposes it (a genuine
    accumulation/distribution divergence, per real volume_buy/volume_sell)."""
    n = 25
    close = np.linspace(105.0, 95.0, n) if price_direction == "down" else np.linspace(95.0, 105.0, n)
    high = close + 1.0
    low = close - 1.0
    # Buyers dominate every bar regardless of which way price is moving.
    volume_buy = np.full(n, 700.0)
    volume_sell = np.full(n, 300.0)
    df = pd.DataFrame(
        {
            "high": high, "low": low, "close": close, "atr": np.full(n, 2.0),
            "macd_hist": np.zeros(n), "bb_mid": close, "bb_upper": close + 2, "bb_lower": close - 2,
            "volume": np.full(n, 1000.0), "volume_buy": volume_buy, "volume_sell": volume_sell,
        }
    )
    return AnalysisResult(
        df=df, instrument=_instrument(), timeframe="1d", close=float(close[-1]),
        trend="Флэт", rsi=50.0, macd=0.0, macd_signal=0.0, macd_crossover=None,
        support=80.0, resistance=120.0, verdict="NEUTRAL", score=0,
    )


class TestOrderFlowModel:
    def test_buying_pressure_during_a_price_dip_reads_as_bullish_divergence(self):
        result = _orderflow_result("down")
        scenario = build_scenario(result)
        orderflow_algo = next(a for a in _horizon(scenario, "short_term").algorithms if a.model == "orderflow")
        assert "бычья дивергенция" in orderflow_algo.trigger
        assert orderflow_algo.action == "Покупать в лонг"

    def test_buying_pressure_during_a_price_rally_reads_as_confirming_not_divergent(self):
        # Same one-sided buy/sell split, but price is now rising with it —
        # this is a confirming order flow reading (not amplified like a
        # divergence), so it lands in the weaker "awaiting confirmation" band.
        result = _orderflow_result("up")
        scenario = build_scenario(result)
        orderflow_algo = next(a for a in _horizon(scenario, "short_term").algorithms if a.model == "orderflow")
        assert "подтверждают движение" in orderflow_algo.trigger
        assert orderflow_algo.action == "Ожидание подтверждения"

    def test_missing_volume_columns_falls_back_to_neutral(self):
        n = 25
        df = pd.DataFrame(
            {
                "high": np.full(n, 101.0), "low": np.full(n, 99.0), "close": np.full(n, 100.0),
                "atr": np.full(n, 2.0), "macd_hist": np.zeros(n),
                "bb_mid": np.full(n, 100.0), "bb_upper": np.full(n, 102.0), "bb_lower": np.full(n, 98.0),
                "volume": np.full(n, 1000.0),
            }
        )
        result = AnalysisResult(
            df=df, instrument=_instrument(), timeframe="1d", close=100.0,
            trend="Флэт", rsi=50.0, macd=0.0, macd_signal=0.0, macd_crossover=None,
            support=90.0, resistance=110.0, verdict="NEUTRAL", score=0,
        )
        scenario = build_scenario(result)
        orderflow_algo = next(a for a in _horizon(scenario, "short_term").algorithms if a.model == "orderflow")
        assert orderflow_algo.action == "Вне рынка"
        assert "Нет данных" in orderflow_algo.trigger


def _benchmark_df(trend: str, n: int = 210) -> pd.DataFrame:
    if trend == "up":
        close = np.linspace(100.0, 150.0, n)
    elif trend == "down":
        close = np.linspace(150.0, 100.0, n)
    else:
        close = np.full(n, 100.0)
    return pd.DataFrame({"close": close})


class TestIntermarketFilter:
    # Moderate (non-extreme), weak-bearish setup for a share — same shape as
    # TestBearishRegime's fixture family, chosen so |consensus_score| for
    # medium_term stays well under the 0.8 "extreme momentum" override.
    def _moderately_bearish_share(self):
        return _make_result("Медвежий", 45.0, -0.3, -0.1, macd_crossover=None)

    def test_no_benchmark_data_skips_the_filter(self):
        scenario = build_scenario(self._moderately_bearish_share())
        h = _horizon(scenario, "medium_term")
        assert h.intermarket.applied is False
        assert h.intermarket.dampening == 1.0

    def test_opposing_index_trend_dampens_probability(self):
        result = self._moderately_bearish_share()
        baseline = _horizon(build_scenario(result), "medium_term")
        opposed = _horizon(build_scenario(result, _benchmark_df("up")), "medium_term")

        assert opposed.intermarket.applied is True
        assert opposed.intermarket.aligned is False
        assert opposed.intermarket.dampening == pytest.approx(0.75)
        assert opposed.probability_pct == pytest.approx(baseline.probability_pct * 0.75, abs=0.1)
        assert opposed.probability_pct < baseline.probability_pct

    def test_aligned_index_trend_does_not_dampen(self):
        result = self._moderately_bearish_share()
        baseline = _horizon(build_scenario(result), "medium_term")
        aligned = _horizon(build_scenario(result, _benchmark_df("down")), "medium_term")

        assert aligned.intermarket.applied is True
        assert aligned.intermarket.aligned is True
        assert aligned.intermarket.dampening == 1.0
        assert aligned.probability_pct == pytest.approx(baseline.probability_pct)

    def test_bond_instrument_skips_the_filter(self):
        result = self._moderately_bearish_share()
        bond_instrument = InstrumentInfo(
            figi="FIGI456", uid="UID456", ticker="SU26238RMFS4", name="OFZ 26238",
            lot=1, currency="RUB", instrument_type="bond",
        )
        result.instrument = bond_instrument
        h = _horizon(build_scenario(result, _benchmark_df("up")), "medium_term")
        assert h.intermarket.applied is False
        assert h.intermarket.dampening == 1.0


class TestIntermarketFilterExtremeOverride:
    """Direct test of the pure filter function for the one branch (internal
    momentum extreme enough to override an opposing index trend) that the
    6-model ensemble's own weight ceiling makes impractical to reach through
    build_scenario for every horizon — this exercises the rule in isolation."""

    def test_extreme_internal_momentum_overrides_opposing_trend(self):
        from mysya.scenarios import _apply_intermarket_filter

        result = _make_result("Медвежий", 45.0, -0.3, -0.1, macd_crossover=None)
        filt = _apply_intermarket_filter("bearish", -0.9, "Бычий", result)
        assert filt.applied is True
        assert filt.aligned is False
        assert filt.dampening == 1.0


class TestSignalModes:
    # RSI=48 -> oscillator score = clip((50-48)/20) = 0.1: below the
    # conservative gate (0.2) but above the aggressive one (0.02) — a
    # deliberately borderline case to prove the toggle actually moves it.
    def _borderline_result(self):
        return _make_result("Флэт", 48.0, 0.0, 0.0, macd_crossover=None)

    def test_default_mode_is_conservative(self):
        scenario = build_scenario(self._borderline_result())
        assert scenario.mode == "conservative"
        assert scenario.mode_label == "Консервативный"

    def test_borderline_score_stays_neutral_in_conservative_mode(self):
        scenario = build_scenario(self._borderline_result(), mode="conservative")
        oscillator = next(
            a for a in _horizon(scenario, "medium_term").algorithms if a.model == "oscillator"
        )
        assert oscillator.action == "Вне рынка"
        assert oscillator.stop_loss is None
        assert oscillator.take_profit is None

    def test_borderline_score_gets_a_direction_and_levels_in_aggressive_mode(self):
        scenario = build_scenario(self._borderline_result(), mode="aggressive")
        assert scenario.mode == "aggressive"
        assert scenario.mode_label == "Агрессивный"
        oscillator = next(
            a for a in _horizon(scenario, "medium_term").algorithms if a.model == "oscillator"
        )
        assert oscillator.action == "Ожидание подтверждения"
        assert oscillator.stop_loss is not None
        assert oscillator.take_profit is not None

    def test_unknown_mode_falls_back_to_conservative(self):
        scenario = build_scenario(self._borderline_result(), mode="nonsense")
        assert scenario.mode == "conservative"


class TestHorizonWeightsSumToOne:
    def test_every_horizon_weight_dict_sums_to_one(self):
        from mysya.scenarios import _HORIZONS

        for cfg in _HORIZONS:
            assert sum(cfg.weights.values()) == pytest.approx(1.0)


def _fundamentals(metrics=None, consensus=None):
    from mysya.fundamentals import FundamentalContext

    return FundamentalContext(metrics=metrics, consensus=consensus)


def _metrics(**overrides):
    from mysya.fundamentals import FundamentalMetrics

    defaults = dict(
        currency="rub", market_cap=1000.0, pe_ratio=None, price_to_sales=None, price_to_book=None,
        ev_to_ebitda=None, net_debt_to_ebitda=None, fixed_charge_coverage=None, free_cash_flow=None,
        roe_pct=None, roic_pct=None, net_margin_pct=None, revenue_ttm=None, revenue_growth_3y_pct=None,
        dividend_yield_pct=None, dividend_yield_is_forward=False, payout_ratio_pct=None,
        high_52w=None, low_52w=None, beta=None, free_float_pct=None, shares_outstanding=None,
        revenue_change_5y_pct=None, ebitda_change_5y_pct=None, total_debt_change_5y_pct=None,
        buy_back_ttm=None, number_of_employees=None,
    )
    defaults.update(overrides)
    return FundamentalMetrics(**defaults)


def _consensus(**overrides):
    from mysya.fundamentals import AnalystConsensus

    defaults = dict(
        currency="rub", target_price=None, target_low=None, target_high=None,
        buy_count=0, hold_count=0, sell_count=0, recommendation=None,
    )
    defaults.update(overrides)
    return AnalystConsensus(**defaults)


class TestFundamentalModel:
    def test_no_fundamentals_data_is_neutral(self):
        result = _make_result("Флэт", 50.0, 0.0, 0.0, macd_crossover=None)
        scenario = build_scenario(result, fundamentals=None)
        fundamental = next(
            a for a in _horizon(scenario, "medium_term").algorithms if a.model == "fundamental"
        )
        assert fundamental.action == "Вне рынка"
        assert fundamental.stop_loss is None

    def test_strong_health_score_without_consensus_leans_bullish(self):
        result = _make_result("Флэт", 50.0, 0.0, 0.0, macd_crossover=None)
        strong_metrics = _metrics(net_debt_to_ebitda=1.1, pe_ratio=4.8, free_cash_flow=1.0, roe_pct=22.4)
        scenario = build_scenario(result, fundamentals=_fundamentals(metrics=strong_metrics))
        fundamental = next(
            a for a in _horizon(scenario, "medium_term").algorithms if a.model == "fundamental"
        )
        assert fundamental.action in {"Покупать", "Ожидание подтверждения"}

    def test_bullish_consensus_target_price_becomes_the_take_profit(self):
        result = _make_result("Флэт", 50.0, 0.0, 0.0, macd_crossover=None, close=100.0)
        metrics = _metrics(net_debt_to_ebitda=1.1, pe_ratio=4.8)
        consensus = _consensus(target_price=130.0, buy_count=10)  # +30% upside -> strong bullish
        scenario = build_scenario(result, fundamentals=_fundamentals(metrics=metrics, consensus=consensus))
        fundamental = next(
            a for a in _horizon(scenario, "medium_term").algorithms if a.model == "fundamental"
        )
        assert fundamental.action == "Покупать"
        assert fundamental.take_profit == pytest.approx(130.0)

    def test_bearish_consensus_target_price_becomes_the_take_profit(self):
        result = _make_result("Флэт", 50.0, 0.0, 0.0, macd_crossover=None, close=100.0)
        metrics = _metrics(net_debt_to_ebitda=4.0)  # weak health -> reinforces the bearish lean
        consensus = _consensus(target_price=70.0, sell_count=10)  # -30% downside -> strong bearish
        scenario = build_scenario(result, fundamentals=_fundamentals(metrics=metrics, consensus=consensus))
        fundamental = next(
            a for a in _horizon(scenario, "medium_term").algorithms if a.model == "fundamental"
        )
        assert fundamental.action == "Продавать"
        assert fundamental.take_profit == pytest.approx(70.0)
