import dataclasses
from datetime import datetime, timezone

import pytest

from mysya.fundamentals import (
    AnalystConsensus,
    FundamentalMetrics,
    build_recommendation,
    build_report,
    build_summary,
    combined_verdict,
    compute_health_score,
    from_statistic,
    has_usable_data,
    project_revenue,
)
from mysya.tbank_client import StatisticResponse


def _zero_statistic(**overrides) -> StatisticResponse:
    """A StatisticResponse with every field explicitly zeroed (not the
    library's own MISSING-sentinel default, which only real usage —
    protobuf deserialization — never produces), then overridden per test."""
    kwargs = {}
    for f in dataclasses.fields(StatisticResponse):
        if f.type is str:
            kwargs[f.name] = ""
        elif f.type is float:
            kwargs[f.name] = 0.0
        elif f.type is datetime:
            kwargs[f.name] = datetime(1970, 1, 1, tzinfo=timezone.utc)
    kwargs.update(overrides)
    return StatisticResponse(**kwargs)


class TestFromStatistic:
    def test_zero_fields_become_na_for_ratio_metrics(self):
        stat = _zero_statistic(currency="rub", market_capitalization=1_000_000.0)
        metrics = from_statistic(stat)
        assert metrics.pe_ratio is None
        assert metrics.ev_to_ebitda is None
        assert metrics.net_debt_to_ebitda is None
        assert metrics.free_cash_flow is None
        assert metrics.roe_pct is None

    def test_real_values_pass_through(self):
        stat = _zero_statistic(
            currency="rub", market_capitalization=1000.0, pe_ratio_ttm=4.8,
            ev_to_ebitda_mrq=3.2, price_to_book_ttm=0.9, roe=22.4,
            net_debt_to_ebitda=1.1, free_cash_flow_ttm=120_000_000_000.0,
        )
        metrics = from_statistic(stat)
        assert metrics.pe_ratio == pytest.approx(4.8)
        assert metrics.ev_to_ebitda == pytest.approx(3.2)
        assert metrics.price_to_book == pytest.approx(0.9)
        assert metrics.roe_pct == pytest.approx(22.4)
        assert metrics.net_debt_to_ebitda == pytest.approx(1.1)
        assert metrics.free_cash_flow == pytest.approx(120_000_000_000.0)

    def test_dividend_yield_prefers_forward_over_trailing(self):
        stat = _zero_statistic(
            currency="rub", market_capitalization=1000.0,
            forward_annual_dividend_yield=11.8, dividend_yield_daily_ttm=13.82,
        )
        metrics = from_statistic(stat)
        assert metrics.dividend_yield_pct == pytest.approx(11.8)
        assert metrics.dividend_yield_is_forward is True

    def test_dividend_yield_falls_back_to_trailing_when_forward_unset(self):
        # Real SBER response: forward_annual_dividend_yield=0.0 despite the
        # company clearly paying dividends (trailing yield 13.82%).
        stat = _zero_statistic(
            currency="rub", market_capitalization=1000.0,
            forward_annual_dividend_yield=0.0, dividend_yield_daily_ttm=13.82,
        )
        metrics = from_statistic(stat)
        assert metrics.dividend_yield_pct == pytest.approx(13.82)
        assert metrics.dividend_yield_is_forward is False

    def test_dividend_yield_is_none_for_a_genuine_non_payer(self):
        stat = _zero_statistic(currency="rub", market_capitalization=1000.0)
        metrics = from_statistic(stat)
        assert metrics.dividend_yield_pct is None


class TestHasUsableData:
    def test_true_when_market_cap_present(self):
        metrics = from_statistic(_zero_statistic(currency="rub", market_capitalization=1000.0))
        assert has_usable_data(metrics) is True

    def test_false_when_everything_is_zero(self):
        metrics = from_statistic(_zero_statistic(currency="rub"))
        assert has_usable_data(metrics) is False


class TestComputeHealthScore:
    def _metrics(self, **overrides):
        stat = _zero_statistic(currency="rub", market_capitalization=1000.0, **overrides)
        return from_statistic(stat)

    def test_no_signals_stays_at_neutral_baseline(self):
        health = compute_health_score(self._metrics())
        assert health.score == 50
        assert health.factors == []

    def test_low_net_debt_to_ebitda_scores_positive(self):
        health = compute_health_score(self._metrics(net_debt_to_ebitda=1.1))
        assert health.score == 70

    def test_high_net_debt_to_ebitda_scores_negative(self):
        health = compute_health_score(self._metrics(net_debt_to_ebitda=4.0))
        assert health.score == 25

    def test_moderate_net_debt_is_neutral(self):
        health = compute_health_score(self._metrics(net_debt_to_ebitda=2.5))
        assert health.score == 50

    def test_low_pe_scores_positive(self):
        health = compute_health_score(self._metrics(pe_ratio_ttm=4.8))
        assert health.score == 65

    def test_positive_fcf_scores_positive(self):
        health = compute_health_score(self._metrics(free_cash_flow_ttm=1.0))
        assert health.score == 65

    def test_high_roe_scores_positive(self):
        health = compute_health_score(self._metrics(roe=22.4))
        assert health.score == 65

    def test_sustainable_payout_with_yield_scores_positive(self):
        health = compute_health_score(
            self._metrics(dividend_payout_ratio_fy=50.0, forward_annual_dividend_yield=11.8)
        )
        assert health.score == 65

    def test_high_payout_without_dividend_does_not_score(self):
        health = compute_health_score(self._metrics(dividend_payout_ratio_fy=50.0))
        assert health.score == 50

    def test_all_positive_signals_clip_to_100(self):
        health = compute_health_score(self._metrics(
            net_debt_to_ebitda=1.1, pe_ratio_ttm=4.8, free_cash_flow_ttm=1.0,
            roe=22.4, dividend_payout_ratio_fy=50.0, forward_annual_dividend_yield=11.8,
        ))
        assert health.score == 100
        assert health.label == "Высокое качество"
        assert health.emoji == "🟢"

    def test_score_below_40_is_weak_quality_label(self):
        health = compute_health_score(self._metrics(net_debt_to_ebitda=4.0))
        assert health.label == "Слабое качество"
        assert health.emoji == "🔴"


class TestCombinedVerdict:
    # net_debt bonus (+20) + low P/E bonus (+15) = 50+35=85 -> clearly >70.
    def _strong_health(self):
        return compute_health_score(from_statistic(_zero_statistic(
            currency="rub", market_capitalization=1000.0,
            net_debt_to_ebitda=1.1, pe_ratio_ttm=4.8,
        )))

    # net_debt penalty only: 50-25=25 -> clearly <40.
    def _weak_health(self):
        return compute_health_score(from_statistic(_zero_statistic(
            currency="rub", market_capitalization=1000.0, net_debt_to_ebitda=4.0,
        )))

    # nothing fires: stays at the neutral baseline, 50 -> the 40-70 middle band.
    def _middle_health(self):
        return compute_health_score(from_statistic(_zero_statistic(
            currency="rub", market_capitalization=1000.0,
        )))

    def test_bullish_and_strong_fundamentals_is_strong_buy(self):
        assert combined_verdict("BUY", self._strong_health()) == "STRONG BUY"

    def test_bullish_and_weak_fundamentals_is_speculative_buy(self):
        assert combined_verdict("STRONG BUY", self._weak_health()) == "SPECULATIVE BUY"

    def test_bearish_and_strong_fundamentals_is_value_trap(self):
        assert combined_verdict("SELL", self._strong_health()) == "VALUE TRAP / WAIT"

    def test_bearish_and_weak_fundamentals_is_strong_sell(self):
        assert combined_verdict("STRONG SELL", self._weak_health()) == "STRONG SELL / AVOID"

    def test_neutral_technicals_has_no_combined_verdict(self):
        assert combined_verdict("NEUTRAL", self._strong_health()) is None

    def test_middle_health_score_has_no_combined_verdict(self):
        assert combined_verdict("BUY", self._middle_health()) is None


class TestBuildSummaryAndReport:
    def test_summary_mentions_a_firing_factor(self):
        health = compute_health_score(from_statistic(_zero_statistic(
            currency="rub", market_capitalization=1000.0, roe=22.4,
        )))
        summary = build_summary("BUY", health)
        assert "рентабельность" in summary

    def test_summary_notes_insufficient_data_when_nothing_fires(self):
        health = compute_health_score(from_statistic(_zero_statistic(
            currency="rub", market_capitalization=1000.0,
        )))
        summary = build_summary("NEUTRAL", health)
        assert "недостаточно" in summary

    def test_build_report_returns_none_without_usable_data(self):
        metrics = from_statistic(_zero_statistic(currency="rub"))
        assert build_report(metrics, "BUY") is None

    def test_build_report_bundles_metrics_health_and_verdict(self):
        stat = _zero_statistic(
            currency="rub", market_capitalization=1000.0, net_debt_to_ebitda=1.1,
            pe_ratio_ttm=4.8, free_cash_flow_ttm=1.0, roe=22.4,
        )
        report = build_report(from_statistic(stat), "BUY")
        assert report is not None
        assert report.health.score == 100
        assert report.combined_verdict == "STRONG BUY"
        assert report.metrics.pe_ratio == pytest.approx(4.8)


def _metrics(**overrides) -> FundamentalMetrics:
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


def _consensus(**overrides) -> AnalystConsensus:
    defaults = dict(
        currency="rub", target_price=None, target_low=None, target_high=None,
        buy_count=0, hold_count=0, sell_count=0, recommendation=None,
    )
    defaults.update(overrides)
    return AnalystConsensus(**defaults)


class TestBuildRecommendation:
    def test_strong_fundamentals_and_bullish_consensus_recommends_buying(self):
        metrics = _metrics(net_debt_to_ebitda=1.1, pe_ratio=4.8, free_cash_flow=1.0, roe_pct=22.4)
        consensus = _consensus(target_price=130.0, buy_count=10)
        rec = build_recommendation(metrics, consensus, close=100.0, atr=2.0, support=90.0, resistance=110.0)
        assert rec.action == "Покупать"
        assert rec.take_profit == pytest.approx(130.0)
        assert rec.stop_loss < rec.entry

    def test_weak_fundamentals_and_bearish_consensus_recommends_selling(self):
        metrics = _metrics(net_debt_to_ebitda=4.0)
        consensus = _consensus(target_price=70.0, sell_count=10)
        rec = build_recommendation(metrics, consensus, close=100.0, atr=2.0, support=90.0, resistance=110.0)
        assert rec.action == "Продавать"
        assert rec.take_profit == pytest.approx(70.0)
        assert rec.stop_loss > rec.entry

    def test_neutral_metrics_without_consensus_holds(self):
        metrics = _metrics()
        rec = build_recommendation(metrics, None, close=100.0, atr=2.0, support=90.0, resistance=110.0)
        assert rec.action == "Держать / вне рынка"
        assert rec.stop_loss is None
        assert rec.take_profit is None

    def test_rationale_mentions_health_score(self):
        metrics = _metrics(roe_pct=22.4)
        rec = build_recommendation(metrics, None, close=100.0, atr=2.0, support=None, resistance=None)
        assert "Health Score" in rec.rationale


class TestProjectRevenue:
    def test_returns_none_without_revenue_or_growth(self):
        assert project_revenue(_metrics(revenue_ttm=None, revenue_growth_3y_pct=10.0)) is None
        assert project_revenue(_metrics(revenue_ttm=1000.0, revenue_growth_3y_pct=None)) is None

    def test_projects_forward_by_compounding_the_real_cagr(self):
        metrics = _metrics(revenue_ttm=100.0, revenue_growth_3y_pct=10.0)
        points = project_revenue(metrics, years=3)
        assert points is not None
        assert len(points) == 4
        assert points[0].value == pytest.approx(100.0)
        assert points[0].is_projected is False
        assert points[1].value == pytest.approx(110.0)
        assert points[3].value == pytest.approx(100.0 * 1.1**3)
        assert all(p.is_projected for p in points[1:])
