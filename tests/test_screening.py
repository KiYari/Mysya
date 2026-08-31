import numpy as np
import pandas as pd
import pytest

from mysya.fns_bfo_client import RasFinancials
from mysya.fundamentals import FundamentalMetrics
from mysya.moex_client import OfzCurvePoint
from mysya.screening import (
    build_bond_gspread_screen,
    build_equity_valuation_screen,
    build_technical_screen,
)


def _flat_df(n: int = 30, close: float = 100.0, bb_width_now: float = 0.10) -> pd.DataFrame:
    high = np.full(n, close + 1.0)
    low = np.full(n, close - 1.0)
    close_arr = np.full(n, close)
    bb_mid = np.full(n, close)
    half_width = bb_width_now * close / 2
    bb_upper = np.full(n, close + half_width)
    bb_lower = np.full(n, close - half_width)
    return pd.DataFrame(
        {"high": high, "low": low, "close": close_arr, "bb_mid": bb_mid, "bb_upper": bb_upper, "bb_lower": bb_lower}
    )


class TestTechnicalScreenRsi:
    def test_strong_oversold_below_20(self):
        screen = build_technical_screen(_flat_df(), rsi=15.0)
        assert screen.rsi_signal == "Сильная перепроданность"

    def test_oversold_20_to_30(self):
        screen = build_technical_screen(_flat_df(), rsi=25.0)
        assert screen.rsi_signal == "Перепроданность"

    def test_neutral_band(self):
        screen = build_technical_screen(_flat_df(), rsi=50.0)
        assert screen.rsi_signal == "Нейтрально"

    def test_overbought_70_to_80(self):
        screen = build_technical_screen(_flat_df(), rsi=75.0)
        assert screen.rsi_signal == "Перекупленность"

    def test_strong_overbought_above_80(self):
        screen = build_technical_screen(_flat_df(), rsi=85.0)
        assert screen.rsi_signal == "Сильная перекупленность"


class TestTechnicalScreenBollinger:
    def test_price_at_upper_band_extreme_flags_overbought(self):
        # close pinned at the upper band edge with a tight band -> high Z
        df = _flat_df(close=110.0, bb_width_now=0.02)
        df.loc[df.index[-1], "close"] = 112.0  # push last close beyond the band
        screen = build_technical_screen(df, rsi=50.0)
        assert screen.bollinger_z is not None
        assert screen.bollinger_z > 2.0
        assert "Перекупленность" in screen.bollinger_signal

    def test_price_at_lower_band_extreme_flags_oversold(self):
        df = _flat_df(close=90.0, bb_width_now=0.02)
        df.loc[df.index[-1], "close"] = 87.0
        screen = build_technical_screen(df, rsi=50.0)
        assert screen.bollinger_z is not None
        assert screen.bollinger_z < -2.0
        assert "Перепроданность" in screen.bollinger_signal

    def test_price_inside_bands_is_neutral(self):
        screen = build_technical_screen(_flat_df(), rsi=50.0)
        assert screen.bollinger_signal == "В границах полос"

    def test_missing_bollinger_columns_reports_no_data(self):
        df = pd.DataFrame({"high": [101.0] * 20, "low": [99.0] * 20, "close": [100.0] * 20})
        screen = build_technical_screen(df, rsi=50.0)
        assert screen.bollinger_z is None
        assert screen.bollinger_signal == "Нет данных"


class TestTechnicalScreenStochastic:
    def test_computes_k_and_d_with_enough_history(self):
        screen = build_technical_screen(_flat_df(n=30), rsi=50.0)
        assert screen.stoch_k is not None
        assert screen.stoch_d is not None

    def test_returns_none_with_too_little_history(self):
        screen = build_technical_screen(_flat_df(n=5), rsi=50.0)
        assert screen.stoch_k is None
        assert screen.stoch_signal == "Нет данных"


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


class TestEquityValuationScreen:
    def test_low_pe_flags_undervalued(self):
        screen = build_equity_valuation_screen(_metrics(pe_ratio=5.0))
        row = next(r for r in screen.metric_signals if r.label == "P/E")
        assert row.signal == "Недооценка (дёшево)"

    def test_high_pe_flags_overvalued(self):
        screen = build_equity_valuation_screen(_metrics(pe_ratio=40.0))
        row = next(r for r in screen.metric_signals if r.label == "P/E")
        assert row.signal == "Переоценка (дорого)"

    def test_mid_pe_is_average(self):
        screen = build_equity_valuation_screen(_metrics(pe_ratio=18.0))
        row = next(r for r in screen.metric_signals if r.label == "P/E")
        assert row.signal == "Средняя оценка"

    def test_missing_metrics_are_skipped_not_fabricated(self):
        screen = build_equity_valuation_screen(_metrics())
        assert screen.metric_signals == []

    def test_note_explains_absolute_threshold_not_percentile(self):
        screen = build_equity_valuation_screen(_metrics(pe_ratio=10.0))
        assert "5-летней историей" in screen.note

    def test_pe_explanation_names_formula_and_source_field(self):
        screen = build_equity_valuation_screen(_metrics(pe_ratio=10.0))
        row = next(r for r in screen.metric_signals if r.label == "P/E")
        assert "Прибыль на акцию" in row.explanation
        assert "pe_ratio_ttm" in row.explanation
        assert "15" in row.explanation and "25" in row.explanation

    def test_pb_explanation_names_formula_and_source_field(self):
        screen = build_equity_valuation_screen(_metrics(price_to_book=2.0))
        row = next(r for r in screen.metric_signals if r.label == "P/B")
        assert "Балансовая стоимость" in row.explanation
        assert "price_to_book_ttm" in row.explanation

    def _ras(self, net_income=100.0, equity=1000.0, period="2025"):
        return RasFinancials(
            ticker="GAZP", inn="7736050003", company_name='ПАО "ГАЗПРОМ"',
            period=period, net_income_rub=net_income, equity_rub=equity,
        )

    def test_self_computed_pe_uses_moex_cap_and_ras_net_income(self):
        screen = build_equity_valuation_screen(
            _metrics(pe_ratio=10.0), moex_market_cap=500.0, ras=self._ras(net_income=100.0)
        )
        row = next(r for r in screen.metric_signals if r.label == "P/E")
        assert row.self_computed_value == pytest.approx(5.0)
        assert row.self_computed_signal == "Недооценка (дёшево)"
        assert "MOEX" in row.self_computed_explanation

    def test_self_computed_pb_uses_moex_cap_and_ras_equity(self):
        screen = build_equity_valuation_screen(
            _metrics(price_to_book=2.0), moex_market_cap=500.0, ras=self._ras(equity=100.0)
        )
        row = next(r for r in screen.metric_signals if r.label == "P/B")
        assert row.self_computed_value == pytest.approx(5.0)

    def test_ev_ebitda_has_no_self_computed_variant(self):
        screen = build_equity_valuation_screen(
            _metrics(ev_to_ebitda=8.0), moex_market_cap=500.0, ras=self._ras()
        )
        row = next(r for r in screen.metric_signals if r.label == "EV/EBITDA")
        assert row.self_computed_value is None
        assert row.self_computed_explanation is None

    def test_self_computed_missing_without_moex_cap_explains_why(self):
        screen = build_equity_valuation_screen(_metrics(pe_ratio=10.0), moex_market_cap=None, ras=self._ras())
        row = next(r for r in screen.metric_signals if r.label == "P/E")
        assert row.self_computed_value is None
        assert "капитализацию" in row.self_computed_explanation

    def test_self_computed_missing_without_ras_explains_why(self):
        screen = build_equity_valuation_screen(_metrics(pe_ratio=10.0), moex_market_cap=500.0, ras=None)
        row = next(r for r in screen.metric_signals if r.label == "P/E")
        assert row.self_computed_value is None
        assert "РСБУ" in row.self_computed_explanation

    def test_self_computed_missing_when_ras_field_is_none(self):
        ras = self._ras(net_income=None)
        screen = build_equity_valuation_screen(_metrics(pe_ratio=10.0), moex_market_cap=500.0, ras=ras)
        row = next(r for r in screen.metric_signals if r.label == "P/E")
        assert row.self_computed_value is None
        assert ras.company_name in row.self_computed_explanation


class TestBondGSpreadScreen:
    def _curve(self):
        return [
            OfzCurvePoint(secid="OFZ1", ytm_pct=13.0, duration_years=1.0),
            OfzCurvePoint(secid="OFZ2", ytm_pct=15.0, duration_years=5.0),
            OfzCurvePoint(secid="OFZ3", ytm_pct=16.0, duration_years=10.0),
        ]

    def test_interpolates_between_two_curve_points(self):
        screen = build_bond_gspread_screen(corporate_ytm_pct=17.0, duration_years=7.5, ofz_curve=self._curve())
        assert screen is not None
        expected_benchmark = 15.0 + (7.5 - 5.0) / (10.0 - 5.0) * (16.0 - 15.0)
        assert screen.benchmark_ytm_pct == pytest.approx(expected_benchmark)
        assert screen.g_spread_bps == pytest.approx((17.0 - expected_benchmark) * 100)

    def test_wide_spread_flags_potentially_cheap(self):
        screen = build_bond_gspread_screen(corporate_ytm_pct=20.0, duration_years=5.0, ofz_curve=self._curve())
        assert screen.g_spread_bps > 300
        assert "дёшево" in screen.signal

    def test_tight_spread_flags_potentially_expensive(self):
        screen = build_bond_gspread_screen(corporate_ytm_pct=15.2, duration_years=5.0, ofz_curve=self._curve())
        assert screen.g_spread_bps < 50
        assert "дорого" in screen.signal

    def test_typical_spread_is_neutral(self):
        screen = build_bond_gspread_screen(corporate_ytm_pct=17.0, duration_years=5.0, ofz_curve=self._curve())
        assert 50 <= screen.g_spread_bps <= 300
        assert screen.signal == "Спред в типичном диапазоне"

    def test_clamps_to_curve_edges_outside_range(self):
        screen = build_bond_gspread_screen(corporate_ytm_pct=17.0, duration_years=50.0, ofz_curve=self._curve())
        assert screen.benchmark_ytm_pct == pytest.approx(16.0)
        assert screen.benchmark_duration_years == pytest.approx(10.0)

    def test_returns_none_with_empty_curve(self):
        assert build_bond_gspread_screen(17.0, 5.0, []) is None
