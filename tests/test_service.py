import asyncio

import pandas as pd
import pytest

from mysya.analyzer import AnalysisResult, BondMetrics
from mysya.fns_bfo_client import RasFinancials
from mysya.moex_client import BondAnalyticsView, OfzCurvePoint, ShareSnapshot
from mysya.service import (
    AnalysisError,
    _enrich_bond_metrics_from_moex,
    _fetch_independent_valuation_inputs,
    normalize_timeframe,
)
from mysya.tbank_client import InstrumentInfo


@pytest.mark.parametrize(
    "raw,expected",
    [("D", "D"), ("d", "D"), ("W", "W"), ("w", "W"), ("1h", "1h"), ("1H", "1h")],
)
def test_normalize_timeframe_accepts_known_values(raw, expected):
    assert normalize_timeframe(raw) == expected


def test_normalize_timeframe_rejects_unknown_value():
    with pytest.raises(AnalysisError):
        normalize_timeframe("Y")


def _bond_result() -> AnalysisResult:
    instrument = InstrumentInfo(
        figi="FIGI", uid="UID", ticker="SU26238RMFS4", name="OFZ 26238", lot=1,
        currency="rub", instrument_type="bond", nominal=1000.0,
    )
    return AnalysisResult(
        df=pd.DataFrame(), instrument=instrument, timeframe="D", close=530.0,
        trend="Флэт", rsi=50.0, macd=0.0, macd_signal=0.0, macd_crossover=None,
        support=None, resistance=None, verdict="NEUTRAL", score=0,
        bond_metrics=BondMetrics(
            price_pct=53.3, nominal=1000.0, discount_pct=-46.7, current_yield=None, days_to_maturity=1000
        ),
    )


def _moex_bond_view() -> BondAnalyticsView:
    return BondAnalyticsView(
        secid="SU26238RMFS4", board="TQOB", last_price_pct=53.3, face_value=1000.0,
        currency="SUR", ytm_pct=15.6, macaulay_duration_days=2583,
        macaulay_duration_years=7.08, modified_duration_years=6.57, accrued_interest=16.14,
        coupon_value=35.4, coupon_period_days=182, coupon_percent=7.1,
        next_coupon_date=None, offer_date=None, call_option_date=None, put_option_date=None,
        maturity_date=None,
    )


class FakeMoexClient:
    """Matches the async-context-manager shape of the real MoexClient."""

    def __init__(self, view=None, raise_on_fetch=False, ofz_curve=None):
        self._view = view
        self._raise_on_fetch = raise_on_fetch
        self._ofz_curve = ofz_curve or []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get_bond_analytics(self, secid):
        if self._raise_on_fetch:
            raise RuntimeError("boom")
        return self._view

    async def get_ofz_curve(self, board="TQOB"):
        return self._ofz_curve


class TestEnrichBondMetricsFromMoex:
    def test_populates_real_fields_when_moex_has_data(self, monkeypatch):
        monkeypatch.setattr("mysya.service.MoexClient", lambda: FakeMoexClient(_moex_bond_view()))

        result = _bond_result()
        asyncio.run(_enrich_bond_metrics_from_moex(result))

        assert result.bond_metrics.ytm_pct == pytest.approx(15.6)
        assert result.bond_metrics.macaulay_duration_years == pytest.approx(7.08)
        assert result.bond_metrics.modified_duration_years == pytest.approx(6.57)
        assert result.bond_metrics.accrued_interest == pytest.approx(16.14)

    def test_leaves_fields_none_when_moex_has_no_coverage(self, monkeypatch):
        monkeypatch.setattr("mysya.service.MoexClient", lambda: FakeMoexClient(None))

        result = _bond_result()
        asyncio.run(_enrich_bond_metrics_from_moex(result))

        assert result.bond_metrics.ytm_pct is None
        assert result.bond_metrics.macaulay_duration_years is None

    def test_swallows_exceptions_from_moex_without_raising(self, monkeypatch):
        monkeypatch.setattr("mysya.service.MoexClient", lambda: FakeMoexClient(raise_on_fetch=True))

        result = _bond_result()
        asyncio.run(_enrich_bond_metrics_from_moex(result))  # must not raise

        assert result.bond_metrics.ytm_pct is None

    def test_noop_when_bond_metrics_is_none(self, monkeypatch):
        monkeypatch.setattr("mysya.service.MoexClient", lambda: FakeMoexClient(_moex_bond_view()))

        result = _bond_result()
        result.bond_metrics = None
        asyncio.run(_enrich_bond_metrics_from_moex(result))  # must not raise

        assert result.bond_metrics is None

    def test_computes_gspread_for_a_corporate_bond(self, monkeypatch):
        corporate_view = BondAnalyticsView(
            secid="RU000CORP01", board="TQCB", last_price_pct=98.0, face_value=1000.0,
            currency="SUR", ytm_pct=18.0, macaulay_duration_days=1825,
            macaulay_duration_years=5.0, modified_duration_years=4.6, accrued_interest=5.0,
            coupon_value=20.0, coupon_period_days=182, coupon_percent=8.0,
            next_coupon_date=None, offer_date=None, call_option_date=None, put_option_date=None,
            maturity_date=None,
        )
        curve = [
            OfzCurvePoint(secid="OFZ1", ytm_pct=13.0, duration_years=1.0),
            OfzCurvePoint(secid="OFZ2", ytm_pct=15.0, duration_years=5.0),
            OfzCurvePoint(secid="OFZ3", ytm_pct=16.0, duration_years=10.0),
        ]
        monkeypatch.setattr(
            "mysya.service.MoexClient", lambda: FakeMoexClient(corporate_view, ofz_curve=curve)
        )

        result = _bond_result()
        asyncio.run(_enrich_bond_metrics_from_moex(result))

        assert result.bond_metrics.g_spread_bps == pytest.approx((18.0 - 15.0) * 100)
        assert result.bond_metrics.g_spread_benchmark_ytm_pct == pytest.approx(15.0)
        assert result.bond_metrics.g_spread_signal is not None

    def test_skips_gspread_for_an_ofz_itself(self, monkeypatch):
        # board == TQOB -> comparing an OFZ against the OFZ curve is a
        # meaningless self-comparison, so it must be skipped entirely.
        curve = [OfzCurvePoint(secid="OFZ1", ytm_pct=13.0, duration_years=1.0)]
        fake = FakeMoexClient(_moex_bond_view(), ofz_curve=curve)
        monkeypatch.setattr("mysya.service.MoexClient", lambda: fake)

        result = _bond_result()
        asyncio.run(_enrich_bond_metrics_from_moex(result))

        assert result.bond_metrics.g_spread_bps is None


class FakeMoexShareClient:
    def __init__(self, snapshot=None, raise_on_fetch=False):
        self._snapshot = snapshot
        self._raise_on_fetch = raise_on_fetch

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get_share_snapshot(self, secid, board="TQBR"):
        if self._raise_on_fetch:
            raise RuntimeError("boom")
        return self._snapshot


class FakeFnsBfoClient:
    def __init__(self, ras=None, raise_on_fetch=False):
        self._ras = ras
        self._raise_on_fetch = raise_on_fetch

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get_ras_financials(self, ticker):
        if self._raise_on_fetch:
            raise RuntimeError("boom")
        return self._ras


class TestFetchIndependentValuationInputs:
    def test_returns_moex_cap_and_ras_financials_on_success(self, monkeypatch):
        snapshot = ShareSnapshot(
            secid="GAZP", last_price=170.0, market_cap=2_000_000.0,
            volume_today=None, value_today=None, trading_status=None, board_status=None,
        )
        ras = RasFinancials(
            ticker="GAZP", inn="7736050003", company_name='ПАО "ГАЗПРОМ"',
            period="2025", net_income_rub=100.0, equity_rub=1000.0,
        )
        monkeypatch.setattr("mysya.service.MoexClient", lambda: FakeMoexShareClient(snapshot))
        monkeypatch.setattr("mysya.service.FnsBfoClient", lambda: FakeFnsBfoClient(ras))

        market_cap, result_ras = asyncio.run(_fetch_independent_valuation_inputs("GAZP"))

        assert market_cap == 2_000_000.0
        assert result_ras == ras

    def test_swallows_moex_failure_without_raising(self, monkeypatch):
        monkeypatch.setattr("mysya.service.MoexClient", lambda: FakeMoexShareClient(raise_on_fetch=True))
        monkeypatch.setattr("mysya.service.FnsBfoClient", lambda: FakeFnsBfoClient(None))

        market_cap, result_ras = asyncio.run(_fetch_independent_valuation_inputs("GAZP"))  # must not raise

        assert market_cap is None
        assert result_ras is None

    def test_swallows_fns_failure_without_raising(self, monkeypatch):
        monkeypatch.setattr("mysya.service.MoexClient", lambda: FakeMoexShareClient(None))
        monkeypatch.setattr("mysya.service.FnsBfoClient", lambda: FakeFnsBfoClient(raise_on_fetch=True))

        market_cap, result_ras = asyncio.run(_fetch_independent_valuation_inputs("GAZP"))  # must not raise

        assert market_cap is None
        assert result_ras is None
