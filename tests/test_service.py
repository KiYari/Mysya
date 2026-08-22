import asyncio

import pandas as pd
import pytest

from mysya.analyzer import AnalysisResult, BondMetrics
from mysya.moex_client import BondAnalyticsView
from mysya.service import AnalysisError, _enrich_bond_metrics_from_moex, normalize_timeframe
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

    def __init__(self, view=None, raise_on_fetch=False):
        self._view = view
        self._raise_on_fetch = raise_on_fetch

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get_bond_analytics(self, secid):
        if self._raise_on_fetch:
            raise RuntimeError("boom")
        return self._view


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
