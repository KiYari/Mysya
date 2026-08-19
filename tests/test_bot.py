import pandas as pd

from mysya.analyzer import AnalysisResult, BondMetrics, TradeLevels
from mysya.bot import _format_result
from mysya.tbank_client import InstrumentInfo


def make_share_result(**overrides) -> AnalysisResult:
    instrument = InstrumentInfo(
        figi="FIGI", uid="UID", ticker="SBER", name="Сбербанк", lot=10,
        currency="rub", instrument_type="share",
    )
    defaults = dict(
        df=pd.DataFrame(),
        instrument=instrument,
        timeframe="D",
        close=250.5,
        trend="Бычий",
        rsi=45.0,
        macd=0.5,
        macd_signal=0.3,
        macd_crossover="bullish",
        support=245.0,
        resistance=260.0,
        verdict="BUY",
        score=2,
        trade_levels=None,
        bond_metrics=None,
        reasons=["Цена выше EMA50 выше EMA200 — восходящий тренд"],
    )
    defaults.update(overrides)
    return AnalysisResult(**defaults)


def test_format_result_includes_core_fields():
    result = make_share_result()
    text = _format_result(result)
    assert "Сбербанк" in text
    assert "SBER" in text
    assert "250.5" in text
    assert "BUY" in text
    assert "245.0" in text
    assert "260.0" in text


def test_format_result_includes_trade_levels_when_present():
    levels = TradeLevels(entry=250.5, stop_loss=245.0, take_profit=265.0, risk_reward=2.5)
    result = make_share_result(trade_levels=levels)
    text = _format_result(result)
    assert "Entry" in text
    assert "245.00" in text
    assert "265.00" in text
    assert "1:2.5" in text


def test_format_result_omits_trade_levels_when_absent():
    result = make_share_result(verdict="NEUTRAL", score=0, trade_levels=None)
    text = _format_result(result)
    assert "Entry" not in text


def test_format_result_includes_bond_metrics():
    bond_instrument = InstrumentInfo(
        figi="FIGI", uid="UID", ticker="SU26238RMFS4", name="ОФЗ 26238", lot=1,
        currency="rub", instrument_type="bond", nominal=1000.0,
    )
    metrics = BondMetrics(price_pct=98.5, nominal=1000.0, discount_pct=-1.5, current_yield=9.2, days_to_maturity=1200)
    result = make_share_result(instrument=bond_instrument, bond_metrics=metrics)
    text = _format_result(result)
    assert "Номинал" in text
    assert "дисконт" in text
    assert "9.20" in text
