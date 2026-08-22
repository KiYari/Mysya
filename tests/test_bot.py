import pandas as pd

from mysya.analyzer import AnalysisResult, BondMetrics, TradeLevels
from mysya.bot import _forecast_keyboard, _format_forecast, _format_result
from mysya.forecaster import Forecast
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


def test_format_result_includes_sl_tp_percentages_with_emoji():
    levels = TradeLevels(entry=200.0, stop_loss=190.0, take_profit=220.0, risk_reward=2.0)
    result = make_share_result(trade_levels=levels)
    text = _format_result(result)
    assert "🔴 Stop-Loss: `190.00` (-5.00%)" in text
    assert "🟢 Take-Profit: `220.00` (+10.00%)" in text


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


def test_forecast_keyboard_has_both_horizon_buttons_with_correct_callback_data():
    markup = _forecast_keyboard("SBER")
    buttons = [btn for row in markup.inline_keyboard for btn in row]
    callback_data = {btn.callback_data for btn in buttons}
    assert callback_data == {"forecast:SBER:7d", "forecast:SBER:30d"}


def _make_forecast(horizon_days: int) -> Forecast:
    n = horizon_days
    return Forecast(
        horizon_days=horizon_days,
        dates=[pd.Timestamp("2026-01-01") + pd.Timedelta(days=i) for i in range(n)],
        median=[100.0 + i for i in range(n)],
        lower_80=[95.0 + i for i in range(n)],
        upper_80=[105.0 + i for i in range(n)],
        lower_95=[90.0 + i for i in range(n)],
        upper_95=[110.0 + i for i in range(n)],
    )


def test_format_forecast_includes_ticker_horizon_and_bands():
    text = _format_forecast("SBER", 7, _make_forecast(7))
    assert "SBER" in text
    assert "7 дней" in text
    assert "106.00" in text  # median[-1]
    assert "101.00" in text and "111.00" in text  # 80% band at the last step
    assert "не является инвестиционной рекомендацией" in text
