import pandas as pd
from conftest import make_ohlc_df

from mysya.analyzer import AnalysisResult, BondMetrics, TradeLevels, _compute_indicators
from mysya.bot import _analysis_keyboard, _format_fund_detail, _format_fundamentals, _format_forecast, _format_result
from mysya.forecaster import Forecast
from mysya.fundamentals import FundamentalMetrics, FundamentalReport, HealthScore
from mysya.tbank_client import InstrumentInfo


def make_share_result(**overrides) -> AnalysisResult:
    instrument = InstrumentInfo(
        figi="FIGI", uid="UID", ticker="SBER", name="Сбербанк", lot=10,
        currency="rub", instrument_type="share",
    )
    defaults = dict(
        df=_compute_indicators(make_ohlc_df()),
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


def test_analysis_keyboard_has_forecast_buttons_for_shares_and_bonds():
    for instrument_type in ("share", "bond"):
        markup = _analysis_keyboard("SBER", instrument_type)
        buttons = [btn for row in markup.inline_keyboard for btn in row]
        callback_data = {btn.callback_data for btn in buttons}
        assert {"forecast:SBER:7d", "forecast:SBER:30d"} <= callback_data


def test_analysis_keyboard_adds_fundamentals_button_only_for_shares():
    share_markup = _analysis_keyboard("SBER", "share")
    bond_markup = _analysis_keyboard("SU26238RMFS4", "bond")
    share_callback_data = {btn.callback_data for row in share_markup.inline_keyboard for btn in row}
    bond_callback_data = {btn.callback_data for row in bond_markup.inline_keyboard for btn in row}
    assert "fund:SBER" in share_callback_data
    assert not any(cd.startswith("fund:") for cd in bond_callback_data)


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


def _make_report(**metric_overrides) -> FundamentalReport:
    defaults = dict(
        currency="rub", market_cap=1_000_000.0, pe_ratio=4.8, price_to_sales=0.54,
        price_to_book=0.9, ev_to_ebitda=3.2, net_debt_to_ebitda=1.1,
        fixed_charge_coverage=6.4, free_cash_flow=120_000_000_000.0, roe_pct=22.4,
        roic_pct=18.0, net_margin_pct=17.2, revenue_ttm=1_000_000_000.0,
        revenue_growth_3y_pct=14.2, dividend_yield_pct=11.8, dividend_yield_is_forward=True,
        payout_ratio_pct=50.0, high_52w=328.24, low_52w=245.13, beta=0.54,
        free_float_pct=48.0, shares_outstanding=21_586_948_000.0,
        revenue_change_5y_pct=242.17, ebitda_change_5y_pct=None, total_debt_change_5y_pct=None,
        buy_back_ttm=None, number_of_employees=None,
    )
    defaults.update(metric_overrides)
    metrics = FundamentalMetrics(**defaults)
    health = HealthScore(score=78, label="Высокое качество", emoji="🟢", factors=["низкая долговая нагрузка"])
    return FundamentalReport(
        metrics=metrics, health=health, combined_verdict="STRONG BUY",
        summary="Низкая долговая нагрузка делает актив фундаментально устойчивым.",
    )


def test_format_fundamentals_includes_health_score_and_verdict():
    text = _format_fundamentals("SBER", _make_report())
    assert "78/100" in text
    assert "STRONG BUY" in text
    assert "4.8x" in text  # P/E, from the equity valuation screen
    assert "Низкая долговая нагрузка" in text  # report.summary, verbatim
    assert "нет покрытия аналитиками" in text  # no consensus set on the report


def test_format_fundamentals_handles_missing_metrics_gracefully():
    text = _format_fundamentals("SBER", _make_report(
        pe_ratio=None, ev_to_ebitda=None, price_to_book=None, price_to_sales=None,
        net_debt_to_ebitda=None, free_cash_flow=None, fixed_charge_coverage=None,
        dividend_yield_pct=None, payout_ratio_pct=None,
    ))
    # No valuation metrics available -> the valuation section is omitted
    # entirely (not fabricated as "н/д" rows), but the rest still renders.
    assert "Оценка стоимости" not in text
    assert "78/100" in text


def test_format_fund_detail_includes_extended_fields():
    text = _format_fund_detail("SBER", _make_report())
    assert "328.24" in text  # 52w high
    assert "0.54" in text  # beta
    assert "+242.2%" in text  # 5y revenue change (242.17 rounded to 1 decimal)
    assert "только один текущий срез" in text
