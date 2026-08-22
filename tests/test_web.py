import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mysya.analyzer import AnalysisResult
from mysya.config import Settings
from mysya.forecaster import Forecast, ForecastError
from mysya.service import AnalysisError
from mysya.tbank_client import InstrumentInfo
from mysya.web import create_app


def make_result(**overrides) -> AnalysisResult:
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


@pytest.fixture
def settings() -> Settings:
    return Settings(tbank_token="test-token")


@pytest.fixture
def client(settings) -> TestClient:
    app = create_app(settings)
    return TestClient(app)


def test_index_renders_form(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "<form" in resp.text
    assert 'name="ticker"' in resp.text
    assert "Проанализировать" in resp.text


def test_analyze_success_renders_result(client, monkeypatch):
    async def fake_run_analysis(settings, ticker, timeframe):
        return make_result(), b"\x89PNG\r\n\x1a\nfakepngdata", None, None

    monkeypatch.setattr("mysya.web.run_analysis", fake_run_analysis)

    resp = client.post("/analyze", data={"ticker": "sber", "timeframe": "D"})
    assert resp.status_code == 200
    assert "Сбербанк" in resp.text
    assert "SBER" in resp.text
    assert "BUY" in resp.text
    assert "data:image/png;base64," in resp.text


def test_analyze_unknown_ticker_shows_error(client, monkeypatch):
    async def fake_run_analysis(settings, ticker, timeframe):
        raise AnalysisError(f"Инструмент «{ticker}» не найден среди акций и облигаций")

    monkeypatch.setattr("mysya.web.run_analysis", fake_run_analysis)

    resp = client.post("/analyze", data={"ticker": "NOPE", "timeframe": "D"})
    assert resp.status_code == 200
    assert "не найден" in resp.text
    assert "alert" in resp.text


def test_analyze_invalid_timeframe_shows_error(client):
    resp = client.post("/analyze", data={"ticker": "SBER", "timeframe": "X"})
    assert resp.status_code == 200
    assert "Таймфрейм должен быть" in resp.text


def test_analyze_unexpected_error_shows_generic_message(client, monkeypatch):
    async def fake_run_analysis(settings, ticker, timeframe):
        raise RuntimeError("boom")

    monkeypatch.setattr("mysya.web.run_analysis", fake_run_analysis)

    resp = client.post("/analyze", data={"ticker": "SBER", "timeframe": "D"})
    assert resp.status_code == 200
    assert "непредвиденная ошибка" in resp.text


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


def test_forecast_success_renders_result_and_forecast_section(client, monkeypatch):
    async def fake_run_analysis(settings, ticker, timeframe):
        return make_result(), b"\x89PNG\r\n\x1a\nfakepngdata", None, None

    async def fake_run_forecast(settings, ticker, horizon_days):
        return _make_forecast(horizon_days), b"\x89PNG\r\n\x1a\nfakeforecastpng"

    monkeypatch.setattr("mysya.web.run_analysis", fake_run_analysis)
    monkeypatch.setattr("mysya.web.run_forecast", fake_run_forecast)

    resp = client.post("/forecast", data={"ticker": "SBER", "timeframe": "D", "horizon": "7"})
    assert resp.status_code == 200
    assert "Сбербанк" in resp.text  # main result card still renders
    assert "Прогноз на 7 дней" in resp.text
    assert 'id="forecast-result"' in resp.text
    assert "не является инвестиционной рекомендацией" in resp.text


def test_forecast_error_shows_message_but_keeps_main_result(client, monkeypatch):
    async def fake_run_analysis(settings, ticker, timeframe):
        return make_result(), b"\x89PNG\r\n\x1a\nfakepngdata", None, None

    async def fake_run_forecast(settings, ticker, horizon_days):
        raise ForecastError("Недостаточно истории для прогноза")

    monkeypatch.setattr("mysya.web.run_analysis", fake_run_analysis)
    monkeypatch.setattr("mysya.web.run_forecast", fake_run_forecast)

    resp = client.post("/forecast", data={"ticker": "SBER", "timeframe": "D", "horizon": "30"})
    assert resp.status_code == 200
    assert "Сбербанк" in resp.text
    assert "Недостаточно истории" in resp.text
    assert 'id="forecast-result"' not in resp.text


def test_forecast_skips_when_underlying_analysis_fails(client, monkeypatch):
    async def fake_run_analysis(settings, ticker, timeframe):
        raise AnalysisError(f"Инструмент «{ticker}» не найден среди акций и облигаций")

    monkeypatch.setattr("mysya.web.run_analysis", fake_run_analysis)

    resp = client.post("/forecast", data={"ticker": "NOPE", "timeframe": "D", "horizon": "7"})
    assert resp.status_code == 200
    assert "не найден" in resp.text
    assert 'id="forecast-result"' not in resp.text
