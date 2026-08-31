from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import AverageTrueRange, BollingerBands

from .tbank_client import Coupon, InstrumentInfo

Verdict = str  # "STRONG BUY" | "BUY" | "NEUTRAL" | "SELL" | "STRONG SELL"

SR_LOOKBACK = 60
SR_WINDOW = 5


@dataclass
class TradeLevels:
    entry: float
    stop_loss: float
    take_profit: float
    risk_reward: float


@dataclass
class BondMetrics:
    price_pct: float
    nominal: float
    discount_pct: float
    current_yield: float | None
    days_to_maturity: int | None
    # Real exchange-computed analytics from MOEX ISS (iss.moex.com) — not
    # derivable from T-Bank's own candle/coupon data. `None` when MOEX has
    # no data for this bond or the lookup failed; a hiccup there must never
    # block the rest of the bond analysis.
    ytm_pct: float | None = None
    macaulay_duration_years: float | None = None
    modified_duration_years: float | None = None
    accrued_interest: float | None = None
    # G-spread vs. the real OFZ curve (see mysya.screening.build_bond_gspread_screen)
    g_spread_bps: float | None = None
    g_spread_benchmark_ytm_pct: float | None = None
    g_spread_signal: str | None = None


@dataclass
class AnalysisResult:
    df: pd.DataFrame
    instrument: InstrumentInfo
    timeframe: str
    close: float
    trend: str
    rsi: float
    macd: float
    macd_signal: float
    macd_crossover: str | None
    support: float | None
    resistance: float | None
    verdict: Verdict
    score: int
    trade_levels: TradeLevels | None = None
    bond_metrics: BondMetrics | None = None
    reasons: list[str] = field(default_factory=list)


def _compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_20"] = EMAIndicator(df["close"], window=20).ema_indicator()
    df["ema_50"] = EMAIndicator(df["close"], window=50).ema_indicator()
    df["ema_200"] = EMAIndicator(df["close"], window=200).ema_indicator()

    rsi = RSIIndicator(df["close"], window=14)
    df["rsi"] = rsi.rsi()

    macd = MACD(df["close"], window_slow=26, window_fast=12, window_sign=9)
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()

    bb = BollingerBands(df["close"], window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"] = bb.bollinger_mavg()

    atr = AverageTrueRange(df["high"], df["low"], df["close"], window=14)
    df["atr"] = atr.average_true_range()

    return df


def _find_support_resistance(df: pd.DataFrame, current_price: float) -> tuple[float | None, float | None]:
    recent = df.tail(SR_LOOKBACK)
    window = SR_WINDOW * 2 + 1
    rolling_min = recent["low"].rolling(window, center=True).min()
    rolling_max = recent["high"].rolling(window, center=True).max()

    local_lows = recent.loc[recent["low"] == rolling_min, "low"]
    local_highs = recent.loc[recent["high"] == rolling_max, "high"]

    supports = local_lows[local_lows < current_price]
    resistances = local_highs[local_highs > current_price]

    support = float(supports.max()) if not supports.empty else None
    resistance = float(resistances.min()) if not resistances.empty else None
    return support, resistance


def _classify_trend(price: float, ema50: float, ema200: float) -> str:
    if price > ema50 > ema200:
        return "Бычий"
    if price < ema50 < ema200:
        return "Медвежий"
    return "Флэт"


def _macd_crossover(prev_macd: float, prev_signal: float, macd: float, signal: float) -> str | None:
    if prev_macd - prev_signal < 0 and macd - signal > 0:
        return "bullish"
    if prev_macd - prev_signal > 0 and macd - signal < 0:
        return "bearish"
    return None


def _score_verdict(trend: str, rsi: float, crossover: str | None) -> tuple[int, Verdict, list[str]]:
    score = 0
    reasons: list[str] = []

    if trend == "Бычий":
        score += 2
        reasons.append("Цена выше EMA50 выше EMA200 — восходящий тренд")
    elif trend == "Медвежий":
        score -= 2
        reasons.append("Цена ниже EMA50 ниже EMA200 — нисходящий тренд")

    if rsi < 30:
        score += 1
        reasons.append(f"RSI={rsi:.1f} — зона перепроданности")
    elif rsi > 70:
        score -= 1
        reasons.append(f"RSI={rsi:.1f} — зона перекупленности")

    if crossover == "bullish":
        score += 1
        reasons.append("MACD пересёк сигнальную линию снизу вверх")
    elif crossover == "bearish":
        score -= 1
        reasons.append("MACD пересёк сигнальную линию сверху вниз")

    if score >= 3:
        verdict = "STRONG BUY"
    elif score > 0:
        verdict = "BUY"
    elif score == 0:
        verdict = "NEUTRAL"
    elif score > -3:
        verdict = "SELL"
    else:
        verdict = "STRONG SELL"

    return score, verdict, reasons


def _trade_levels(entry: float, atr: float, support: float | None) -> TradeLevels:
    atr_stop = entry - 1.5 * atr
    if support is not None and support < entry:
        stop_loss = max(atr_stop, support)
    else:
        stop_loss = atr_stop

    risk = entry - stop_loss
    take_profit = entry + 3 * atr
    reward = take_profit - entry
    risk_reward = reward / risk if risk > 0 else float("inf")
    return TradeLevels(entry=entry, stop_loss=stop_loss, take_profit=take_profit, risk_reward=risk_reward)


def _bond_metrics(price_pct: float, instrument: InstrumentInfo, coupons: list[Coupon]) -> BondMetrics:
    nominal = instrument.nominal or 0.0
    discount_pct = price_pct - 100.0

    days_to_maturity = None
    if instrument.maturity_date is not None:
        days_to_maturity = (instrument.maturity_date - datetime.now(timezone.utc)).days

    current_yield = None
    if coupons and nominal > 0 and price_pct > 0:
        annual_coupon_sum = sum(c.pay_one_bond for c in coupons)
        market_price = nominal * price_pct / 100
        current_yield = annual_coupon_sum / market_price * 100

    return BondMetrics(
        price_pct=price_pct,
        nominal=nominal,
        discount_pct=discount_pct,
        current_yield=current_yield,
        days_to_maturity=days_to_maturity,
    )


def analyze_instrument(
    df: pd.DataFrame,
    instrument: InstrumentInfo,
    timeframe: str,
    bond_coupons: list[Coupon] | None = None,
) -> AnalysisResult:
    if len(df) < 30:
        raise ValueError("Недостаточно свечей для анализа (нужно минимум 30)")

    df = _compute_indicators(df)
    last = df.iloc[-1]
    prev = df.iloc[-2]

    close = float(last["close"])
    ema50 = float(last["ema_50"]) if pd.notna(last["ema_50"]) else close
    ema200 = float(last["ema_200"]) if pd.notna(last["ema_200"]) else close
    rsi = float(last["rsi"]) if pd.notna(last["rsi"]) else 50.0
    macd = float(last["macd"]) if pd.notna(last["macd"]) else 0.0
    macd_signal = float(last["macd_signal"]) if pd.notna(last["macd_signal"]) else 0.0
    atr = float(last["atr"]) if pd.notna(last["atr"]) else 0.0

    crossover = None
    if pd.notna(prev["macd"]) and pd.notna(prev["macd_signal"]):
        crossover = _macd_crossover(float(prev["macd"]), float(prev["macd_signal"]), macd, macd_signal)

    trend = _classify_trend(close, ema50, ema200)
    support, resistance = _find_support_resistance(df, close)
    score, verdict, reasons = _score_verdict(trend, rsi, crossover)

    trade_levels = None
    if verdict in ("BUY", "STRONG BUY") and atr > 0:
        trade_levels = _trade_levels(close, atr, support)

    bond_metrics = None
    if instrument.instrument_type == "bond":
        bond_metrics = _bond_metrics(close, instrument, bond_coupons or [])

    return AnalysisResult(
        df=df,
        instrument=instrument,
        timeframe=timeframe,
        close=close,
        trend=trend,
        rsi=rsi,
        macd=macd,
        macd_signal=macd_signal,
        macd_crossover=crossover,
        support=support,
        resistance=resistance,
        verdict=verdict,
        score=score,
        trade_levels=trade_levels,
        bond_metrics=bond_metrics,
        reasons=reasons,
    )
