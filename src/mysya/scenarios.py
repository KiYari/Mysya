"""Deterministic multi-horizon trade-scenario engine.

Pure arithmetic over an already-computed :class:`~mysya.analyzer.AnalysisResult`.
No LLM calls, no network calls.
"""

from dataclasses import dataclass

import pandas as pd

from .analyzer import AnalysisResult

STRONG = 0.5
WEAK = 0.2

# (horizon, label, stop_atr_mult, rr_mult, is_leveraged_style)
_HORIZONS: list[tuple[str, str, float, float, bool]] = [
    ("1_day", "1 день (скальпинг)", 0.75, 1.5, True),
    ("7_days", "7 дней (свинг)", 1.5, 2.0, True),
    ("30_days", "30 дней (среднесрок)", 2.5, 2.5, False),
    ("90_days", "90 дней (позиционная)", 4.0, 3.0, False),
    ("90+_days", "90+ дней (долгосрок)", 6.0, 3.5, False),
]

# horizon -> (trend_w, rsi_w, macd_w)
_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "1_day": (0.20, 0.50, 0.30),
    "7_days": (0.35, 0.30, 0.35),
    "30_days": (0.50, 0.20, 0.30),
    "90_days": (0.65, 0.15, 0.20),
    "90+_days": (0.60, 0.15, 0.25),
}

_TREND_SCORE = {"Бычий": 1, "Медвежий": -1, "Флэт": 0}

# Support/resistance are pivots from a fixed lookback window at the current
# timeframe — a meaningful near-term ceiling/floor for a 1-7 day trade, but
# not a valid boundary for where price can go over 30-90+ days. Capping every
# horizon's target at the same S/R level collapsed them onto identical
# numbers once the longer horizons' wider ATR targets overshot it.
_SR_CAP_HORIZONS = {"1_day", "7_days"}


@dataclass
class RiskAnalytics:
    risk_level: str
    max_drawdown_pct: float
    win_rate_pct: float
    invalidation: str


@dataclass
class TimeframeTarget:
    horizon: str
    horizon_label: str
    action: str
    entry: float
    stop_loss: float | None
    take_profit: float | None
    risk_reward: float | None
    rationale: str
    risk: RiskAnalytics


@dataclass
class TradeScenario:
    ticker: str
    instrument_name: str
    currency: str
    targets: list[TimeframeTarget]


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _resolve_atr(result: AnalysisResult) -> float:
    atr = float(result.df["atr"].iloc[-1])
    if pd.isna(atr) or atr <= 0:
        if result.support is not None and result.resistance is not None:
            return (result.resistance - result.support) / 4
        return result.close * 0.01
    return atr


def _component_scores(result: AnalysisResult) -> tuple[int, float, int]:
    trend_score = _TREND_SCORE[result.trend]
    rsi_score = _clip((50 - result.rsi) / 20, -1, 1)

    if result.macd_crossover == "bullish":
        macd_score = 1
    elif result.macd_crossover == "bearish":
        macd_score = -1
    elif result.macd > result.macd_signal:
        macd_score = 1
    elif result.macd < result.macd_signal:
        macd_score = -1
    else:
        macd_score = 0

    return trend_score, rsi_score, macd_score


def _direction(total_score: float) -> str:
    if total_score >= STRONG:
        return "bullish_strong"
    if total_score <= -STRONG:
        return "bearish_strong"
    if total_score >= WEAK:
        return "bullish_weak"
    if total_score <= -WEAK:
        return "bearish_weak"
    return "neutral"


def _action_label(direction: str, leveraged: bool) -> str:
    if direction == "bullish_strong":
        return "Покупать в лонг" if leveraged else "Покупать"
    if direction == "bearish_strong":
        return "Продавать в шорт" if leveraged else "Продавать"
    if direction in ("bullish_weak", "bearish_weak"):
        return "Ожидание подтверждения"
    return "Вне рынка"


def _entry_price(direction: str, result: AnalysisResult) -> float:
    close = result.close
    if direction in ("bullish_strong", "bearish_strong", "neutral"):
        return close
    if direction == "bullish_weak":
        return result.resistance if result.resistance is not None else close * 1.01
    # bearish_weak
    return result.support if result.support is not None else close * 0.99


def _bullish_levels(
    entry: float, atr: float, stop_atr_mult: float, rr_mult: float, result: AnalysisResult, use_sr_cap: bool
) -> tuple[float, float, float]:
    atr_stop = entry - stop_atr_mult * atr
    support, resistance = result.support, result.resistance
    if use_sr_cap and support is not None and support < entry:
        stop_loss = max(atr_stop, support)
    else:
        stop_loss = atr_stop

    take_profit = entry + rr_mult * (entry - stop_loss)
    if use_sr_cap and resistance is not None and resistance > entry:
        take_profit = min(take_profit, resistance)

    risk_reward = (
        (take_profit - entry) / (entry - stop_loss) if entry > stop_loss else float("inf")
    )
    return stop_loss, take_profit, risk_reward


def _bearish_levels(
    entry: float, atr: float, stop_atr_mult: float, rr_mult: float, result: AnalysisResult, use_sr_cap: bool
) -> tuple[float, float, float]:
    atr_stop = entry + stop_atr_mult * atr
    support, resistance = result.support, result.resistance
    if use_sr_cap and resistance is not None and resistance > entry:
        stop_loss = min(atr_stop, resistance)
    else:
        stop_loss = atr_stop

    take_profit = entry - rr_mult * (stop_loss - entry)
    if use_sr_cap and support is not None and support < entry:
        take_profit = max(take_profit, support)

    risk_reward = (
        (entry - take_profit) / (stop_loss - entry) if stop_loss > entry else float("inf")
    )
    return stop_loss, take_profit, risk_reward


def _risk_level(max_drawdown_pct: float) -> str:
    if max_drawdown_pct < 3:
        return "Низкий"
    if max_drawdown_pct < 7:
        return "Умеренный"
    return "Высокий"


def _win_rate(total_score: float, trend_score: int, rsi_score: float, macd_score: int) -> float:
    direction_sign = 1 if total_score > 0 else -1
    agree = sum(
        1
        for component in (trend_score, rsi_score, macd_score)
        if (component > 0 and direction_sign > 0) or (component < 0 and direction_sign < 0)
    )
    win_rate = 50.0 + agree * 13.3
    return round(min(win_rate, 95.0), 1)


def _invalidation(
    direction: str, stop_loss: float | None, result: AnalysisResult
) -> str:
    currency = result.instrument.currency
    if direction in ("bullish_strong", "bullish_weak") and stop_loss is not None:
        return f"Закрепление ниже {stop_loss:.2f} {currency} отменяет сценарий"
    if direction in ("bearish_strong", "bearish_weak") and stop_loss is not None:
        return f"Закрепление выше {stop_loss:.2f} {currency} отменяет сценарий"
    if result.resistance is not None and result.support is not None:
        return (
            f"Нет активного сценария — ожидание пробоя "
            f"{result.resistance:.2f} или {result.support:.2f} {currency}"
        )
    return "Недостаточно уровней для сценария — требуется дополнительное подтверждение"


def _macd_rationale_fragment(result: AnalysisResult) -> str:
    if result.macd_crossover == "bullish":
        return "MACD дал бычье пересечение сигнальной линии"
    if result.macd_crossover == "bearish":
        return "MACD дал медвежье пересечение сигнальной линии"
    if result.macd > result.macd_signal:
        return f"MACD ({result.macd:.3f}) выше сигнальной линии ({result.macd_signal:.3f})"
    if result.macd < result.macd_signal:
        return f"MACD ({result.macd:.3f}) ниже сигнальной линии ({result.macd_signal:.3f})"
    return "MACD совпадает с сигнальной линией"


def _rationale(
    horizon: str,
    direction: str,
    total_score: float,
    result: AnalysisResult,
    override_fired: bool,
) -> str:
    parts = [
        f"Тренд: {result.trend}",
        f"RSI={result.rsi:.1f}",
        _macd_rationale_fragment(result),
    ]
    base = ", ".join(parts) + f". Итоговый score={total_score:.2f} → направление {direction}."
    if override_fired:
        if total_score > 0:
            base += (
                " Применён долгосрочный override: сильная перепроданность в медвежьем "
                "тренде трактуется как тезис накопления (contrarian)."
            )
        else:
            base += (
                " Применён долгосрочный override: сильная перекупленность в бычьем "
                "тренде трактуется как тезис распределения / вершина импульса."
            )
    return base


def _build_target(
    horizon: str,
    label: str,
    stop_atr_mult: float,
    rr_mult: float,
    leveraged: bool,
    result: AnalysisResult,
    atr: float,
    trend_score: int,
    rsi_score: float,
    macd_score: int,
) -> TimeframeTarget:
    trend_w, rsi_w, macd_w = _WEIGHTS[horizon]
    total_score = trend_w * trend_score + rsi_w * rsi_score + macd_w * macd_score

    override_fired = False
    if horizon == "90+_days":
        if result.trend == "Медвежий" and result.rsi <= 25:
            total_score = 0.6
            override_fired = True
        elif result.trend == "Бычий" and result.rsi >= 75:
            total_score = -0.6
            override_fired = True

    direction = _direction(total_score)
    action = _action_label(direction, leveraged)
    entry = _entry_price(direction, result)

    stop_loss: float | None = None
    take_profit: float | None = None
    risk_reward: float | None = None

    use_sr_cap = horizon in _SR_CAP_HORIZONS
    if direction in ("bullish_strong", "bullish_weak"):
        stop_loss, take_profit, risk_reward = _bullish_levels(entry, atr, stop_atr_mult, rr_mult, result, use_sr_cap)
    elif direction in ("bearish_strong", "bearish_weak"):
        stop_loss, take_profit, risk_reward = _bearish_levels(entry, atr, stop_atr_mult, rr_mult, result, use_sr_cap)

    if stop_loss is not None:
        max_drawdown_pct = abs(entry - stop_loss) / entry * 100
    else:
        max_drawdown_pct = 0.0

    if direction == "neutral":
        win_rate_pct = 50.0
        risk_level = "Низкий"
    else:
        risk_level = _risk_level(max_drawdown_pct)
        win_rate_pct = _win_rate(total_score, trend_score, rsi_score, macd_score)

    invalidation = _invalidation(direction, stop_loss, result)
    rationale = _rationale(horizon, direction, total_score, result, override_fired)

    risk = RiskAnalytics(
        risk_level=risk_level,
        max_drawdown_pct=max_drawdown_pct,
        win_rate_pct=win_rate_pct,
        invalidation=invalidation,
    )

    return TimeframeTarget(
        horizon=horizon,
        horizon_label=label,
        action=action,
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_reward=risk_reward,
        rationale=rationale,
        risk=risk,
    )


def build_scenario(result: AnalysisResult) -> TradeScenario:
    atr = _resolve_atr(result)
    trend_score, rsi_score, macd_score = _component_scores(result)

    targets = [
        _build_target(
            horizon, label, stop_atr_mult, rr_mult, leveraged, result, atr, trend_score, rsi_score, macd_score
        )
        for horizon, label, stop_atr_mult, rr_mult, leveraged in _HORIZONS
    ]

    return TradeScenario(
        ticker=result.instrument.ticker,
        instrument_name=result.instrument.name,
        currency=result.instrument.currency,
        targets=targets,
    )
