"""Deterministic multi-algorithm ensemble trade-scenario engine.

Pure arithmetic over an already-computed :class:`~mysya.analyzer.AnalysisResult`.
No LLM calls, no network calls.

Four independent scoring models ("Тренд и импульс", "Волатильность и диапазон",
"Осциллятор и пивоты", "Полосы Боллинджера") each propose their own
entry/stop-loss/take-profit/probability for three horizons (short/medium/
long-term). The horizon's displayed scenario is a confidence-weighted
consensus across the models that agree with the majority direction; the
horizon with the highest consensus probability is flagged as the most likely
scenario.

Every model result and every consensus figure carries the exact inputs and
formula text used to derive it, so the UI can show a genuine calculation
breakdown rather than restating the same numbers without justification.
"""

from dataclasses import dataclass, field

import pandas as pd

from .analyzer import AnalysisResult

STRONG = 0.5
WEAK = 0.2

_TREND_SCORE = {"Бычий": 1, "Медвежий": -1, "Флэт": 0}

MODEL_LABELS: dict[str, str] = {
    "trend": "Тренд и импульс (EMA/MACD/RSI)",
    "volatility": "Волатильность и диапазон (ATR/S-R)",
    "oscillator": "Осциллятор и пивоты (RSI/Pivot)",
    "bollinger": "Полосы Боллинджера (сжатие/расширение)",
}


@dataclass
class _HorizonConfig:
    key: str
    label: str
    stop_atr_mult: float
    rr_mult: float
    leveraged: bool
    # model key -> ensemble weight; must sum to 1.0
    weights: dict[str, float]


# Short-term trades respect the current support/resistance pivot as a real
# near-term boundary; medium/long horizons project ATR-scaled targets that
# legitimately overshoot it, so only the trend/volatility models cap against
# it, and only here.
_HORIZONS: list[_HorizonConfig] = [
    _HorizonConfig(
        "short_term", "Краткосрок (1-7 дней)", 1.2, 2.0, True,
        {"trend": 0.35, "volatility": 0.15, "oscillator": 0.20, "bollinger": 0.30},
    ),
    _HorizonConfig(
        "medium_term", "Среднесрок (14-30 дней)", 2.5, 2.5, False,
        {"trend": 0.30, "volatility": 0.30, "oscillator": 0.25, "bollinger": 0.15},
    ),
    _HorizonConfig(
        "long_term", "Долгосрок (60-90+ дней)", 4.5, 3.0, False,
        {"trend": 0.20, "volatility": 0.35, "oscillator": 0.30, "bollinger": 0.15},
    ),
]


@dataclass
class AlgorithmResult:
    model: str
    name: str
    action: str
    entry: float
    stop_loss: float | None
    take_profit: float | None
    risk_reward: float | None
    probability_pct: float
    trigger: str
    inputs: list[tuple[str, str]]
    formula: str


@dataclass
class ProbabilityFactor:
    model: str
    name: str
    weight_pct: float
    model_probability_pct: float
    contribution_pp: float
    agrees: bool


@dataclass
class RiskAnalytics:
    risk_level: str
    max_drawdown_pct: float
    invalidation: str


@dataclass
class HorizonScenario:
    horizon: str
    horizon_label: str
    action: str
    entry: float
    stop_loss: float | None
    take_profit: float | None
    risk_reward: float | None
    probability_pct: float
    is_most_probable: bool
    explanation: str
    probability_summary: str
    probability_formula: str
    consensus_formula: str
    risk: RiskAnalytics
    algorithms: list[AlgorithmResult] = field(default_factory=list)
    probability_breakdown: list[ProbabilityFactor] = field(default_factory=list)


@dataclass
class TradeScenario:
    ticker: str
    instrument_name: str
    currency: str
    horizons: list[HorizonScenario]


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _resolve_atr(result: AnalysisResult) -> float:
    atr = float(result.df["atr"].iloc[-1])
    if pd.isna(atr) or atr <= 0:
        if result.support is not None and result.resistance is not None:
            return (result.resistance - result.support) / 4
        return result.close * 0.01
    return atr


def _direction(score: float) -> str:
    if score >= STRONG:
        return "bullish_strong"
    if score <= -STRONG:
        return "bearish_strong"
    if score >= WEAK:
        return "bullish_weak"
    if score <= -WEAK:
        return "bearish_weak"
    return "neutral"


def _family(direction: str) -> str:
    if direction in ("bullish_strong", "bullish_weak"):
        return "bullish"
    if direction in ("bearish_strong", "bearish_weak"):
        return "bearish"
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
    return result.support if result.support is not None else close * 0.99


def _directional_levels(
    direction: str,
    entry: float,
    atr: float,
    stop_atr_mult: float,
    rr_mult: float,
    support: float | None,
    resistance: float | None,
    use_cap: bool,
) -> tuple[float | None, float | None, float | None]:
    if direction not in ("bullish", "bearish"):
        return None, None, None

    if direction == "bullish":
        atr_stop = entry - stop_atr_mult * atr
        stop_loss = max(atr_stop, support) if use_cap and support is not None and support < entry else atr_stop
        take_profit = entry + rr_mult * (entry - stop_loss)
        if use_cap and resistance is not None and resistance > entry:
            take_profit = min(take_profit, resistance)
        risk_reward = (take_profit - entry) / (entry - stop_loss) if entry > stop_loss else float("inf")
    else:
        atr_stop = entry + stop_atr_mult * atr
        stop_loss = min(atr_stop, resistance) if use_cap and resistance is not None and resistance > entry else atr_stop
        take_profit = entry - rr_mult * (stop_loss - entry)
        if use_cap and support is not None and support < entry:
            take_profit = max(take_profit, support)
        risk_reward = (entry - take_profit) / (stop_loss - entry) if stop_loss > entry else float("inf")

    return stop_loss, take_profit, risk_reward


def _atr_level_formula(
    family: str, entry: float, atr: float, stop_atr_mult: float, rr_mult: float,
    stop_loss: float | None, take_profit: float | None,
) -> str:
    if family not in ("bullish", "bearish") or stop_loss is None or take_profit is None:
        return "Нейтральный сигнал — уровни сделки не рассчитываются"
    sign_sl = "−" if family == "bullish" else "+"
    sign_tp = "+" if family == "bullish" else "−"
    return (
        f"SL = {entry:.2f} {sign_sl} {stop_atr_mult}×ATR({atr:.2f}) = {stop_loss:.2f}; "
        f"TP = {entry:.2f} {sign_tp} {rr_mult}×|Entry−SL| = {take_profit:.2f}"
    )


def _pivot_levels(df: pd.DataFrame) -> tuple[float, float, float]:
    """Classic pivot point + first support/resistance from the last completed bar."""
    prev = df.iloc[-2]
    high, low, close = float(prev["high"]), float(prev["low"]), float(prev["close"])
    pivot = (high + low + close) / 3
    r1 = 2 * pivot - low
    s1 = 2 * pivot - high
    return pivot, s1, r1


def _bollinger_state(df: pd.DataFrame) -> tuple[str, float, float, float]:
    width = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
    width_now = width.iloc[-1]
    width_avg = width.tail(20).mean()
    bb_mid = float(df["bb_mid"].iloc[-1])

    if pd.isna(width_now) or pd.isna(width_avg) or width_avg == 0:
        return "normal", 0.0, 0.0, bb_mid

    width_now = float(width_now)
    width_avg = float(width_avg)
    if width_now < 0.8 * width_avg:
        return "squeeze", width_now, width_avg, bb_mid
    if width_now > 1.2 * width_avg:
        return "expansion", width_now, width_avg, bb_mid
    return "normal", width_now, width_avg, bb_mid


@dataclass
class _ModelSignal:
    score: float  # in [-1, 1]; sign = direction, magnitude = conviction
    entry: float
    stop_loss: float | None
    take_profit: float | None
    risk_reward: float | None
    probability_pct: float
    trigger: str
    inputs: list[tuple[str, str]]
    formula: str


def _model_trend(result: AnalysisResult, atr: float, cfg: _HorizonConfig) -> _ModelSignal:
    """Model A: EMA50/EMA200 trend alignment + MACD histogram slope + RSI."""
    trend_score = _TREND_SCORE[result.trend]
    rsi_score = _clip((50 - result.rsi) / 20, -1, 1)

    if result.macd_crossover == "bullish":
        macd_score = 1.0
    elif result.macd_crossover == "bearish":
        macd_score = -1.0
    elif result.macd > result.macd_signal:
        macd_score = 1.0
    elif result.macd < result.macd_signal:
        macd_score = -1.0
    else:
        macd_score = 0.0

    hist = result.df["macd_hist"]
    hist_now = float(hist.iloc[-1]) if pd.notna(hist.iloc[-1]) else 0.0
    hist_prev = float(hist.iloc[-2]) if len(hist) > 1 and pd.notna(hist.iloc[-2]) else hist_now
    hist_slope = _clip((hist_now - hist_prev) * 5, -1, 1)
    macd_component = macd_score * 0.7 + hist_slope * 0.3

    score = _clip(0.4 * trend_score + 0.3 * rsi_score + 0.3 * macd_component, -1, 1)
    direction = _direction(score)
    family = _family(direction)
    entry = _entry_price(direction, result)
    use_cap = cfg.key == "short_term"
    stop_loss, take_profit, risk_reward = _directional_levels(
        family, entry, atr, cfg.stop_atr_mult, cfg.rr_mult, result.support, result.resistance, use_cap
    )

    components = {
        "тренд EMA50/EMA200": trend_score,
        "RSI": rsi_score,
        "гистограмма MACD": macd_component,
    }
    lead = max(components, key=lambda k: abs(components[k]))
    trigger = f"Ведущий фактор — {lead} (вклад {components[lead]:+.2f})"

    probability = _clip(50 + 45 * abs(score), 30, 95)

    inputs = [
        ("Тренд (EMA50 vs EMA200)", result.trend),
        ("RSI(14)", f"{result.rsi:.1f}"),
        ("MACD / Signal", f"{result.macd:.3f} / {result.macd_signal:.3f}"),
        ("Наклон гистограммы MACD", f"{hist_slope:+.2f}"),
    ]
    formula = (
        f"score = 0.4×{trend_score:+d} + 0.3×{rsi_score:+.2f} + 0.3×{macd_component:+.2f} = {score:+.2f}. "
        + _atr_level_formula(family, entry, atr, cfg.stop_atr_mult, cfg.rr_mult, stop_loss, take_profit)
    )
    return _ModelSignal(score, entry, stop_loss, take_profit, risk_reward, probability, trigger, inputs, formula)


def _model_volatility(result: AnalysisResult, atr: float, cfg: _HorizonConfig) -> _ModelSignal:
    """Model B: pure trend direction, targets bounded by the ATR channel and S/R."""
    score = float(_TREND_SCORE[result.trend])
    direction = _direction(score)
    family = _family(direction)
    entry = _entry_price(direction, result)
    stop_loss, take_profit, risk_reward = _directional_levels(
        family, entry, atr, cfg.stop_atr_mult, cfg.rr_mult, result.support, result.resistance, True
    )

    if family == "bullish" and result.resistance is not None:
        room = result.resistance - entry
        trigger = f"Растущий тренд, до сопротивления {result.resistance:.2f} ещё {room / atr:.1f} ATR" if atr > 0 else "Растущий тренд к сопротивлению"
    elif family == "bearish" and result.support is not None:
        room = entry - result.support
        trigger = f"Падающий тренд, до поддержки {result.support:.2f} ещё {room / atr:.1f} ATR" if atr > 0 else "Падающий тренд к поддержке"
    else:
        trigger = "Тренд не выражен — диапазонная модель нейтральна"

    if take_profit is not None and atr > 0:
        room = abs(take_profit - entry)
        probability = _clip(45 + min(30, room / atr * 4), 30, 90)
    else:
        probability = 40.0

    inputs = [
        ("Тренд (EMA50 vs EMA200)", result.trend),
        ("ATR", f"{atr:.2f}"),
        ("Поддержка", f"{result.support:.2f}" if result.support is not None else "—"),
        ("Сопротивление", f"{result.resistance:.2f}" if result.resistance is not None else "—"),
    ]
    formula = (
        f"score = trend = {score:+.1f}. "
        + _atr_level_formula(family, entry, atr, cfg.stop_atr_mult, cfg.rr_mult, stop_loss, take_profit)
        + " (ограничено ближайшим S/R)"
    )
    return _ModelSignal(score, entry, stop_loss, take_profit, risk_reward, probability, trigger, inputs, formula)


def _model_oscillator(result: AnalysisResult, atr: float, cfg: _HorizonConfig) -> _ModelSignal:
    """Model C: RSI extremes + pivot-point structure, reversal-oriented."""
    score = _clip((50 - result.rsi) / 20, -1, 1)
    direction = _direction(score)
    family = _family(direction)
    entry = _entry_price(direction, result)

    pivot, s1, r1 = _pivot_levels(result.df)
    stop_loss, take_profit, risk_reward = _directional_levels(
        family, entry, atr, cfg.stop_atr_mult, cfg.rr_mult, s1, r1, True
    )

    extreme = " (экстремум)" if result.rsi <= 30 or result.rsi >= 70 else ""
    trigger = f"RSI={result.rsi:.1f}{extreme}, пивот R1={r1:.2f} / S1={s1:.2f}"

    probability = _clip(50 + 20 * abs(score) + (15 if extreme else 0), 30, 95)

    inputs = [
        ("RSI(14)", f"{result.rsi:.1f}{extreme}"),
        ("Пивот (P)", f"{pivot:.2f}"),
        ("Сопротивление R1", f"{r1:.2f}"),
        ("Поддержка S1", f"{s1:.2f}"),
    ]
    formula = (
        f"score = clip((50−RSI)/20) = {score:+.2f}. "
        + _atr_level_formula(family, entry, atr, cfg.stop_atr_mult, cfg.rr_mult, stop_loss, take_profit)
        + " (ограничено пивот-уровнями S1/R1 вместо S/R)"
    )
    return _ModelSignal(score, entry, stop_loss, take_profit, risk_reward, probability, trigger, inputs, formula)


def _model_bollinger(result: AnalysisResult, atr: float, cfg: _HorizonConfig) -> _ModelSignal:
    """Model D: Bollinger Band squeeze (breakout continuation) / expansion (mean reversion)."""
    state, width_now, width_avg, bb_mid = _bollinger_state(result.df)
    trend_score = _TREND_SCORE[result.trend]

    inputs = [
        ("Состояние полос", {"squeeze": "Сжатие", "expansion": "Расширение", "normal": "Обычный диапазон"}[state]),
        ("Ширина полос (сейчас)", f"{width_now:.4f}"),
        ("Ширина полос (среднее 20)", f"{width_avg:.4f}"),
        ("Средняя линия (mid)", f"{bb_mid:.2f}"),
    ]

    if state == "squeeze":
        score = float(trend_score)
        direction = _direction(score)
        family = _family(direction)
        entry = _entry_price(direction, result)
        stop_loss, take_profit, risk_reward = _directional_levels(
            family, entry, atr, cfg.stop_atr_mult, cfg.rr_mult, None, None, False
        )
        trigger = f"Сжатие полос Боллинджера (ширина {width_now:.4f} vs средняя {width_avg:.4f}) — ожидается выход по тренду"
        probability = 70.0
        formula = (
            f"Сжатие: ширина {width_now:.4f} < 0.8×{width_avg:.4f} → направление = тренд ({result.trend}). "
            + _atr_level_formula(family, entry, atr, cfg.stop_atr_mult, cfg.rr_mult, stop_loss, take_profit)
        )
    elif state == "expansion":
        entry = result.close
        if entry > bb_mid:
            score = -0.6
        elif entry < bb_mid:
            score = 0.6
        else:
            score = 0.0
        direction = _direction(score)
        family = _family(direction)
        if direction == "bullish_weak":
            stop_loss = entry - cfg.stop_atr_mult * atr
            take_profit = bb_mid
            risk_reward = (take_profit - entry) / (entry - stop_loss) if entry > stop_loss else float("inf")
        elif direction == "bearish_weak":
            stop_loss = entry + cfg.stop_atr_mult * atr
            take_profit = bb_mid
            risk_reward = (entry - take_profit) / (stop_loss - entry) if stop_loss > entry else float("inf")
        else:
            stop_loss = take_profit = risk_reward = None
        trigger = f"Расширение полос Боллинджера — ожидается возврат к средней линии {bb_mid:.2f}"
        probability = 60.0
        if stop_loss is not None:
            sign = "−" if family == "bullish" else "+"
            formula = (
                f"Расширение: цена {entry:.2f} {'>' if entry > bb_mid else '<'} средней {bb_mid:.2f} → разворот к середине. "
                f"TP = mid = {take_profit:.2f}; SL = {entry:.2f} {sign} {cfg.stop_atr_mult}×ATR({atr:.2f}) = {stop_loss:.2f}"
            )
        else:
            formula = "Расширение полос без явного отклонения от средней — сигнал нейтрален"
    else:
        score = trend_score * 0.5
        direction = _direction(score)
        family = _family(direction)
        entry = _entry_price(direction, result)
        stop_loss, take_profit, risk_reward = _directional_levels(
            family, entry, atr, cfg.stop_atr_mult, cfg.rr_mult, None, None, False
        )
        trigger = "Полосы Боллинджера в обычном диапазоне — нейтральный сигнал"
        probability = 45.0
        formula = (
            f"Обычный диапазон: score = 0.5×тренд = {score:+.2f}. "
            + _atr_level_formula(family, entry, atr, cfg.stop_atr_mult, cfg.rr_mult, stop_loss, take_profit)
        )

    return _ModelSignal(score, entry, stop_loss, take_profit, risk_reward, probability, trigger, inputs, formula)


_MODEL_FUNCS = {
    "trend": _model_trend,
    "volatility": _model_volatility,
    "oscillator": _model_oscillator,
    "bollinger": _model_bollinger,
}


def _risk_level(max_drawdown_pct: float) -> str:
    if max_drawdown_pct < 3:
        return "Низкий"
    if max_drawdown_pct < 7:
        return "Умеренный"
    return "Высокий"


def _consensus_invalidation(family: str, stop_loss: float | None, result: AnalysisResult) -> str:
    currency = result.instrument.currency
    if family == "bullish" and stop_loss is not None:
        return f"Закрепление ниже {stop_loss:.2f} {currency} отменяет сценарий"
    if family == "bearish" and stop_loss is not None:
        return f"Закрепление выше {stop_loss:.2f} {currency} отменяет сценарий"
    return "Модели не сформировали консенсус — активного сценария нет"


def _build_horizon(cfg: _HorizonConfig, result: AnalysisResult, atr: float) -> HorizonScenario:
    signals: dict[str, _ModelSignal] = {
        key: func(result, atr, cfg) for key, func in _MODEL_FUNCS.items()
    }

    consensus_score = sum(cfg.weights[key] * sig.score for key, sig in signals.items())
    consensus_direction = _direction(consensus_score)
    consensus_family = _family(consensus_direction)
    action = _action_label(consensus_direction, cfg.leveraged)

    agreeing = [
        (key, sig) for key, sig in signals.items()
        if consensus_family != "neutral" and _family(_direction(sig.score)) == consensus_family
    ]
    agreeing_keys = {key for key, _ in agreeing}

    probability_breakdown = [
        ProbabilityFactor(
            model=key,
            name=MODEL_LABELS[key],
            weight_pct=round(cfg.weights[key] * 100, 1),
            model_probability_pct=round(sig.probability_pct, 1),
            contribution_pp=round(cfg.weights[key] * sig.probability_pct, 1),
            agrees=key in agreeing_keys,
        )
        for key, sig in signals.items()
    ]

    if agreeing:
        weight_sum = sum(cfg.weights[key] for key, _ in agreeing)
        entry = sum(cfg.weights[key] * sig.entry for key, sig in agreeing) / weight_sum
        stop_candidates = [(key, sig.stop_loss) for key, sig in agreeing if sig.stop_loss is not None]
        take_candidates = [(key, sig.take_profit) for key, sig in agreeing if sig.take_profit is not None]
        stop_loss = (
            sum(cfg.weights[k] * v for k, v in stop_candidates) / sum(cfg.weights[k] for k, _ in stop_candidates)
            if stop_candidates else None
        )
        take_profit = (
            sum(cfg.weights[k] * v for k, v in take_candidates) / sum(cfg.weights[k] for k, _ in take_candidates)
            if take_candidates else None
        )
        if stop_loss is not None and take_profit is not None:
            if consensus_family == "bullish" and entry > stop_loss:
                risk_reward = (take_profit - entry) / (entry - stop_loss)
            elif consensus_family == "bearish" and stop_loss > entry:
                risk_reward = (entry - take_profit) / (stop_loss - entry)
            else:
                risk_reward = None
        else:
            risk_reward = None

        raw_probability = sum(cfg.weights[key] * sig.probability_pct for key, sig in agreeing) / weight_sum
        scale = 0.5 + 0.5 * weight_sum
        probability_pct = round(_clip(raw_probability * scale, 5, 97), 1)

        dominant_key = max(agreeing, key=lambda kv: cfg.weights[kv[0]])[0]
        dominant_trigger = signals[dominant_key].trigger
        probability_summary = (
            f"{cfg.label}: вероятность {probability_pct:.0f}% — {dominant_trigger}. "
            f"За направление «{action}» высказались {len(agreeing)} из {len(signals)} моделей "
            f"(суммарный вес {weight_sum * 100:.0f}%)."
        )
        contributions = " + ".join(f"{f.contribution_pp:.1f}пп" for f in probability_breakdown if f.agrees)
        probability_formula = (
            f"P = (Σ вес×P согласных моделей) / Σвес = ({contributions}) / {weight_sum:.2f} = {raw_probability:.1f}%. "
            f"Итог = {raw_probability:.1f}% × коэфф. согласованности (0.5+0.5×{weight_sum:.2f}={scale:.2f}) = {probability_pct:.1f}%"
        )
        consensus_formula = (
            f"Entry = Σ(вес×Entry) / Σвес по {len(agreeing)} согласным моделям = {entry:.2f}. "
            f"SL/TP усреднены тем же способом" + (f" → SL={stop_loss:.2f}, TP={take_profit:.2f}" if stop_loss is not None else "")
        )
    else:
        entry = result.close
        stop_loss = take_profit = risk_reward = None
        probability_pct = 35.0
        probability_summary = f"{cfg.label}: модели расходятся во мнениях — чёткого консенсуса нет."
        probability_formula = "Консенсус не сформирован (модели разошлись по направлению) — используется базовая вероятность 35%"
        consensus_formula = "Нет согласных моделей — Entry = текущая цена, уровни сделки не рассчитываются"

    max_drawdown_pct = abs(entry - stop_loss) / entry * 100 if stop_loss is not None else 0.0
    risk_level = _risk_level(max_drawdown_pct) if consensus_family != "neutral" else "Низкий"
    invalidation = _consensus_invalidation(consensus_family, stop_loss, result)

    algorithms = [
        AlgorithmResult(
            model=key,
            name=MODEL_LABELS[key],
            action=_action_label(_direction(sig.score), cfg.leveraged),
            entry=sig.entry,
            stop_loss=sig.stop_loss,
            take_profit=sig.take_profit,
            risk_reward=sig.risk_reward,
            probability_pct=round(sig.probability_pct, 1),
            trigger=sig.trigger,
            inputs=sig.inputs,
            formula=sig.formula,
        )
        for key, sig in signals.items()
    ]

    return HorizonScenario(
        horizon=cfg.key,
        horizon_label=cfg.label,
        action=action,
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_reward=risk_reward,
        probability_pct=probability_pct,
        is_most_probable=False,
        explanation="",
        probability_summary=probability_summary,
        probability_formula=probability_formula,
        consensus_formula=consensus_formula,
        risk=RiskAnalytics(risk_level=risk_level, max_drawdown_pct=max_drawdown_pct, invalidation=invalidation),
        algorithms=algorithms,
        probability_breakdown=probability_breakdown,
    )


def build_scenario(result: AnalysisResult) -> TradeScenario:
    atr = _resolve_atr(result)
    horizons = [_build_horizon(cfg, result, atr) for cfg in _HORIZONS]

    winner = max(horizons, key=lambda h: h.probability_pct)
    for h in horizons:
        h.is_most_probable = h is winner
        h.explanation = f"★ {h.probability_summary}" if h is winner else ""

    return TradeScenario(
        ticker=result.instrument.ticker,
        instrument_name=result.instrument.name,
        currency=result.instrument.currency,
        horizons=horizons,
    )
