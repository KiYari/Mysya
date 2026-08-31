"""Overbought/oversold screening — technical (RSI, Bollinger %B / Z-score,
Stochastic Oscillator) and fundamental (equity valuation vs. absolute
thresholds, bond G-spread vs. the real OFZ yield curve).

Technical indicators come from `ta` (already a project dependency) or are
computed directly from already-available Bollinger columns — no
hand-rolled indicator math beyond simple, well-known ratios.

The equity-valuation screen is explicitly NOT a 5-year historical
percentile: T-Bank's GetAssetFundamentals gives only a current TTM/MRQ
snapshot, and MOEX ISS is a market-data API, not a financial-statement
history source — there is no free source for multi-year P/E/P/B/EV-EBITDA
history available to this app. It's a transparent absolute-threshold
heuristic instead, labeled as such rather than dressed up as a percentile
it isn't. The bond G-spread, by contrast, uses the real, live OFZ curve
(see mysya.moex_client.get_ofz_curve) — a genuine market-observed
benchmark, not a fabricated one.

P/E and P/B additionally carry a *self-computed* value alongside T-Bank's
own ready-made ratio — built from a completely separate pipeline (MOEX ISS
capitalization ÷ real standalone RAS net income/equity from FNS's
bo.nalog.gov.ru, see mysya.fns_bfo_client) so the two numbers are a genuine
cross-check rather than a relabeling of the same source. It's only
available for the small hand-verified set of tickers `fns_bfo_client`
covers; everywhere else the self-computed value is `None` with an
explanation of why, never silently omitted.
"""

from dataclasses import dataclass

import pandas as pd
from ta.momentum import StochasticOscillator

from .fns_bfo_client import RasFinancials
from .fundamentals import FundamentalMetrics
from .moex_client import OfzCurvePoint


@dataclass
class TechnicalScreen:
    rsi: float
    rsi_signal: str
    bollinger_pct_b: float | None
    bollinger_z: float | None
    bollinger_signal: str
    stoch_k: float | None
    stoch_d: float | None
    stoch_signal: str


def _rsi_signal(rsi: float) -> str:
    if rsi < 20:
        return "Сильная перепроданность"
    if rsi < 30:
        return "Перепроданность"
    if rsi > 80:
        return "Сильная перекупленность"
    if rsi > 70:
        return "Перекупленность"
    return "Нейтрально"


def _bollinger_pct_b_and_z(df: pd.DataFrame) -> tuple[float | None, float | None]:
    last = df.iloc[-1]
    upper, lower, mid, close = last.get("bb_upper"), last.get("bb_lower"), last.get("bb_mid"), last.get("close")
    if pd.isna(upper) or pd.isna(lower) or pd.isna(mid) or upper == lower:
        return None, None
    pct_b = float((close - lower) / (upper - lower))
    std = (upper - mid) / 2  # Bollinger Bands are mid ± 2*std by construction
    z = float((close - mid) / std) if std else None
    return pct_b, z


def _bollinger_signal(z: float | None) -> str:
    if z is None:
        return "Нет данных"
    if z > 2.0:
        return "Перекупленность (выше верхней полосы)"
    if z < -2.0:
        return "Перепроданность (ниже нижней полосы)"
    return "В границах полос"


def _stochastic(df: pd.DataFrame) -> tuple[float | None, float | None]:
    if len(df) < 14:
        return None, None
    stoch = StochasticOscillator(df["high"], df["low"], df["close"], window=14, smooth_window=3)
    k_series, d_series = stoch.stoch(), stoch.stoch_signal()
    k = float(k_series.iloc[-1]) if pd.notna(k_series.iloc[-1]) else None
    d = float(d_series.iloc[-1]) if pd.notna(d_series.iloc[-1]) else None
    return k, d


def _stoch_signal(k: float | None) -> str:
    if k is None:
        return "Нет данных"
    if k > 80:
        return "Перекупленность"
    if k < 20:
        return "Перепроданность"
    return "Нейтрально"


def build_technical_screen(df: pd.DataFrame, rsi: float) -> TechnicalScreen:
    """Pure/synchronous — needs only the already-computed indicator
    DataFrame and the current RSI, so callers don't need any extra fetch."""
    pct_b, z = _bollinger_pct_b_and_z(df)
    k, d = _stochastic(df)
    return TechnicalScreen(
        rsi=rsi,
        rsi_signal=_rsi_signal(rsi),
        bollinger_pct_b=pct_b,
        bollinger_z=z,
        bollinger_signal=_bollinger_signal(z),
        stoch_k=k,
        stoch_d=d,
        stoch_signal=_stoch_signal(k),
    )


@dataclass
class ValuationMetricSignal:
    label: str
    value: float
    signal: str
    explanation: str
    # Independent cross-check (MOEX capitalization ÷ real RAS net income/
    # equity from FNS) — `None` value+signal with a non-None explanation
    # whenever it isn't available for this ticker (not silently omitted).
    self_computed_value: float | None = None
    self_computed_signal: str | None = None
    self_computed_explanation: str | None = None


@dataclass
class EquityValuationScreen:
    metric_signals: list[ValuationMetricSignal]
    note: str


# (cheap_below, expensive_above) — generic market-wide bands, not
# sector-specific (no free source for sector-median multiples either).
_VALUATION_THRESHOLDS: dict[str, tuple[float, float]] = {
    "P/E": (15.0, 25.0),
    "P/B": (1.0, 3.0),
    "EV/EBITDA": (5.0, 12.0),
}

# The textbook formula for each multiple — shown to the user so the "?"
# tooltip explains what the number actually means, even though this app
# never computes it from scratch (see _VALUATION_SOURCE_FIELD below).
_VALUATION_FORMULAS: dict[str, str] = {
    "P/E": "Цена акции / Прибыль на акцию (TTM)",
    "P/B": "Цена акции / Балансовая стоимость на акцию (капитал компании на 1 акцию)",
    "EV/EBITDA": "(Капитализация + чистый долг − денежные средства) / EBITDA",
}

# T-Bank's GetAssetFundamentals field each multiple is read from verbatim —
# this app receives the ratio pre-computed and never re-derives it from a
# separately-fetched price/earnings or price/book-value pair.
_VALUATION_SOURCE_FIELD: dict[str, str] = {
    "P/E": "pe_ratio_ttm",
    "P/B": "price_to_book_ttm",
    "EV/EBITDA": "ev_to_ebitda_mrq",
}

_VALUATION_NOTE = (
    "Сравнение с фиксированными порогами, а не с 5-летней историей — "
    "T-Bank отдаёт только текущий срез мультипликаторов, исторического "
    "ряда P/E/P/B/EV-EBITDA за прошлые годы через доступные API нет."
)


def _valuation_signal(value: float, cheap_below: float, expensive_above: float) -> str:
    if value <= 0:
        return "Не применимо"
    if value < cheap_below:
        return "Недооценка (дёшево)"
    if value > expensive_above:
        return "Переоценка (дорого)"
    return "Средняя оценка"


def _valuation_explanation(label: str, cheap_below: float, expensive_above: float) -> str:
    return (
        f"{label} = {_VALUATION_FORMULAS[label]}. Значение приходит готовым из T-Bank Invest API "
        f"(GetAssetFundamentals, поле `{_VALUATION_SOURCE_FIELD[label]}`) — само приложение не "
        f"пересчитывает мультипликатор из цены и прибыли/капитала по отдельности, только "
        f"классифицирует уже готовое число. "
        f"Классификация: < {cheap_below:g}x — недооценка, {cheap_below:g}–{expensive_above:g}x — "
        f"средняя оценка, > {expensive_above:g}x — переоценка."
    )


# RAS (форма 1/2) line item each self-computed multiple's denominator reads
# from — see mysya.fns_bfo_client.RasFinancials — plus the human label used
# in the explanation text. EV/EBITDA has none: EBITDA isn't a standard RAS
# line item, so there's nothing to self-compute it from without more
# accounting adjustments than a bare balance-sheet/P&L line gives.
_SELF_COMPUTED_DENOMINATOR: dict[str, str] = {
    "P/E": "net_income_rub",
    "P/B": "equity_rub",
}
_SELF_COMPUTED_RAS_LABEL: dict[str, str] = {
    "P/E": "чистая прибыль (форма 2, стр. 2400)",
    "P/B": "итого капитал (форма 1, стр. 1300)",
}

_SELF_COMPUTED_NO_MOEX_CAP = (
    "Самостоятельный расчёт недоступен: не удалось получить капитализацию с Московской биржи (MOEX ISS)."
)
_SELF_COMPUTED_NO_RAS = (
    "Самостоятельный расчёт недоступен: нет реальной бухгалтерской отчётности РСБУ для этого тикера — "
    "либо тикер не входит в проверенный вручную список сопоставления тикер→ИНН, либо это банк/страховщик "
    "(они отчитываются перед ЦБ РФ, а не перед ФНС, и в этом источнике отсутствуют)."
)


def _self_computed_explanation(label: str, ras: RasFinancials, cheap_below: float, expensive_above: float) -> str:
    return (
        f"Самостоятельный расчёт (не через T-Bank): капитализация — цена акции с Московской биржи "
        f"(MOEX ISS, в реальном времени) × число акций в обращении, делённая на {_SELF_COMPUTED_RAS_LABEL[label]} "
        f"из реальной бухгалтерской отчётности {ras.company_name} за {ras.period} год "
        f"(bo.nalog.gov.ru, ФНС России). Это отдельная (неконсолидированная) отчётность юрлица по РСБУ, "
        f"а не консолидированная группа по МСФО — поэтому значение может заметно отличаться от T-Bank. "
        f"Классификация по тем же порогам: < {cheap_below:g}x — недооценка, {cheap_below:g}–{expensive_above:g}x — "
        f"средняя оценка, > {expensive_above:g}x — переоценка."
    )


def _self_computed_signal(
    label: str, moex_market_cap: float | None, ras: RasFinancials | None, cheap_below: float, expensive_above: float
) -> tuple[float | None, str | None, str]:
    """Returns (value, signal, explanation) — value/signal are `None` when
    unavailable, but explanation always says something concrete rather than
    being left blank."""
    if moex_market_cap is None:
        return None, None, _SELF_COMPUTED_NO_MOEX_CAP
    if ras is None:
        return None, None, _SELF_COMPUTED_NO_RAS

    denominator = getattr(ras, _SELF_COMPUTED_DENOMINATOR[label])
    if denominator is None or denominator == 0:
        return None, None, (
            f"Самостоятельный расчёт недоступен: в отчётности {ras.company_name} за {ras.period} год "
            f"нет значения «{_SELF_COMPUTED_RAS_LABEL[label]}»."
        )

    value = moex_market_cap / denominator
    signal = _valuation_signal(value, cheap_below, expensive_above)
    return value, signal, _self_computed_explanation(label, ras, cheap_below, expensive_above)


def build_equity_valuation_screen(
    metrics: FundamentalMetrics,
    moex_market_cap: float | None = None,
    ras: RasFinancials | None = None,
) -> EquityValuationScreen:
    rows = []
    for label, value in (
        ("P/E", metrics.pe_ratio),
        ("P/B", metrics.price_to_book),
        ("EV/EBITDA", metrics.ev_to_ebitda),
    ):
        if value is not None:
            lo, hi = _VALUATION_THRESHOLDS[label]
            self_value = self_signal = None
            self_explanation = None
            if label in _SELF_COMPUTED_DENOMINATOR:
                self_value, self_signal, self_explanation = _self_computed_signal(
                    label, moex_market_cap, ras, lo, hi
                )
            rows.append(
                ValuationMetricSignal(
                    label=label,
                    value=value,
                    signal=_valuation_signal(value, lo, hi),
                    explanation=_valuation_explanation(label, lo, hi),
                    self_computed_value=self_value,
                    self_computed_signal=self_signal,
                    self_computed_explanation=self_explanation,
                )
            )
    return EquityValuationScreen(metric_signals=rows, note=_VALUATION_NOTE)


@dataclass
class BondGSpreadScreen:
    corporate_ytm_pct: float
    benchmark_ytm_pct: float
    benchmark_duration_years: float
    g_spread_bps: float
    signal: str


def _interpolate_ofz_yield(curve: list[OfzCurvePoint], target_duration_years: float) -> tuple[float, float] | None:
    """Linear interpolation between the two OFZ curve points bracketing
    `target_duration_years` — standard technique, real market yields as
    inputs. `curve` must be sorted by duration (get_ofz_curve already sorts)."""
    if not curve:
        return None
    if target_duration_years <= curve[0].duration_years:
        return curve[0].ytm_pct, curve[0].duration_years
    if target_duration_years >= curve[-1].duration_years:
        return curve[-1].ytm_pct, curve[-1].duration_years
    for lo, hi in zip(curve, curve[1:]):
        if lo.duration_years <= target_duration_years <= hi.duration_years:
            span = hi.duration_years - lo.duration_years
            if span <= 0:
                return lo.ytm_pct, lo.duration_years
            weight = (target_duration_years - lo.duration_years) / span
            return lo.ytm_pct + weight * (hi.ytm_pct - lo.ytm_pct), target_duration_years
    return None


def build_bond_gspread_screen(
    corporate_ytm_pct: float, duration_years: float, ofz_curve: list[OfzCurvePoint]
) -> BondGSpreadScreen | None:
    interpolated = _interpolate_ofz_yield(ofz_curve, duration_years)
    if interpolated is None:
        return None
    benchmark_yield, benchmark_duration = interpolated
    g_spread_bps = (corporate_ytm_pct - benchmark_yield) * 100

    if g_spread_bps > 300:
        signal = "Аномально широкий спред к ОФЗ — рынок закладывает повышенный риск (потенциально дёшево)"
    elif g_spread_bps < 50:
        signal = "Очень узкий спред к ОФЗ — почти безрисковая премия (потенциально дорого)"
    else:
        signal = "Спред в типичном диапазоне"

    return BondGSpreadScreen(
        corporate_ytm_pct=corporate_ytm_pct,
        benchmark_ytm_pct=benchmark_yield,
        benchmark_duration_years=benchmark_duration,
        g_spread_bps=g_spread_bps,
        signal=signal,
    )
