"""Fundamental & financial-health analysis — layered on top of the existing
technical engine, not a replacement for it.

Every ratio here comes directly from T-Bank's own `GetAssetFundamentals`
endpoint (`StatisticResponse`) — no third-party financial-data provider, no
scraping, no fabricated numbers. The health score and combined verdict are
pure point-based arithmetic on those fields; nothing here calls an LLM,
including the "summary" text, which is templated from the score's actual
contributing factors rather than generated. It's an "автоматическое резюме"
(automatic summary), not an "AI summary" — this app never calls an LLM, and
the label shouldn't imply otherwise.

T-Bank's fundamentals feed uses a bare 0.0 for genuinely-missing data (proto3
doubles have no null), which is indistinguishable from a true zero for some
fields. For ratios/multiples that can't realistically be exactly zero for an
operating company (P/E, P/B, EV/EBITDA, ROE, debt/EBITDA, FCF, fixed-charge
coverage, market cap), a literal 0.0 is treated as "not reported" rather than
a real value. Dividend yield and payout ratio are the exception — 0% is a
completely normal, real value for a non-dividend payer, so those are taken
at face value.

There is no "Interest Coverage Ratio" field in T-Bank's feed; the closest
real metric is Fixed Charge Coverage (`fixed_charge_coverage_ratio_fy`), a
related but not identical concept, and it's labeled as such rather than
mislabeled. There's also no historical (multi-year) balance-sheet series or
debt-maturity schedule available from this API — only one current TTM/MRQ
snapshot — so the "detailed report" view below surfaces more of that same
real snapshot (52-week range, beta, free float, 5-year change figures, ...)
rather than fabricating a time series that doesn't exist.

`build_recommendation` and `project_revenue` back the standalone fundamentals
card on the web UI: a single long-horizon buy/hold/avoid call (same
quality + consensus-target blend as the ensemble's fundamental model), plus
a revenue projection chart that compounds the real reported 3-year CAGR
forward — an extrapolation of the current trend, explicitly not an
analyst or company forecast. Macro data (key rate, inflation) and insider
transactions aren't exposed by T-Bank's API at all (`MACRO_NOTE`).
"""

from dataclasses import dataclass

from .tbank_client import ConsensusForecastsItem, StatisticResponse, quotation_to_float


def _or_na(value: float) -> float | None:
    return value if value != 0.0 else None


@dataclass
class FundamentalMetrics:
    currency: str
    market_cap: float | None
    pe_ratio: float | None
    price_to_sales: float | None
    price_to_book: float | None
    ev_to_ebitda: float | None
    net_debt_to_ebitda: float | None
    fixed_charge_coverage: float | None
    free_cash_flow: float | None
    roe_pct: float | None
    roic_pct: float | None
    net_margin_pct: float | None
    revenue_ttm: float | None
    revenue_growth_3y_pct: float | None
    dividend_yield_pct: float | None
    dividend_yield_is_forward: bool
    payout_ratio_pct: float | None
    # Extended fields, real but not shown on the compact card — surfaced by
    # the "detailed report" deep-dive instead.
    high_52w: float | None
    low_52w: float | None
    beta: float | None
    free_float_pct: float | None
    shares_outstanding: float | None
    revenue_change_5y_pct: float | None
    ebitda_change_5y_pct: float | None
    total_debt_change_5y_pct: float | None
    buy_back_ttm: float | None
    number_of_employees: float | None


def from_statistic(stat: StatisticResponse) -> FundamentalMetrics:
    # Forward yield is often unpopulated between announcement cycles even
    # for a real dividend payer — fall back to the trailing TTM yield rather
    # than showing a misleading 0% for a company that clearly pays dividends.
    if stat.forward_annual_dividend_yield != 0.0:
        dividend_yield_pct = stat.forward_annual_dividend_yield
        dividend_yield_is_forward = True
    elif stat.dividend_yield_daily_ttm != 0.0:
        dividend_yield_pct = stat.dividend_yield_daily_ttm
        dividend_yield_is_forward = False
    else:
        dividend_yield_pct = None
        dividend_yield_is_forward = False

    return FundamentalMetrics(
        currency=stat.currency,
        market_cap=_or_na(stat.market_capitalization),
        pe_ratio=_or_na(stat.pe_ratio_ttm),
        price_to_sales=_or_na(stat.price_to_sales_ttm),
        price_to_book=_or_na(stat.price_to_book_ttm),
        ev_to_ebitda=_or_na(stat.ev_to_ebitda_mrq),
        net_debt_to_ebitda=_or_na(stat.net_debt_to_ebitda),
        fixed_charge_coverage=_or_na(stat.fixed_charge_coverage_ratio_fy),
        free_cash_flow=_or_na(stat.free_cash_flow_ttm),
        roe_pct=_or_na(stat.roe),
        roic_pct=_or_na(stat.roic),
        net_margin_pct=_or_na(stat.net_margin_mrq),
        revenue_ttm=_or_na(stat.revenue_ttm),
        revenue_growth_3y_pct=_or_na(stat.three_year_annual_revenue_growth_rate),
        dividend_yield_pct=dividend_yield_pct,
        dividend_yield_is_forward=dividend_yield_is_forward,
        payout_ratio_pct=_or_na(stat.dividend_payout_ratio_fy),
        high_52w=_or_na(stat.high_price_last_52_weeks),
        low_52w=_or_na(stat.low_price_last_52_weeks),
        beta=_or_na(stat.beta),
        free_float_pct=_or_na(stat.free_float * 100) if stat.free_float else None,
        shares_outstanding=_or_na(stat.shares_outstanding),
        revenue_change_5y_pct=_or_na(stat.revenue_change_five_years),
        ebitda_change_5y_pct=_or_na(stat.ebitda_change_five_years),
        total_debt_change_5y_pct=_or_na(stat.total_debt_change_five_years),
        buy_back_ttm=_or_na(stat.buy_back_ttm),
        number_of_employees=_or_na(stat.number_of_employees),
    )


def has_usable_data(metrics: FundamentalMetrics) -> bool:
    """True if T-Bank actually returned something — market cap is the most
    reliable "this asset is covered at all" signal in the feed."""
    return metrics.market_cap is not None


_RECOMMENDATION_LABELS = {1: "Покупать", 2: "Держать", 3: "Продавать"}


@dataclass
class AnalystConsensus:
    currency: str
    target_price: float | None
    target_low: float | None
    target_high: float | None
    buy_count: int
    hold_count: int
    sell_count: int
    recommendation: str | None


def from_consensus_item(item: ConsensusForecastsItem) -> AnalystConsensus:
    """Convert a real T-Bank `ConsensusForecastsItem` (analyst target price +
    buy/hold/sell counts, GetConsensusForecasts) — a genuinely directional
    real-world signal, not a derived one."""
    target_price = quotation_to_float(item.best_target_price)
    return AnalystConsensus(
        currency=item.currency,
        target_price=target_price if target_price > 0 else None,
        target_low=_or_na(quotation_to_float(item.best_target_low)),
        target_high=_or_na(quotation_to_float(item.best_target_high)),
        buy_count=item.total_buy_recommend,
        hold_count=item.total_hold_recommend,
        sell_count=item.total_sell_recommend,
        recommendation=_RECOMMENDATION_LABELS.get(int(item.consensus)),
    )


@dataclass
class FundamentalContext:
    """Bundle passed into the ensemble's fundamental model — `None` fields
    mean "no data for this instrument", not "zero"."""
    metrics: FundamentalMetrics | None
    consensus: AnalystConsensus | None


@dataclass
class HealthScore:
    score: int
    label: str
    emoji: str
    factors: list[str]


def compute_health_score(metrics: FundamentalMetrics) -> HealthScore:
    """0-100, starting from a neutral 50 and adding/subtracting points for
    each rule that fires. A metric that's N/A contributes nothing either
    way — missing data isn't penalized, it just doesn't move the score."""
    points = 0
    factors: list[str] = []

    if metrics.net_debt_to_ebitda is not None:
        if metrics.net_debt_to_ebitda < 2.0:
            points += 20
            factors.append(f"низкая долговая нагрузка (Net Debt/EBITDA={metrics.net_debt_to_ebitda:.1f}x)")
        elif metrics.net_debt_to_ebitda > 3.5:
            points -= 25
            factors.append(f"высокая долговая нагрузка (Net Debt/EBITDA={metrics.net_debt_to_ebitda:.1f}x)")

    if metrics.pe_ratio is not None and metrics.pe_ratio < 15:
        points += 15
        factors.append(f"невысокая оценка по P/E ({metrics.pe_ratio:.1f}x)")

    if metrics.free_cash_flow is not None and metrics.free_cash_flow > 0:
        points += 15
        factors.append("положительный свободный денежный поток")

    if metrics.roe_pct is not None and metrics.roe_pct > 15:
        points += 15
        factors.append(f"высокая рентабельность капитала (ROE={metrics.roe_pct:.1f}%)")

    if (
        metrics.payout_ratio_pct is not None
        and metrics.payout_ratio_pct < 80
        and metrics.dividend_yield_pct
    ):
        points += 15
        factors.append(f"устойчивая див. политика (payout={metrics.payout_ratio_pct:.0f}%)")

    score = max(0, min(100, 50 + points))

    if score > 70:
        label, emoji = "Высокое качество", "🟢"
    elif score < 40:
        label, emoji = "Слабое качество", "🔴"
    else:
        label, emoji = "Умеренное качество", "🟡"

    return HealthScore(score=score, label=label, emoji=emoji, factors=factors)


def _technical_bias(verdict: str) -> str:
    if verdict in ("STRONG BUY", "BUY"):
        return "bullish"
    if verdict in ("STRONG SELL", "SELL"):
        return "bearish"
    return "neutral"


def combined_verdict(technical_verdict: str, health: HealthScore) -> str | None:
    """A hybrid label layered on top of the plain technical verdict —
    `None` when there's no strong combined signal (neutral technicals, or a
    health score in the ambiguous 40-70 middle band), in which case callers
    should keep showing the original technical verdict unchanged."""
    bias = _technical_bias(technical_verdict)
    if bias == "bullish" and health.score > 70:
        return "STRONG BUY"
    if bias == "bullish" and health.score < 40:
        return "SPECULATIVE BUY"
    if bias == "bearish" and health.score > 70:
        return "VALUE TRAP / WAIT"
    if bias == "bearish" and health.score < 40:
        return "STRONG SELL / AVOID"
    return None


def build_summary(technical_verdict: str, health: HealthScore) -> str:
    """Deterministic templated paragraph — not LLM-generated. Built from
    whichever score factors actually fired, plus the technical bias."""
    bias = _technical_bias(technical_verdict)
    technical_clause = {
        "bullish": "Технически инструмент сейчас в восходящем движении",
        "bearish": "Технически инструмент сейчас в нисходящем движении",
        "neutral": "Технически ситуация неопределённая — явного тренда нет",
    }[bias]

    if health.factors:
        fundamental_clause = "Из фундаментальных факторов выделяются: " + "; ".join(health.factors)
    else:
        fundamental_clause = "Фундаментальных данных недостаточно для выраженных выводов"

    return f"{fundamental_clause}. {technical_clause}."


@dataclass
class FundamentalReport:
    metrics: FundamentalMetrics
    health: HealthScore
    combined_verdict: str | None
    summary: str
    consensus: AnalystConsensus | None = None


def build_report(
    metrics: FundamentalMetrics, technical_verdict: str, consensus: AnalystConsensus | None = None
) -> FundamentalReport | None:
    if not has_usable_data(metrics):
        return None
    health = compute_health_score(metrics)
    return FundamentalReport(
        metrics=metrics,
        health=health,
        combined_verdict=combined_verdict(technical_verdict, health),
        summary=build_summary(technical_verdict, health),
        consensus=consensus,
    )


# Plain-language definitions for the standalone fundamentals card — the
# user's own glossary text, kept verbatim rather than paraphrased, so each
# number on the card is immediately explained in place.
METRIC_GLOSSARY: dict[str, tuple[str, str]] = {
    "pe": ("P/E (Price to Earnings)", "Отношение цены к чистой прибыли. Показывает, за сколько лет окупаются инвестиции при текущей прибыли."),
    "ps": ("P/S (Price to Sales)", "Отношение цены к выручке. Полезно для оценки растущих или временно убыточных компаний."),
    "ev_ebitda": ("EV/EBITDA", "Стоимость компании с учётом чистого долга к операционной прибыли до вычета амортизации и налогов. Позволяет сравнивать компании с разной структурой капитала и долга."),
    "pb": ("P/B (Price to Book)", "Отношение цены к балансовой стоимости (активам за вычетом обязательств). Актуально для банков, страховых и тяжёлых сырьевых компаний."),
    "net_debt_ebitda": ("Net Debt / EBITDA", "Ключевой показатель риска банкротства и долгового давления. Значение выше 2.5–3.0x часто сигнализирует о высокой нагрузке, особенно в периоды высоких процентных ставок."),
    "interest_coverage": ("Fixed Charge Coverage (аналог Interest Coverage)", "Показывает, насколько легко компании обслуживать свои кредиты. В API T-Bank нет отдельного Interest Coverage Ratio — это ближайший реальный аналог."),
    "fcf": ("FCF (Free Cash Flow)", "Реальные свободные деньги после капитальных затрат (CAPEX). Именно из FCF выплачиваются дивиденды, гасятся долги и финансируются байбэки."),
    "roe": ("ROE (Return on Equity)", "Рентабельность собственного капитала — насколько эффективно менеджмент генерирует доходность на вложенные акционерами средства."),
    "roic": ("ROIC (Return on Invested Capital)", "Рентабельность всего инвестированного капитала (включая долг), не только собственного — более строгая мера эффективности менеджмента."),
    "revenue_growth": ("Revenue Growth (CAGR)", "Среднегодовой темп роста выручки за 3 года."),
    "net_margin": ("Net Margin", "Чистая маржинальность бизнеса — доля чистой прибыли в выручке."),
    "dividend_yield": ("Dividend Yield (%)", "Текущая дивидендная доходность к цене акции."),
    "payout_ratio": ("Payout Ratio", "Доля чистой прибыли, направляемая на выплаты. Если стабильно выше 80–100%, дивиденды находятся под угрозой снижения."),
    "buyback": ("Buyback (обратный выкуп акций)", "Сокращение количества акций в обращении, которое увеличивает прибыль на акцию (EPS) для оставшихся инвесторов."),
    "consensus": ("Консенсус-прогноз аналитиков", "Ожидания рынка по целевой цене (Target Price) на основе покрывающих компанию аналитиков."),
}

# Not available through T-Bank Invest API at all — no endpoint exposes these,
# shown on the card as an explicit gap rather than silently omitted.
MACRO_NOTE = (
    "Ключевая ставка/инфляция и сделки инсайдеров/мажоритариев не отдаются T-Bank Invest API "
    "ни в каком виде — здесь их физически неоткуда взять без стороннего источника данных."
)


@dataclass
class FundamentalRecommendation:
    action: str
    entry: float
    stop_loss: float | None
    take_profit: float | None
    risk_reward: float | None
    horizon_label: str
    rationale: str


_REC_STRONG = 0.5
_REC_WEAK = 0.2
# Long-horizon-style multiples — a fundamentals thesis plays out over months,
# not days, so this uses the same kind of wide ATR multiple as the ensemble's
# long_term horizon rather than a short-term one.
_REC_STOP_ATR_MULT = 4.5
_REC_RR_MULT = 3.0


def build_recommendation(
    metrics: FundamentalMetrics,
    consensus: AnalystConsensus | None,
    close: float,
    atr: float,
    support: float | None,
    resistance: float | None,
) -> FundamentalRecommendation:
    """A standalone buy/hold/avoid recommendation from fundamentals alone —
    the same quality-tilt + analyst-consensus-target blend the ensemble's
    fundamental model uses, but as one flat recommendation rather than per
    horizon. Fundamentals are inherently a long-horizon thesis, so this
    always uses the ensemble's long_term-style ATR multiples."""
    health = compute_health_score(metrics)
    quality_tilt = max(-1.0, min(1.0, (health.score - 50) / 50))

    target_signal = None
    upside_pct = None
    if consensus is not None and consensus.target_price is not None and close > 0:
        upside_pct = (consensus.target_price - close) / close * 100
        target_signal = max(-1.0, min(1.0, upside_pct / 15))

    score = 0.65 * target_signal + 0.35 * quality_tilt if target_signal is not None else quality_tilt

    if score >= _REC_STRONG:
        action = "Покупать"
    elif score <= -_REC_STRONG:
        action = "Продавать"
    elif score >= _REC_WEAK:
        action = "Накапливать (слабый сигнал)"
    elif score <= -_REC_WEAK:
        action = "Сокращать (слабый сигнал)"
    else:
        action = "Держать / вне рынка"

    entry = close
    stop_loss = take_profit = risk_reward = None
    if score >= _REC_WEAK:
        atr_stop = entry - _REC_STOP_ATR_MULT * atr
        stop_loss = max(atr_stop, support) if support is not None and support < entry else atr_stop
        take_profit = entry + _REC_RR_MULT * (entry - stop_loss)
        if resistance is not None and resistance > entry:
            take_profit = min(take_profit, resistance)
        if consensus is not None and consensus.target_price is not None and consensus.target_price > entry:
            take_profit = consensus.target_price
        risk_reward = (take_profit - entry) / (entry - stop_loss) if entry > stop_loss else None
    elif score <= -_REC_WEAK:
        atr_stop = entry + _REC_STOP_ATR_MULT * atr
        stop_loss = min(atr_stop, resistance) if resistance is not None and resistance > entry else atr_stop
        take_profit = entry - _REC_RR_MULT * (stop_loss - entry)
        if support is not None and support < entry:
            take_profit = max(take_profit, support)
        if consensus is not None and consensus.target_price is not None and consensus.target_price < entry:
            take_profit = consensus.target_price
        risk_reward = (entry - take_profit) / (stop_loss - entry) if stop_loss > entry else None

    rationale_parts = [f"Health Score {health.score}/100 ({health.label})"]
    if health.factors:
        rationale_parts.append("; ".join(health.factors))
    if upside_pct is not None:
        rationale_parts.append(f"консенсус-таргет аналитиков подразумевает {upside_pct:+.1f}% к текущей цене")
    rationale = ". ".join(rationale_parts) + "."

    return FundamentalRecommendation(
        action=action,
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_reward=risk_reward,
        horizon_label="Долгосрочная идея (месяцы, не дни)",
        rationale=rationale,
    )


@dataclass
class RevenueProjectionPoint:
    label: str
    value: float
    is_projected: bool


def project_revenue(metrics: FundamentalMetrics, years: int = 3) -> list[RevenueProjectionPoint] | None:
    """Extrapolate reported TTM revenue forward using the real 3-year CAGR —
    a transparent compounding of an actually-reported growth rate, not an
    analyst or company forecast. `None` when either input is unavailable."""
    if metrics.revenue_ttm is None or metrics.revenue_growth_3y_pct is None:
        return None

    growth_rate = metrics.revenue_growth_3y_pct / 100
    points = [RevenueProjectionPoint(label="Сейчас (TTM)", value=metrics.revenue_ttm, is_projected=False)]
    for year in range(1, years + 1):
        value = metrics.revenue_ttm * (1 + growth_rate) ** year
        points.append(RevenueProjectionPoint(label=f"+{year} г.", value=value, is_projected=True))
    return points
