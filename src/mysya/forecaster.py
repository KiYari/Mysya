"""Price forecasting for the Telegram bot's inline "forecast" buttons.

statsmodels' ARIMA does the actual time-series math (point forecast + 80%/95%
confidence intervals via `get_forecast().conf_int()`); this module only
prepares the input series and shapes the output. No hand-rolled forecasting
algorithm, no LLM calls.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA

MIN_HISTORY_BARS = 30
ARIMA_ORDER = (2, 1, 2)


class ForecastError(Exception):
    """User-facing forecast failure (not enough history, or the model didn't fit)."""


@dataclass
class Forecast:
    horizon_days: int
    dates: list[pd.Timestamp]
    median: list[float]
    lower_80: list[float]
    upper_80: list[float]
    lower_95: list[float]
    upper_95: list[float]


def build_forecast(
    df: pd.DataFrame, horizon_days: int, support: float | None, resistance: float | None
) -> Forecast:
    """Project `horizon_days` bars forward from `df["close"]`.

    The median path is softly clipped to `support`/`resistance` — if ARIMA's
    unconstrained trend would carry price through a nearby structural level,
    the forecast acknowledges that level instead of ignoring it. The
    confidence bands are left unclipped since they represent uncertainty, not
    a point prediction.
    """
    close = df["close"].astype(float).to_numpy()
    if len(close) < MIN_HISTORY_BARS:
        raise ForecastError(f"Недостаточно истории для прогноза (нужно минимум {MIN_HISTORY_BARS} свечей)")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fit = ARIMA(close, order=ARIMA_ORDER).fit()
            pred = fit.get_forecast(steps=horizon_days)
    except Exception as exc:
        raise ForecastError("Не удалось построить прогноз для этого инструмента") from exc

    median = pred.predicted_mean
    lower_80, upper_80 = pred.conf_int(alpha=0.20).T
    lower_95, upper_95 = pred.conf_int(alpha=0.05).T

    if resistance is not None:
        median = np.minimum(median, resistance)
    if support is not None:
        median = np.maximum(median, support)

    last_date = df.index[-1]
    dates = [last_date + pd.Timedelta(days=i + 1) for i in range(horizon_days)]

    return Forecast(
        horizon_days=horizon_days,
        dates=dates,
        median=median.tolist(),
        lower_80=lower_80.tolist(),
        upper_80=upper_80.tolist(),
        lower_95=lower_95.tolist(),
        upper_95=upper_95.tolist(),
    )
