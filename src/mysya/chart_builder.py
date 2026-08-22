import io

import matplotlib
import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd

from .analyzer import TradeLevels
from .forecaster import Forecast

matplotlib.use("Agg")


def build_chart(df: pd.DataFrame, title: str, trade_levels: TradeLevels | None = None) -> bytes:
    plot_df = df.rename(
        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )[["Open", "High", "Low", "Close", "Volume"]]

    def line(column: str, **kwargs) -> "mpf.make_addplot | None":
        # A too-short history leaves long-window indicators (e.g. EMA200) fully
        # NaN; mplfinance's y-axis autoscale (np.nanmax) crashes on an all-NaN
        # series, so drop it from the plot instead of trying to render nothing.
        series = df[column]
        if series.isna().all():
            return None
        return mpf.make_addplot(series, **kwargs)

    addplots = [
        p
        for p in (
            line("ema_20", color="#2196F3", width=0.9, label="EMA20"),
            line("ema_50", color="#FF9800", width=0.9, label="EMA50"),
            line("ema_200", color="#9C27B0", width=0.9, label="EMA200"),
            line("bb_upper", color="gray", width=0.6, linestyle="--"),
            line("bb_lower", color="gray", width=0.6, linestyle="--"),
            line("rsi", panel=1, color="#00BCD4", ylabel="RSI"),
        )
        if p is not None
    ]
    addplots += [
        mpf.make_addplot([30] * len(df), panel=1, color="red", linestyle=":", width=0.6),
        mpf.make_addplot([70] * len(df), panel=1, color="red", linestyle=":", width=0.6),
    ]

    if trade_levels is not None:
        sl_pct = (trade_levels.stop_loss - trade_levels.entry) / trade_levels.entry * 100
        tp_pct = (trade_levels.take_profit - trade_levels.entry) / trade_levels.entry * 100
        addplots += [
            mpf.make_addplot(
                [trade_levels.stop_loss] * len(df), color="#e5484d", linestyle="--", width=1.0,
                label=f"SL {trade_levels.stop_loss:.2f} ({sl_pct:+.2f}%)",
            ),
            mpf.make_addplot(
                [trade_levels.take_profit] * len(df), color="#26a65b", linestyle="--", width=1.0,
                label=f"TP {trade_levels.take_profit:.2f} ({tp_pct:+.2f}%)",
            ),
        ]

    fig, _ = mpf.plot(
        plot_df,
        type="candle",
        style="nightclouds",
        addplot=addplots,
        panel_ratios=(3, 1),
        volume=False,
        returnfig=True,
        figsize=(11, 7),
        title=title,
        datetime_format="%d.%m.%y",
        xrotation=20,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def build_forecast_chart(
    df: pd.DataFrame, forecast: Forecast, zoom_bars: int, title: str, trade_levels: TradeLevels | None = None
) -> bytes:
    """Zoomed candle chart (last `zoom_bars`) + a projected forecast cone.

    mplfinance only draws candles for real OHLC rows, so the forecast dates
    are appended as NaN-OHLC rows — invisible as candles, but they extend the
    plotted index far enough for the median/confidence-band addplots (and the
    `fill_between` cone, added directly on the returned axes) to render past
    the historical data.
    """
    hist = df.tail(zoom_bars).rename(
        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )[["Open", "High", "Low", "Close", "Volume"]]

    future_index = pd.DatetimeIndex(forecast.dates)
    extended = hist.reindex(hist.index.append(future_index))

    n_hist = len(hist)
    # mplfinance's addplot requires float/int entries — a Python `None`
    # padding value raises TypeError, unlike an actual NaN.
    pad = [float("nan")] * n_hist
    median_full = pad + forecast.median
    lower_80_full = pad + forecast.lower_80
    upper_80_full = pad + forecast.upper_80
    lower_95_full = pad + forecast.lower_95
    upper_95_full = pad + forecast.upper_95

    addplots = [
        mpf.make_addplot(median_full, color="#2196F3", linestyle="--", width=1.3, label="Прогноз (медиана)"),
    ]
    if trade_levels is not None:
        addplots += [
            mpf.make_addplot(
                pad + [trade_levels.take_profit] * forecast.horizon_days,
                color="#26a65b", linestyle="--", width=0.9, label=f"Take-Profit {trade_levels.take_profit:.2f}",
            ),
            mpf.make_addplot(
                pad + [trade_levels.stop_loss] * forecast.horizon_days,
                color="#e5484d", linestyle="--", width=0.9, label=f"Stop-Loss {trade_levels.stop_loss:.2f}",
            ),
        ]

    fig, axes = mpf.plot(
        extended,
        type="candle",
        style="nightclouds",
        addplot=addplots,
        volume=False,
        returnfig=True,
        figsize=(11, 7),
        title=title,
        datetime_format="%d.%m",
        xrotation=20,
    )

    ax = axes[0]
    future_x = range(n_hist, n_hist + forecast.horizon_days)
    ax.fill_between(future_x, lower_95_full[n_hist:], upper_95_full[n_hist:], color="#2196F3", alpha=0.10, label="95% интервал")
    ax.fill_between(future_x, lower_80_full[n_hist:], upper_80_full[n_hist:], color="#2196F3", alpha=0.20, label="80% интервал")
    ax.legend(loc="upper left", fontsize=8)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
