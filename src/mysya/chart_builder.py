import io

import matplotlib
import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd

matplotlib.use("Agg")


def build_chart(df: pd.DataFrame, title: str) -> bytes:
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
