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

    addplots = [
        mpf.make_addplot(df["ema_20"], color="#2196F3", width=0.9, label="EMA20"),
        mpf.make_addplot(df["ema_50"], color="#FF9800", width=0.9, label="EMA50"),
        mpf.make_addplot(df["ema_200"], color="#9C27B0", width=0.9, label="EMA200"),
        mpf.make_addplot(df["bb_upper"], color="gray", width=0.6, linestyle="--"),
        mpf.make_addplot(df["bb_lower"], color="gray", width=0.6, linestyle="--"),
        mpf.make_addplot(df["rsi"], panel=1, color="#00BCD4", ylabel="RSI"),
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
