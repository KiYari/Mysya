import io
import matplotlib
matplotlib.use("Agg")  # Безголовый бэкенд
import mplfinance as mpf
import pandas as pd
from analyzer import TechnicalAnalyzer


class ChartGenerator:
    @staticmethod
    def generate_chart(df: pd.DataFrame, ticker: str, timeframe: str) -> io.BytesIO:
        """
        Генерирует свечной график с EMA, Bollinger Bands и RSI в формате PNG в памяти.
        Синхронная функция для запуска в asyncio.to_thread.
        """
        df_calc = TechnicalAnalyzer.calculate_indicators(df)

        df_plot = df_calc.copy()
        df_plot["time"] = pd.to_datetime(df_plot["time"])
        df_plot.set_index("time", inplace=True)

        add_plots = []

        # EMA 20, 50, 200
        if "EMA_20" in df_plot and df_plot["EMA_20"].notna().any():
            add_plots.append(mpf.make_addplot(df_plot["EMA_20"], color="#00e5ff", width=1.0, panel=0))
        if "EMA_50" in df_plot and df_plot["EMA_50"].notna().any():
            add_plots.append(mpf.make_addplot(df_plot["EMA_50"], color="#ffab00", width=1.2, panel=0))
        if "EMA_200" in df_plot and df_plot["EMA_200"].notna().any():
            add_plots.append(mpf.make_addplot(df_plot["EMA_200"], color="#e040fb", width=1.5, panel=0))

        # Bollinger Bands
        if "BBU_20_2.0" in df_plot and df_plot["BBU_20_2.0"].notna().any():
            add_plots.append(mpf.make_addplot(df_plot["BBU_20_2.0"], color="#90a4ae", linestyle="--", width=0.8, panel=0))
        if "BBL_20_2.0" in df_plot and df_plot["BBL_20_2.0"].notna().any():
            add_plots.append(mpf.make_addplot(df_plot["BBL_20_2.0"], color="#90a4ae", linestyle="--", width=0.8, panel=0))

        # RSI Panel (Панель 1)
        if "RSI_14" in df_plot and df_plot["RSI_14"].notna().any():
            add_plots.append(mpf.make_addplot(df_plot["RSI_14"], panel=1, color="#b388ff", width=1.2, ylabel="RSI (14)"))
            rsi_70 = [70] * len(df_plot)
            rsi_30 = [30] * len(df_plot)
            add_plots.append(mpf.make_addplot(rsi_70, panel=1, color="#ff5252", linestyle=":", width=0.8))
            add_plots.append(mpf.make_addplot(rsi_30, panel=1, color="#69f0ae", linestyle=":", width=0.8))

        custom_style = mpf.make_mpf_style(
            base_mpf_style="nightclouds",
            marketcolors=mpf.make_marketcolors(
                up="#00e676",
                down="#ff1744",
                edge="inherit",
                wick="inherit",
                volume="in",
            ),
            rc={
                "font.size": 9,
                "axes.labelsize": 9,
                "figure.facecolor": "#121824",
                "axes.facecolor": "#1a2332",
            },
        )

        buf = io.BytesIO()
        mpf.plot(
            df_plot,
            type="candle",
            style=custom_style,
            addplot=add_plots,
            title=f"\n{ticker} ({timeframe}) — Technical Analysis",
            ylabel="Price",
            panel_ratios=(3, 1),
            volume=False,
            figscale=1.2,
            figratio=(16, 9),
            savefig=dict(fname=buf, format="png", bbox_inches="tight", dpi=130),
        )
        buf.seek(0)
        return buf
