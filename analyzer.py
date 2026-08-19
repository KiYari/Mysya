from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
import pandas_ta as ta


@dataclass
class AnalysisResult:
    ticker: str
    name: str
    instrument_type: str
    currency: str
    timeframe: str
    last_price: float
    ema_20: Optional[float]
    ema_50: Optional[float]
    ema_200: Optional[float]
    rsi: Optional[float]
    macd: Optional[float]
    macd_signal: Optional[float]
    bb_upper: Optional[float]
    bb_lower: Optional[float]
    atr: Optional[float]
    supports: List[float]
    resistances: List[float]
    verdict: str
    score: int
    reasons: List[str]
    entry_price: float
    stop_loss: float
    take_profit: float
    rr_ratio: str


class TechnicalAnalyzer:
    @staticmethod
    def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Расчет индикаторов с помощью pandas-ta."""
        df = df.copy()

        # EMA 20, 50, 200
        df.ta.ema(length=20, append=True)
        df.ta.ema(length=50, append=True)
        if len(df) >= 200:
            df.ta.ema(length=200, append=True)
        else:
            df["EMA_200"] = np.nan

        # RSI 14
        df.ta.rsi(length=14, append=True)

        # MACD (12, 26, 9)
        df.ta.macd(fast=12, slow=26, signal=9, append=True)

        # Bollinger Bands (20, 2)
        df.ta.bbands(length=20, std=2, append=True)

        # ATR 14
        df.ta.atr(length=14, append=True)

        return df

    @staticmethod
    def find_support_resistance(
        df: pd.DataFrame, window: int = 5
    ) -> Tuple[List[float], List[float]]:
        """Определение локальных уровней поддержки и сопротивления."""
        supports = []
        resistances = []

        for i in range(window, len(df) - window):
            current_low = df["low"].iloc[i]
            current_high = df["high"].iloc[i]

            # Локальный минимум
            if current_low == df["low"].iloc[i - window : i + window + 1].min():
                supports.append(round(float(current_low), 2))

            # Локальный максимум
            if current_high == df["high"].iloc[i - window : i + window + 1].max():
                resistances.append(round(float(current_high), 2))

        # Удаление дубликатов с кластеризацией
        supports = sorted(list(set(supports)))[-3:]
        resistances = sorted(list(set(resistances)))[:3]

        return supports, resistances

    @classmethod
    def analyze(
        cls, df: pd.DataFrame, instrument_meta: dict, timeframe: str
    ) -> AnalysisResult:
        """Метод полного анализа (синхронный, для вызова в asyncio.to_thread)."""
        df_calc = cls.calculate_indicators(df)
        last_row = df_calc.iloc[-1]
        prev_row = df_calc.iloc[-2] if len(df_calc) > 1 else last_row

        last_price = float(last_row["close"])
        ema_20 = float(last_row["EMA_20"]) if pd.notna(last_row["EMA_20"]) else None
        ema_50 = float(last_row["EMA_50"]) if pd.notna(last_row["EMA_50"]) else None
        ema_200 = float(last_row["EMA_200"]) if pd.notna(last_row.get("EMA_200")) else None

        rsi = float(last_row["RSI_14"]) if pd.notna(last_row.get("RSI_14")) else None
        macd = float(last_row["MACD_12_26_9"]) if pd.notna(last_row.get("MACD_12_26_9")) else None
        macd_signal = float(last_row["MACDs_12_26_9"]) if pd.notna(last_row.get("MACDs_12_26_9")) else None

        bb_upper = float(last_row["BBU_20_2.0"]) if pd.notna(last_row.get("BBU_20_2.0")) else None
        bb_lower = float(last_row["BBL_20_2.0"]) if pd.notna(last_row.get("BBL_20_2.0")) else None
        atr = float(last_row["ATRr_14"]) if pd.notna(last_row.get("ATRr_14")) else (last_price * 0.02)

        supports, resistances = cls.find_support_resistance(df_calc)

        # Скоринг сигналов
        score = 0
        reasons = []

        # 1. Тренд: EMA
        if ema_50 and ema_200:
            if ema_50 > ema_200:
                score += 2
                reasons.append("Золотой крест (EMA50 > EMA200) — долгосрочный бычий тренд")
            else:
                score -= 2
                reasons.append("Крест смерти (EMA50 < EMA200) — долгосрочный медвежий тренд")

        if ema_20 and last_price > ema_20:
            score += 1
            reasons.append("Цена выше краткосрочной EMA20")
        elif ema_20 and last_price < ema_20:
            score -= 1
            reasons.append("Цена ниже краткосрочной EMA20")

        # 2. Импульс: RSI
        if rsi is not None:
            if rsi < 30:
                score += 2
                reasons.append(f"RSI ({rsi:.1f}) в зоне глубокой перепроданности (<30)")
            elif rsi > 70:
                score -= 2
                reasons.append(f"RSI ({rsi:.1f}) в зоне перекупленности (>70)")
            elif 45 <= rsi <= 55:
                reasons.append(f"RSI ({rsi:.1f}) в нейтральной зоне")

        # 3. MACD
        if macd is not None and macd_signal is not None:
            prev_macd = prev_row.get("MACD_12_26_9")
            prev_signal = prev_row.get("MACDs_12_26_9")
            if pd.notna(prev_macd) and pd.notna(prev_signal):
                if prev_macd <= prev_signal and macd > macd_signal:
                    score += 2
                    reasons.append("Бычье пересечение MACD линии снизу вверх")
                elif prev_macd >= prev_signal and macd < macd_signal:
                    score -= 2
                    reasons.append("Медвежье пересечение MACD линии сверху вниз")
                elif macd > macd_signal:
                    score += 1
                    reasons.append("MACD выше сигнальной линии")
                else:
                    score -= 1
                    reasons.append("MACD ниже сигнальной линии")

        # 4. Bollinger Bands
        if bb_lower and last_price <= bb_lower:
            score += 1
            reasons.append("Касание нижней границы Bollinger Bands")
        elif bb_upper and last_price >= bb_upper:
            score -= 1
            reasons.append("Касание верхней границы Bollinger Bands")

        # Определение вердикта
        if score >= 4:
            verdict = "STRONG BUY"
        elif 1 <= score < 4:
            verdict = "BUY"
        elif -1 <= score <= 1:
            verdict = "HOLD"
        elif -4 < score <= -2:
            verdict = "SELL"
        else:
            verdict = "STRONG SELL"

        # Расчет Entry, Stop-Loss и Take-Profit (1:2.5 Risk/Reward)
        entry_price = round(last_price, 2)
        sl_delta = round(1.8 * atr, 2)

        if "BUY" in verdict:
            stop_loss = round(max(0.01, entry_price - sl_delta), 2)
            take_profit = round(entry_price + (2.5 * sl_delta), 2)
        else:
            stop_loss = round(entry_price + sl_delta, 2)
            take_profit = round(max(0.01, entry_price - (2.5 * sl_delta)), 2)

        return AnalysisResult(
            ticker=instrument_meta["ticker"],
            name=instrument_meta["name"],
            instrument_type=instrument_meta["type"],
            currency=instrument_meta["currency"],
            timeframe=timeframe,
            last_price=last_price,
            ema_20=ema_20,
            ema_50=ema_50,
            ema_200=ema_200,
            rsi=rsi,
            macd=macd,
            macd_signal=macd_signal,
            bb_upper=bb_upper,
            bb_lower=bb_lower,
            atr=atr,
            supports=supports,
            resistances=resistances,
            verdict=verdict,
            score=score,
            reasons=reasons,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            rr_ratio="1:2.5",
        )
