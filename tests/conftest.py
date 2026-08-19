from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest


def make_ohlc_df(n: int = 220, drift: float = 0.3, seed: int = 0) -> pd.DataFrame:
    """Deterministic (seeded) synthetic OHLC series: `drift` > 0 gives an
    uptrend, `drift` < 0 a downtrend, `drift` == 0 a flat/ranging series."""
    rng = np.random.default_rng(seed)
    now = datetime.now(timezone.utc)
    dates = [now - timedelta(days=n - i) for i in range(n)]

    trend = np.linspace(0, drift * n, n)
    noise = np.sin(np.linspace(0, 20, n)) * 1.0
    close = 100.0 + trend + noise
    high = close + rng.uniform(0.1, 1.0, n)
    low = close - rng.uniform(0.1, 1.0, n)
    open_ = close + rng.normal(0, 0.3, n)
    volume = rng.integers(1000, 5000, n)

    return pd.DataFrame(
        {"time": dates, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
    ).set_index("time")


@pytest.fixture
def uptrend_df() -> pd.DataFrame:
    return make_ohlc_df(n=220, drift=0.35, seed=1)


@pytest.fixture
def downtrend_df() -> pd.DataFrame:
    return make_ohlc_df(n=220, drift=-0.35, seed=2)


@pytest.fixture
def flat_df() -> pd.DataFrame:
    return make_ohlc_df(n=220, drift=0.0, seed=3)
