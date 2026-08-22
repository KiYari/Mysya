import pytest

from mysya.service import AnalysisError, normalize_timeframe


@pytest.mark.parametrize(
    "raw,expected",
    [("D", "D"), ("d", "D"), ("W", "W"), ("w", "W"), ("1h", "1h"), ("1H", "1h")],
)
def test_normalize_timeframe_accepts_known_values(raw, expected):
    assert normalize_timeframe(raw) == expected


def test_normalize_timeframe_rejects_unknown_value():
    with pytest.raises(AnalysisError):
        normalize_timeframe("Y")
