from mysya.analyzer import _compute_indicators
from mysya.chart_builder import build_chart

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_build_chart_returns_valid_png(uptrend_df):
    df = _compute_indicators(uptrend_df)
    png_bytes = build_chart(df, "Test Share (D)")

    assert isinstance(png_bytes, bytes)
    assert png_bytes.startswith(PNG_MAGIC)
    assert len(png_bytes) > 1000
