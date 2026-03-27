import numpy as np
import pandas as pd

from app.models.forecasting import series_from_df


def test_series_from_df_basic_meta_and_index():
    """
    Basic daily series produces a clean index and correct metadata.

    Verifies that a regular daily series with positive values yields:
        - A monotonic increasing DatetimeIndex.
        - Matching length and n_obs.
        - String start/end fields.
        - log_transform reported as False.
    """
    # Perfectly regular daily series, positive values
    idx = pd.date_range("2024-02-01", periods=10, freq="D")
    df = pd.DataFrame({"date": idx, "val": np.arange(10, dtype=float) + 1.0})
    y, meta = series_from_df(df, date_col="date", value_col="val", freq="D",
                             log_transform=False)

    assert y.index.is_monotonic_increasing
    assert len(y) == 10
    assert meta["n_obs"] == 10
    assert isinstance(meta["start"], str) and isinstance(meta["end"], str)
    assert meta["log_transform"] is False


def test_series_from_df_log_transform_safeguard():
    """
    Log-transform is skipped when the series contains non-positive values.

    Builds a daily series with a leading zero and requests log_transform=True,
    then checks that:
        - log_transform is reported as False.
        - a log_transform_note string is present.
    """
    # Contains zero means log transform should be skipped with a note
    idx = pd.date_range("2024-02-01", periods=6, freq="D")
    df = pd.DataFrame({"date": idx, "val": [0.0, 1, 2, 3, 4, 5]})
    y, meta = series_from_df(df, date_col="date", value_col="val", freq="D",
                             log_transform=True)

    assert meta["log_transform"] is False
    assert isinstance(meta.get("log_transform_note"), str)
