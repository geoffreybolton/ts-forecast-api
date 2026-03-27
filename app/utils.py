from __future__ import annotations
from typing import Any, Dict, Optional, List
import pandas as pd
import numpy as np


def forecasts_to_csv_bytes(y: pd.Series, results: Dict[str, Any],
                           include_history: bool = True) -> bytes:
    """
    Build a wide CSV of forecast results.

    The CSV includes the following columns:
        history (optional), arima, arima_lower, arima_upper, ets
    The index is the union of history and forecast timestamps.

    Args:
        y:
            The historical time series used to generate forecasts.
        results:
            Forecast outputs (e.g. ARIMA/ETS results) with means and
            intervals to be written to the CSV.
        include_history:
            Whether to include the original history values in the
            "history" column. Defaults to True.

    Returns:
        bytes:
            The CSV data encoded as bytes.
    """
    # Collect union index
    idx = y.index
    if "arima" in results:
        idx = idx.union(results["arima"]["forecast"].index)
        if results["arima"].get("conf_int") is not None:
            idx = idx.union(results["arima"]["conf_int"].index)
    if "ets" in results:
        idx = idx.union(results["ets"]["forecast"].index)

    df = pd.DataFrame(index=idx)
    df.index.name = "timestamp"

    if include_history:
        df["history"] = y.reindex(idx)

    if "arima" in results:
        df["arima"] = results["arima"]["forecast"].reindex(idx)
        ci = results["arima"].get("conf_int")
        if ci is not None:
            df["arima_lower"] = ci["lower"].reindex(idx)
            df["arima_upper"] = ci["upper"].reindex(idx)

    if "ets" in results:
        df["ets"] = results["ets"]["forecast"].reindex(idx)

    csv = df.to_csv(index=True)
    return csv.encode("utf-8")


def _num_or_none(x) -> Optional[float]:
    try:
        v = float(x)
    except Exception:
        return None
    return v if np.isfinite(v) else None


def serialize_forecast(series: pd.Series) -> List[Dict[str, Any]]:
    """
    Serialize a forecast time series into a JSON-friendly structure.

    Each entry in the output list is a dictionary containing a stringified
    timestamp and a numeric value. If the value is not finite, the "value"
    field is encoded as None.

    Args:
        series:
            Forecast values as a pandas Series indexed by timestamp.

    Returns:
        A list of dictionaries with keys:
            "timestamp":
                string representation of the index.
            "value":
                float or None.
    """
    out = []
    for idx, val in series.items():
        out.append({"timestamp": str(idx), "value": _num_or_none(val)})
    return out


def serialize_conf_int(df: Optional[pd.DataFrame]) -> Optional[
    List[Dict[str, Any]]]:
    """
    Serialize forecast confidence intervals into a JSON-friendly structure.

    Expects a DataFrame indexed by timestamp with "lower" and "upper" columns.
    Returns a list of dictionaries suitable for JSON serialization, or None if
    no DataFrame is provided.

    Args:
        df:
            DataFrame of confidence intervals with timestamp index and columns
            "lower" and "upper", or None.

    Returns:
        A list of dictionaries with keys:
            "timestamp":
                string representation of the index.
            "lower":
                float or None.
            "upper":
                float or None.
        Returns None if `df` is None.
    """
    if df is None:
        return None
    out: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        out.append({
            "timestamp": str(idx),
            "lower": _num_or_none(row.get("lower")),
            "upper": _num_or_none(row.get("upper")),
        })
    return out


def safe_float(x) -> Optional[float]:
    """
        Safely convert a value to a finite float.

        Returns None if the value cannot be converted to float or is
        non-finite (NaN or +/-inf).

        Args:
            x: Value to be converted to a float.

        Returns:
            A finite float representation of `x`, or None.
        """
    return _num_or_none(x)
