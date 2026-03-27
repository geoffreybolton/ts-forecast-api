from __future__ import annotations

import warnings
from typing import Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd


# Lazy imports inside functions to speed up startup
# Heavy dependencies (statsmodels, pmdarima) are imported only when needed

def _prepare_series(
        df: pd.DataFrame,
        date_col: str,
        value_col: str,
        freq: Optional[str] = None,
        log_transform: bool = False,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Normalize a DataFrame into a datetime-indexed series and metadata.

    The data is parsed, sorted, re-indexed at the requested or inferred
    frequency (with interpolation to fill gaps), and optionally
    log-transformed.
    """
    meta: Dict[str, Any] = {}
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col, value_col])
    work = work.sort_values(by=date_col)
    work = work[[date_col, value_col]].set_index(date_col)
    work = work.asfreq(freq) if freq else work
    # Fill gaps introduced by asfreq
    if freq and work[value_col].isna().any():
        # Time-based interpolation uses the DatetimeIndex
        work[value_col] = work[value_col].interpolate(method="time",
                                                      limit_direction="both")
        # Hard-fill any edge NaNs that remain
        work[value_col] = work[value_col].ffill().bfill()
    if work.index.freq is None:
        try:
            inferred = pd.infer_freq(work.index)
        except Exception:
            inferred = None
        if inferred:
            work = work.asfreq(inferred)
        meta["inferred_freq"] = inferred
    else:
        meta["inferred_freq"] = str(work.index.freq)
    y = work[value_col].astype(float)
    meta["n_obs"] = int(y.shape[0])
    meta["start"] = y.index.min().isoformat() if len(y) else None
    meta["end"] = y.index.max().isoformat() if len(y) else None

    meta["log_transform"] = False
    if log_transform:
        if (y > 0).all():
            y = np.log(y)
            meta["log_transform"] = True
        else:
            meta[
                "log_transform_note"] = "Skipped: non-positive values present."

    return y, meta


def _maybe_inverse_log(yhat: pd.Series, used_log: bool) -> pd.Series:
    if used_log:
        return np.exp(yhat)
    return yhat


def fit_arima(
        y: pd.Series,
        seasonal: bool = False,
        m: Optional[int] = None,
):
    import pmdarima as pm
    from pmdarima.arima import ndiffs, nsdiffs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_d = ndiffs(y, test="kpss", max_d=2)
        s_d = nsdiffs(y, m=m, max_D=2) if seasonal and (m or 0) > 1 else 0
        model = pm.auto_arima(
            y,
            seasonal=seasonal and (m or 0) > 1,
            m=m or 1,
            d=kpss_d, D=s_d,
            start_p=0, start_q=0, max_p=3, max_q=3,
            start_P=0, start_Q=0, max_P=2, max_Q=2,
            stepwise=True, suppress_warnings=True,
            error_action="ignore", information_criterion="aic", n_fits=30,
        )
        return model


def forecast_from_fitted_arima(fitted, y: pd.Series, horizon: int):
    fc, conf_int = fitted.predict(horizon, return_conf_int=True, alpha=0.05)
    last = y.index[-1]
    freq = y.index.freq or y.index.inferred_freq
    idx = pd.date_range(start=last, periods=horizon + 1, freq=freq)[1:]
    fc_series = pd.Series(fc, index=idx)
    conf = pd.DataFrame(conf_int, index=idx, columns=["lower", "upper"])
    return fc_series, conf


def fit_ets(
        y: pd.Series,
        seasonal: bool = False,
        m: Optional[int] = None,
):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            y,
            trend="add",
            seasonal="add" if (seasonal and (m or 0) > 1) else None,
            seasonal_periods=int(m) if (seasonal and (m or 0) > 1) else None,
            initialization_method="estimated",
        )
        res = model.fit(optimized=True, use_brute=True)
        return res


def forecast_from_fitted_ets(fitted, y: pd.Series, horizon: int):
    fc = fitted.forecast(horizon)
    last = y.index[-1]
    freq = y.index.freq or y.index.inferred_freq
    idx = pd.date_range(start=last, periods=horizon + 1, freq=freq)[1:]
    return pd.Series(fc.values, index=idx)


def arima_forecast(
        y: pd.Series,
        horizon: int,
        seasonal: bool = False,
        m: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit ARIMA via pmdarima.auto_arima for forecast and diagnostics."""
    import pmdarima as pm
    from pmdarima.arima import ndiffs, nsdiffs

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        kpss_d = ndiffs(y, test="kpss", max_d=2)  # Differencing suggestion
        s_d = 0
        if seasonal and (m or 0) > 1:
            s_d = nsdiffs(y, m=m, max_D=2)

        model = pm.auto_arima(
            y,
            seasonal=seasonal and (m or 0) > 1,
            m=m or 1,
            start_p=0, start_q=0,
            max_p=3, max_q=3,
            d=kpss_d,
            D=s_d,
            start_P=0, start_Q=0,
            max_P=2, max_Q=2,
            suppress_warnings=True,
            stepwise=True,
            error_action="ignore",
            information_criterion="aic",
            n_fits=30,
        )

        fc, conf_int = model.predict(horizon, return_conf_int=True, alpha=0.05)
        # Build index forward from last date
        last = y.index[-1]
        freq = y.index.freq or y.index.inferred_freq
        idx = pd.date_range(start=last, periods=horizon + 1, freq=freq)[1:]
        fc_series = pd.Series(fc, index=idx)
        conf = pd.DataFrame(conf_int, index=idx, columns=["lower", "upper"])

        return {
            "order": getattr(model, "order_", None),
            "seasonal_order": getattr(model, "seasonal_order_", None),
            "aic": getattr(model, "aic_", None),
            "bic": getattr(model, "bic_", None),
            "forecast": fc_series,
            "conf_int": conf,
        }


def ets_forecast(
        y: pd.Series,
        horizon: int,
        seasonal: bool = False,
        m: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit Exponential Smoothing (ETS) and return forecast plus diagnostics."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    # Choose components
    trend = "add"
    seasonal_comp = None
    seasonal_periods = None
    if seasonal and (m or 0) > 1:
        seasonal_periods = int(m)
        seasonal_comp = "add"  # Conservative default

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            y,
            trend=trend,
            seasonal=seasonal_comp,
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        )
        res = model.fit(optimized=True, use_brute=True)
        fc = res.forecast(horizon)
        # Some statsmodels versions lack conf_int for Holt-Winters, so
        # confidence intervals are omitted
        return {
            "sse": float(getattr(res, "sse", np.nan)),
            "aic": float(getattr(res, "aic", np.nan)) if hasattr(
                res, "aic"
            ) else None,
            "bic": float(getattr(res, "bic", np.nan)) if hasattr(
                res, "bic"
            ) else None,
            "forecast": fc,
            "conf_int": None,
        }


def run_models(
        y: pd.Series,
        horizon: int,
        model: str = "both",
        seasonal: bool = False,
        m: Optional[int] = None,
        used_log: bool = False,
        persist_mode: str = "none",  # "none" | "save" | "load"
        model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run ARIMA and/or ETS forecasts and optionally persist fitted models.

    If persist_mode is "load", attempts to reuse an existing model for
    the given model_id; on "save", persists any newly fitted models.
    Returns a dict with optional "arima" and "ets" entries containing
    forecasts and some diagnostics.
    """
    from ..persistence import save_model, load_model

    out: Dict[str, Any] = {}
    meta_common = {
        "n_obs": int(y.shape[0]),
        "freq": str(y.index.freq) if y.index.freq else str(
            y.index.inferred_freq),
        "last": str(y.index[-1]),
        "seasonal": seasonal,
        "m": m,
    }

    # ARIMA
    if model in ("arima", "both"):
        fitted_arima = None
        if model_id and persist_mode in ("load", "save"):
            try:
                fitted_arima, _ = load_model(model_id, "arima")
            except FileNotFoundError:
                fitted_arima = None
        if fitted_arima is None:
            fitted_arima = fit_arima(y, seasonal=seasonal, m=m)
        fc_series, conf = forecast_from_fitted_arima(fitted_arima, y, horizon)
        # Inverse log if needed
        fc_series = _maybe_inverse_log(fc_series, used_log)
        if conf is not None:
            conf["lower"] = _maybe_inverse_log(conf["lower"], used_log)
            conf["upper"] = _maybe_inverse_log(conf["upper"], used_log)

        # Persist after successful fit if requested
        if model_id and persist_mode == "save":
            print("[save] type=arima id=", model_id)
            save_model(fitted_arima, {**meta_common, "kind": "arima"},
                       model_id, "arima")

        out["arima"] = {
            "order": getattr(fitted_arima, "order_", None),
            "seasonal_order": getattr(fitted_arima, "seasonal_order_", None),
            "aic": getattr(fitted_arima, "aic_", None),
            "bic": getattr(fitted_arima, "bic_", None),
            "forecast": fc_series,
            "conf_int": conf,
        }

    # ETS
    if model in ("ets", "both"):
        fitted_ets = None
        if model_id and persist_mode in ("load", "save"):
            try:
                fitted_ets, _ = load_model(model_id, "ets")
            except FileNotFoundError:
                fitted_ets = None
        if fitted_ets is None:
            fitted_ets = fit_ets(y, seasonal=seasonal, m=m)
        fc_series = forecast_from_fitted_ets(fitted_ets, y, horizon)
        fc_series = _maybe_inverse_log(fc_series, used_log)

        if model_id and persist_mode == "save":
            print("[save] type=arima id=", model_id)
            save_model(fitted_ets, {**meta_common, "kind": "ets"}, model_id,
                       "ets")

        out["ets"] = {
            "sse": float(getattr(fitted_ets, "sse", np.nan)) if hasattr(
                fitted_ets, "sse") else None,
            "aic": float(getattr(fitted_ets, "aic", np.nan)) if hasattr(
                fitted_ets, "aic") else None,
            "bic": float(getattr(fitted_ets, "bic", np.nan)) if hasattr(
                fitted_ets, "bic") else None,
            "forecast": fc_series,
            "conf_int": None,
        }

    return out


def series_from_csv_bytes(
        content: bytes,
        date_col: str,
        value_col: str,
        freq: Optional[str] = None,
        log_transform: bool = False,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Parse CSV bytes into a datetime-indexed series and metadata.

    Expects a CSV with at least `date_col` and `value_col` and applies
    the same normalization and log-transform rules as `_prepare_series`.
    """
    df = pd.read_csv(pd.compat.StringIO(content.decode("utf-8")))
    return _prepare_series(df, date_col=date_col, value_col=value_col,
                           freq=freq, log_transform=log_transform)


def series_from_df(
        df: pd.DataFrame,
        date_col: str,
        value_col: str,
        freq: Optional[str] = None,
        log_transform: bool = False,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Build a univariate time series from a DataFrame and compute metadata.

    Args:
        df:
            Input DataFrame containing a datetime-like column and a
            numeric value column.
        date_col:
            Name of the datetime-like column.
        value_col:
            Name of the numeric column to forecast.
        freq:
            Pandas frequency string to enforce; if omitted, frequency is
            inferred from the index.
        log_transform:
            Whether to log-transform strictly positive values before
            modeling.

    Returns:
        A tuple (series, meta) where:
            series:
                Series indexed by datetime, ready for modeling.
            meta:
                Dictionary with fields such as "n_obs", "start", "end",
                "inferred_freq", and "log_transform".
    """
    return _prepare_series(df, date_col=date_col, value_col=value_col,
                           freq=freq, log_transform=log_transform)
