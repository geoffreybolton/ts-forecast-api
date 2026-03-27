"""
Time series forecasting API.

Defines FastAPI endpoints for:
    - Uploading sales time series (CSV) and downloading forecasts as CSV.
    - Forecasting sales and returning JSON (ARIMA / ETS diagnostics).
    - Fetching stock prices (Yahoo Finance or Stooq) and forecasting them.
    - Fetching weather station data (Meteostat) and forecasting daily values.

Core modeling logic resides in `models.forecasting.run_models`, and
`ForecastResponse`, `ModelResult`, and `SeriesMeta` in `schemas`
describe the JSON response schema for forecast endpoints.
"""
from __future__ import annotations

import hashlib
import io
from datetime import date as date_type, datetime as dt, timedelta
from typing import Optional, Literal

import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response

from .models.forecasting import series_from_df, run_models
from .schemas import ForecastResponse
from .utils import forecasts_to_csv_bytes, serialize_forecast, \
    serialize_conf_int, safe_float

app = FastAPI(
    title="Time Series Forecasting API",
    version="1.0.0",
    description="ARIMA and Exponential Smoothing endpoints for sales, "
                "stocks, and weather.",
)


@app.get("/health")
def health():
    """Easy liveness probe used by load balancers and uptime checks."""
    return {"status": "ok"}


@app.post("/download/sales")
async def download_sales_csv(
        file: UploadFile = File(...),
        date_col: str = Form(...),
        value_col: str = Form(...),
        horizon: int = Form(12, ge=1),
        model: Literal["arima", "ets", "both"] = Form("both"),
        seasonal: bool = Form(False),
        m: Optional[int] = Form(None),
        freq: Optional[str] = Form(None),
        log_transform: bool = Form(False),
        include_history: bool = Form(True),
        persist: Literal["none", "save", "load"] = Form("none"),
        m_id: Optional[str] = Form(None),
):
    """
    Upload a sales CSV and download forecasts as a CSV file.

    Same modeling options as `/forecast/sales`, but returns a CSV with
    the original history (optional) plus forecasted values instead of JSON.
    """
    df = pd.read_csv(io.BytesIO(await file.read()))
    y, meta = series_from_df(df, date_col=date_col, value_col=value_col,
                             freq=freq, log_transform=log_transform)
    if meta["n_obs"] < 5:
        raise HTTPException(status_code=400,
                            detail="Not enough observations (minimum 5).")

    # Auto-derive stable series ID when persistence is on and no ID is set
    if persist != "none" and not m_id:
        m_id = "sales:" + hashlib.sha1(
            pd.util.hash_pandas_object(y, index=True).values.tobytes()
        ).hexdigest()[:12]

    results = run_models(
        y,
        horizon=horizon,
        model=model,
        seasonal=seasonal,
        m=m,
        used_log=meta.get("log_transform", False),
        persist_mode=persist,
        model_id=m_id,
    )

    csv_bytes = forecasts_to_csv_bytes(y, results,
                                       include_history=include_history)
    filename = f"forecast_sales_{model}_{horizon}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@app.post("/forecast/sales", response_model=ForecastResponse)
async def forecast_sales(
        file: UploadFile = File(...,
                                description="CSV with a date column and a "
                                            "numeric value column"),
        date_col: str = Form(...),
        value_col: str = Form(...),
        horizon: int = Form(12, ge=1),
        model: Literal["arima", "ets", "both"] = Form("both"),
        seasonal: bool = Form(False),
        m: Optional[int] = Form(None),
        freq: Optional[str] = Form(None),
        log_transform: bool = Form(False),
        persist: Literal["none", "save", "load"] = Form("none"),
        m_id: Optional[str] = Form(None),
):
    """
    Forecast a univariate sales time series uploaded as a CSV file.

    The uploaded CSV must contain a date column and a numeric target column.
    This endpoint runs ARIMA and/or ETS models over the series and returns
    forecasts plus some model diagnostics.

    Args:
        file:
            CSV file containing at least `date_col` and `value_col`.
        date_col:
            Name of the date column in the CSV.
        value_col:
            Name of the numeric target column to forecast.
        horizon:
            Number of future time steps to predict.
        model:
            Which model family to run: "arima", "ets", or "both".
        seasonal:
            Whether to allow seasonal models (SARIMA / seasonal ETS).
        m:
            Seasonal period (e.g. 7 for daily data with weekly seasonality).
            If not set, models are fit without an explicit seasonal period.
        freq:
            Pandas frequency string (e.g. "MS" or "D"). If omitted, the
            frequency is inferred from the dates.
        log_transform:
            If True, fit models on log-transformed values and back-transform
            forecasts.
        persist:
            "none" fits from scratch on every request, "save" fits and
            stores a model instance for later reuse, and "load" reuses
            an existing stored model if available.
        m_id:
            Model persistence key. If omitted and `persist` is not "none",
            a stable ID is derived from the time series contents.

    Returns:
        A ForecastResponse containing metadata about the input series
        (length, frequency, etc.), ARIMA / ETS forecasts, and optional
        confidence intervals and model diagnostics (AIC, BIC, SSE).

    Raises:
        HTTPException:
            If the CSV cannot be parsed or has an insufficient number of
            observations.
    """
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400,
                            detail=f"Failed to parse CSV: {e}")

    y, meta = series_from_df(df, date_col=date_col, value_col=value_col,
                             freq=freq, log_transform=log_transform)
    if meta["n_obs"] < 5:
        raise HTTPException(status_code=400,
                            detail="Not enough observations (minimum 5).")

    if persist != "none" and not m_id:
        m_id = "sales:" + hashlib.sha1(
            pd.util.hash_pandas_object(y, index=True).values.tobytes()
        ).hexdigest()[:12]

    print(f"[persist] sales mode={persist!r} m_id={m_id!r}")

    results = run_models(
        y,
        horizon=horizon,
        model=model,
        seasonal=seasonal,
        m=m,
        used_log=meta.get("log_transform", False),
        persist_mode=persist,
        model_id=m_id,
    )

    response = {
        "metadata": meta,
    }
    if "arima" in results:
        response["arima"] = {
            "forecast": serialize_forecast(results["arima"]["forecast"]),
            "conf_int": serialize_conf_int(results["arima"].get("conf_int")),
            "aic": safe_float(results["arima"].get("aic")),
            "bic": safe_float(results["arima"].get("bic")),
            "order": list(results["arima"].get("order") or []),
            "seasonal_order": list(
                results["arima"].get("seasonal_order") or []),
        }
    if "ets" in results:
        response["ets"] = {
            "forecast": serialize_forecast(results["ets"]["forecast"]),
            "conf_int": None,
            "aic": safe_float(results["ets"].get("aic")),
            "bic": safe_float(results["ets"].get("bic")),
            "sse": safe_float(results["ets"].get("sse")),
        }

    return JSONResponse(jsonable_encoder(response))


@app.get("/download/stocks/{ticker}")
def download_stocks_csv(
        ticker: str,
        horizon: int = Query(30, ge=1),
        model: Literal["arima", "ets", "both"] = Query("both"),
        period: str = Query("5y"),
        interval: Literal["1d", "1wk", "1mo"] = Query("1d"),
        seasonal: bool = Query(False),
        m: Optional[int] = Query(None),
        log_transform: bool = Query(False),
        include_history: bool = Query(True),
        # Persistence
        persist: Literal["none", "save", "load"] = Query("none"),
        m_id: Optional[str] = Query(None),
):
    import yfinance as yf
    import contextlib, logging, warnings, time

    def yahoo_fetch(t, per, inter):
        base_kwargs = dict(period=per, interval=inter, auto_adjust=True,
                           progress=False, threads=False)
        yf_logger = logging.getLogger("yfinance")
        prev_level = yf_logger.level
        buf = io.StringIO()
        try:
            yf_logger.setLevel(logging.CRITICAL)
            # Retries
            for _ in range(2):
                with warnings.catch_warnings(), contextlib.redirect_stderr(
                        buf):
                    warnings.filterwarnings("ignore", category=UserWarning,
                                            message=r".*possibly delisted.*")
                    try:
                        data = yf.download(t,
                                           **{**base_kwargs, "repair": True})
                    except TypeError:
                        data = yf.download(t, **base_kwargs)
                if data is not None and not data.empty:
                    return data, "yahoo"
                time.sleep(0.8)
            # Fallback
            with warnings.catch_warnings(), contextlib.redirect_stderr(buf):
                warnings.filterwarnings("ignore", category=UserWarning,
                                        message=r".*possibly delisted.*")
                tk = yf.Ticker(t)
                try:
                    data = tk.history(period=per, interval=inter,
                                      auto_adjust=True, repair=True)
                except TypeError:
                    data = tk.history(period=per, interval=inter,
                                      auto_adjust=True)
            if data is not None and not data.empty:
                return data, "yahoo"
            return None, None
        finally:
            yf_logger.setLevel(prev_level)

    data, source = yahoo_fetch(ticker, period, interval)

    if data is None or data.empty:
        # Stooq fallback (no keys; daily bars)
        try:
            from pandas_datareader import data as pdr
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning,
                                        message=r".*nested "
                                                r"sequences.*parse_dates.*")
                data = pdr.DataReader(
                    f"{ticker}.US" if "." not in ticker else ticker, "stooq")
            # Ensure proper datetime and order
            data.index = pd.to_datetime(data.index)
            data = data.sort_index()
            # Resample to weekly/monthly if requested
            if interval == "1wk":
                data = data.resample("W-FRI").agg(
                    {"Open": "first", "High": "max", "Low": "min",
                     "Close": "last", "Volume": "sum"}
                )
            elif interval == "1mo":
                data = data.resample("M").agg(
                    {"Open": "first", "High": "max", "Low": "min",
                     "Close": "last", "Volume": "sum"}
                )
            source = "stooq"
        except Exception as e:
            raise HTTPException(status_code=502,
                                detail=f"Failed to fetch from Yahoo/Stooq: "
                                       f"{e}")

    # Normalize (date, value), infer freq, and avoid NaNs on non-trading days
    df = data.reset_index()
    date_col = df.columns[0]
    if "Close" not in df.columns:
        raise HTTPException(status_code=500,
                            detail="Fetched data missing Close price.")
    df = df[[date_col, "Close"]].rename(
        columns={date_col: "date", "Close": "value"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "value"])

    y, meta = series_from_df(df, date_col="date", value_col="value", freq=None,
                             log_transform=log_transform)
    if meta["n_obs"] < 20:
        raise HTTPException(status_code=400,
                            detail="Not enough observations for forecasting "
                                   "(minimum 20).")

    # Auto-derive a stable id if requested but not provided
    if persist != "none" and not m_id:
        m_id = (
            f"stocks:{ticker}:{interval}:{period}:"
            f"m={m or 0}:"
            f"log={int(bool(log_transform))}:"
            f"sea={int(bool(seasonal))}"
        )

    results = run_models(
        y,
        horizon=horizon,
        model=model,
        seasonal=seasonal,
        m=m,
        used_log=meta.get("log_transform", False),
        persist_mode=persist,
        model_id=m_id,
    )

    csv_bytes = forecasts_to_csv_bytes(y, results,
                                       include_history=include_history)
    filename = f"forecast_{ticker}_{model}_{horizon}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@app.get("/forecast/stocks/{ticker}", response_model=ForecastResponse)
def forecast_stocks(
        ticker: str,
        horizon: int = Query(30, ge=1),
        model: Literal["arima", "ets", "both"] = Query("both"),
        period: str = Query("5y"),
        interval: Literal["1d", "1wk", "1mo"] = Query("1d"),
        seasonal: bool = Query(False),
        m: Optional[int] = Query(None),
        log_transform: bool = Query(False),
        persist: Literal["none", "save", "load"] = Query("none"),
        m_id: Optional[str] = Query(None),
):
    """
    Forecast a stock's closing price using historical market data.

    This endpoint fetches OHLCV data for `ticker` from Yahoo Finance with a
    Stooq fallback, normalizes it to a (date, Close) time series, and runs
    ARIMA and/or ETS models over it.

    Args:
        ticker:
            Ticker symbol understood by Yahoo Finance (and Stooq fallback).
        horizon:
            Number of trading periods to forecast.
        model:
            Which model family to run: "arima", "ets", or "both".
        period:
            History window to request from the data provider (e.g. "5y").
        interval:
            Sampling interval ("1d", "1wk", or "1mo").
        seasonal:
            Whether to allow seasonal models.
        m:
            Seasonal period (depends on interval; e.g. 5 for daily data
            with weekly seasonality). If not set, the model uses a default
            non-seasonal configuration.
        log_transform:
            If True, fit models on log-transformed prices.
        persist:
            Model persistence mode ("none", "save", "load").
        m_id:
            Model persistence key. When omitted and `persist` is not "none",
            a stable key is derived from the ticker, interval, period, and
            seasonality settings.

    Returns:
        A ForecastResponse with metadata, data source ("yahoo" or "stooq"),
        and ARIMA / ETS forecasts plus diagnostics.

    Raises:
        HTTPException:
            If data cannot be fetched or does not contain enough observations.
    """
    import pandas as pd
    import contextlib, logging, warnings, time

    def yahoo_fetch(t, per, inter):
        import yfinance as yf
        base_kwargs = dict(period=per, interval=inter, auto_adjust=True,
                           progress=False, threads=False)

        # Temporarily silence yfinance logs and suppress stderr warnings
        yf_logger = logging.getLogger("yfinance")
        prev_level = yf_logger.level
        buf = io.StringIO()

        try:
            yf_logger.setLevel(logging.CRITICAL)

            # Try yf.download with repair when supported, retry twice
            for _ in range(2):
                with warnings.catch_warnings(), contextlib.redirect_stderr(
                        buf):
                    warnings.filterwarnings("ignore", category=UserWarning,
                                            message=r".*possibly delisted.*")
                    try:
                        data = yf.download(t,
                                           **{**base_kwargs, "repair": True})
                    except TypeError:
                        data = yf.download(t, **base_kwargs)
                if data is not None and not data.empty:
                    return data, "yahoo"
                time.sleep(0.8)

            # Fallback to Ticker.history for the same request
            with warnings.catch_warnings(), contextlib.redirect_stderr(buf):
                warnings.filterwarnings("ignore", category=UserWarning,
                                        message=r".*possibly delisted.*")
                tk = yf.Ticker(t)
                try:
                    data = tk.history(period=per, interval=inter,
                                      auto_adjust=True, repair=True)
                except TypeError:
                    data = tk.history(period=per, interval=inter,
                                      auto_adjust=True)
            if data is not None and not data.empty:
                return data, "yahoo"

            return None, None
        finally:
            yf_logger.setLevel(prev_level)

    data, source = yahoo_fetch(ticker, period, interval)

    if data is None or data.empty:
        # Try Stooq via pandas-datareader
        try:
            from pandas_datareader import data as pdr
            import pandas as pd

            sym = f"{ticker}.US" if "." not in ticker else ticker
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning,
                                        message=r".*nested "
                                                r"sequences.*parse_dates.*")
                data = pdr.DataReader(sym, "stooq")

            # Ensure datetime index and ascending order
            data.index = pd.to_datetime(data.index)
            data = data.sort_index()

            # Resample for weekly or monthly
            if interval == "1wk":
                data = data.resample("W-FRI").agg({
                    "Open": "first", "High": "max", "Low": "min",
                    "Close": "last", "Volume": "sum",
                })
            elif interval == "1mo":
                data = data.resample("M").agg({
                    "Open": "first", "High": "max", "Low": "min",
                    "Close": "last", "Volume": "sum",
                })

            source = "stooq"
        except Exception as e:
            raise HTTPException(status_code=502,
                                detail=f"Failed to fetch from Yahoo/Stooq: "
                                       f"{e}")

    # Normalize to (date, value)
    df = data.reset_index()
    date_col = df.columns[0]
    if "Close" not in df.columns:
        raise HTTPException(status_code=500,
                            detail="Fetched data missing Close price.")

    df = df[[date_col, "Close"]].rename(
        columns={date_col: "date", "Close": "value"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "value"])

    # Let frequency be inferred (avoids injecting NaNs on non-trading days)
    y, meta = series_from_df(df, date_col="date", value_col="value", freq=None,
                             log_transform=log_transform)
    if meta["n_obs"] < 20:
        raise HTTPException(status_code=400,
                            detail="Not enough observations for forecasting "
                                   "(minimum 20).")

    if persist != "none" and not m_id:
        m_id = (
            f"stocks:{ticker}:{interval}:{period}:"
            f"m={m or 0}:"
            f"log={int(bool(log_transform))}:"
            f"sea={int(bool(seasonal))}"
        )

    results = run_models(
        y,
        horizon=horizon,
        model=model,
        seasonal=seasonal,
        m=m,
        used_log=meta.get("log_transform", False),
        persist_mode=persist,
        model_id=m_id,
    )

    response = {"metadata": meta, "source": source}
    if "arima" in results:
        response["arima"] = {
            "forecast": serialize_forecast(results["arima"]["forecast"]),
            "conf_int": serialize_conf_int(results["arima"].get("conf_int")),
            "aic": safe_float(results["arima"].get("aic")),
            "bic": safe_float(results["arima"].get("bic")),
            "order": list(results["arima"].get("order") or []),
            "seasonal_order": list(
                results["arima"].get("seasonal_order") or []),
        }
    if "ets" in results:
        response["ets"] = {
            "forecast": serialize_forecast(results["ets"]["forecast"]),
            "conf_int": None,
            "aic": safe_float(results["ets"].get("aic")),
            "bic": safe_float(results["ets"].get("bic")),
            "sse": safe_float(results["ets"].get("sse")),
        }

    return JSONResponse(jsonable_encoder(response))


@app.get("/download/weather")
def download_weather_csv(
        lat: float = Query(...),
        lon: float = Query(...),
        start: Optional[date_type] = Query(None),
        end: Optional[date_type] = Query(None),
        var: str = Query("tavg"),
        horizon: int = Query(14, ge=1),
        model: Literal["arima", "ets", "both"] = Query("both"),
        seasonal: bool = Query(False),
        m: Optional[int] = Query(None),
        log_transform: bool = Query(False),
        include_history: bool = Query(True),
        persist: Literal["none", "save", "load"] = Query("none"),
        m_id: Optional[str] = Query(None),
):
    from meteostat import Stations, Daily

    today = dt.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    start_dt = dt.combine(start, dt.min.time()) if start else (
            today - timedelta(days=365 * 5))
    end_dt = dt.combine(end, dt.min.time()) if end else today
    if end_dt < start_dt:
        end_dt = start_dt + timedelta(days=1)

    stations = Stations().nearby(lat, lon).fetch(1)
    if stations is None or stations.empty:
        raise HTTPException(status_code=404,
                            detail="No nearby weather station found.")
    station_id = stations.index[0]

    df = Daily(station_id, start_dt, end_dt).fetch().reset_index()
    if df is None or df.empty:
        raise HTTPException(status_code=404,
                            detail="No weather data for the specified period.")

    # Ensure tz-naive datetime column
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    try:
        df["time"] = df["time"].dt.tz_localize(None)
    except Exception:
        pass

    # Choose variable (fallbacks)
    if var not in df.columns:
        for candidate in ["tavg", "tmean", "tmax", "tmin", "prcp"]:
            if candidate in df.columns:
                var = candidate
                break

    df = df.rename(columns={"time": "date", var: "value"}).dropna(
        subset=["date", "value"])

    # Daily frequency; fill any gaps that asfreq('D') may introduce
    y, meta = series_from_df(df, date_col="date", value_col="value", freq="D",
                             log_transform=log_transform)
    if y.isna().any():
        y = y.interpolate(method="time",
                          limit_direction="both").ffill().bfill()

    if meta["n_obs"] < 30:
        raise HTTPException(status_code=400,
                            detail="Not enough observations for forecasting "
                                   "(minimum 30).")

    # Auto-derive a stable id if requested but not provided
    if persist != "none" and not m_id:
        m_id = (
            f"weather:{lat:.4f},{lon:.4f}:{var}:"
            f"m={m or 0}:"
            f"log={int(bool(log_transform))}:"
            f"sea={int(bool(seasonal))}"
        )

    results = run_models(
        y,
        horizon=horizon,
        model=model,
        seasonal=seasonal,
        m=m,
        used_log=meta.get("log_transform", False),
        persist_mode=persist,
        model_id=m_id,
    )

    csv_bytes = forecasts_to_csv_bytes(y, results,
                                       include_history=include_history)
    filename = f"forecast_weather_{var}_{model}_{horizon}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@app.get("/forecast/weather", response_model=ForecastResponse)
def forecast_weather(
        lat: float = Query(...),
        lon: float = Query(...),
        start: Optional[date_type] = Query(None),
        end: Optional[date_type] = Query(None),
        var: str = Query("tavg"),
        horizon: int = Query(14, ge=1),
        model: Literal["arima", "ets", "both"] = Query("both"),
        seasonal: bool = Query(False),
        m: Optional[int] = Query(None),
        log_transform: bool = Query(False),
        persist: Literal["none", "save", "load"] = Query("none"),
        m_id: Optional[str] = Query(None),
):
    """
    Forecast daily weather variables from the nearest Meteostat station.

    Given a latitude and longitude and an optional date range, this endpoint
    fetches daily observations from Meteostat, selects a variable (e.g. tavg),
    and runs ARIMA / ETS models over the resulting daily series.

    Args:
        lat:
            Latitude used to find the nearest Meteostat weather station.
        lon:
            Longitude used to find the nearest Meteostat weather station.
        start:
            Start date for the observations used to fit the model. Defaults to
            ~5 years before today when not provided.
        end:
            End date for the observations used to fit the model. Defaults to
            today when omitted.
        var:
            Meteostat column name to forecast (tavg, tmean, tmax, tmin, prcp).
        horizon:
            Number of future days to forecast.
        model:
            Which model family to run: "arima", "ets", or "both".
        seasonal:
            Whether to allow seasonal models (e.g. yearly seasonality).
        m:
            Seasonal period in days (e.g. 7 or 365), if applicable.
        log_transform:
            If True, fit on log-transformed values.
        persist:
            Model persistence mode ("none", "save", "load").
        m_id:
            Model persistence key, derived automatically from parameters
            when left unset

    Returns:
        A ForecastResponse containing metadata and forecasts for the chosen
        variable from the nearest station.

    Raises:
        HTTPException:
            If no station is found, no data is returned, or there aren't
            enough observations for forecasting.
    """
    try:
        import pandas as pd
        from datetime import datetime as dt, timedelta
        from meteostat import Stations, Daily

        # Use tz-naive datetimes because Meteostat expects naive datetime
        # objects and daily aggregation doesn't need timezone information
        today = dt.utcnow().replace(hour=0, minute=0, second=0,
                                    microsecond=0)  # tz-naive
        start_dt = dt.combine(start, dt.min.time()) if start else (
                today - timedelta(days=365 * 5))
        end_dt = dt.combine(end, dt.min.time()) if end else today
        if end_dt < start_dt:
            end_dt = start_dt + timedelta(days=1)

        # Nearest station
        stations = Stations().nearby(lat, lon).fetch(1)
        if stations is None or stations.empty:
            raise HTTPException(status_code=404,
                                detail="No nearby weather station found.")
        station_id = stations.index[0]

        # Fetch daily data
        df = Daily(station_id, start_dt, end_dt).fetch().reset_index()
        if df is None or df.empty:
            raise HTTPException(status_code=404,
                                detail="No weather data returned for the "
                                       "specified period.")

        # Ensure tz-naive datetime column
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        try:
            # If tz-aware, drop the timezone; if already naive,
            # tz_localize(None) raises and is ignored
            df["time"] = df["time"].dt.tz_localize(None)
        except Exception:
            pass

        # Pick a variable; fall back if requested one is missing
        if var not in df.columns:
            for candidate in ["tavg", "tmean", "tmax", "tmin", "prcp"]:
                if candidate in df.columns:
                    var = candidate
                    break

        df = df.rename(columns={"time": "date", var: "value"}).dropna(
            subset=["date", "value"])

        # Build a daily series (tz-naive index)
        y, meta = series_from_df(df, date_col="date", value_col="value",
                                 freq="D", log_transform=log_transform)
        if meta["n_obs"] < 30:
            raise HTTPException(status_code=400,
                                detail="Not enough observations for "
                                       "forecasting (minimum 30).")

        if persist != "none" and not m_id:
            m_id = (
                f"weather:{lat:.4f},{lon:.4f}:{var}:"
                f"m={m or 0}:"
                f"log={int(bool(log_transform))}:"
                f"sea={int(bool(seasonal))}"
            )

        results = run_models(
            y,
            horizon=horizon,
            model=model,
            seasonal=seasonal,
            m=m,
            used_log=meta.get("log_transform", False),
            persist_mode=persist,
            model_id=m_id,
        )

        response = {"metadata": meta}
        if "arima" in results:
            response["arima"] = {
                "forecast": serialize_forecast(results["arima"]["forecast"]),
                "conf_int": serialize_conf_int(
                    results["arima"].get("conf_int")),
                "aic": safe_float(results["arima"].get("aic")),
                "bic": safe_float(results["arima"].get("bic")),
                "order": list(results["arima"].get("order") or []),
                "seasonal_order": list(
                    results["arima"].get("seasonal_order") or []),
            }
        if "ets" in results:
            response["ets"] = {
                "forecast": serialize_forecast(results["ets"]["forecast"]),
                "conf_int": None,
                "aic": safe_float(results["ets"].get("aic")),
                "bic": safe_float(results["ets"].get("bic")),
                "sse": safe_float(results["ets"].get("sse")),
            }

        return JSONResponse(jsonable_encoder(response))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500,
                            detail=f"Error fetching or forecasting weather "
                                   f"data: {e}")
