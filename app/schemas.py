from __future__ import annotations
from pydantic import BaseModel
from typing import Optional, List


class SeriesMeta(BaseModel):
    """
    Metadata describing the input time series.

    Captures basic information about the series used for forecasting,
    including its length, time span, inferred frequency, and any
    transformations applied.

    Attributes:
        n_obs:
            Number of observations in the series.
        start:
            String representation of the first timestamp.
        end:
            String representation of the last timestamp.
        inferred_freq:
            Pandas frequency alias inferred from the datetime index (e.g.
            "MS", "M", or "D"), if available.
        log_transform:
            Whether a log transform was applied to the data.
        log_transform_note:
            Note explaining why or how the log transform was applied,
            if present.
    """
    n_obs: int
    start: Optional[str]
    end: Optional[str]
    inferred_freq: Optional[str] = None
    log_transform: bool = False
    log_transform_note: Optional[str] = None


class ForecastPoint(BaseModel):
    """
    A single point in a forecast time series.

    Attributes:
        timestamp:
            Timestamp of the forecasted point as a string.
        value:
            Forecasted numeric value at the given timestamp.
    """
    timestamp: str
    value: float


class ConfIntPoint(BaseModel):
    """
    A confidence interval for a single forecasted timestamp.

    Attributes:
        timestamp:
            Timestamp corresponding to the interval.
        lower:
            Lower bound of the confidence interval.
        upper:
            Upper bound of the confidence interval.
    """
    timestamp: str
    lower: float
    upper: float


class ModelResult(BaseModel):
    """
    Forecast results and diagnostics for a single model.

    Holds the forecast trajectory, optional confidence intervals, and
    model-specific information such as AIC/BIC, orders, and SSE.

    Attributes:
        forecast:
            Sequence of forecasted points.
        conf_int:
            Optional sequence of confidence interval points aligned with
            the forecast.
        aic:
            Akaike Information Criterion for the fitted model.
        bic:
            Bayesian Information Criterion for the fitted model.
        order:
            Non-seasonal model order, e.g. [p, d, q] for ARIMA.
        seasonal_order:
            Seasonal order, e.g. [P, D, Q, m] for seasonal ARIMA.
        sse:
            Sum of squared errors, typically for ETS models.
    """
    forecast: List[ForecastPoint]
    conf_int: Optional[List[ConfIntPoint]] = None
    aic: Optional[float] = None
    bic: Optional[float] = None
    order: Optional[List[int]] = None
    seasonal_order: Optional[List[int]] = None
    sse: Optional[float] = None


class ForecastResponse(BaseModel):
    """
    Top-level response schema for time series forecasting.

    Combines series metadata with per-model forecast results. Either or both
    of the `arima` and `ets` fields might be present depending on which models
    were requested and successfully fitted.

    Attributes:
        metadata:
            Metadata about the input time series and any preprocessing.
        arima:
            Forecast results and diagnostics for the ARIMA model, if computed.
        ets:
            Forecast results and diagnostics for the ETS model, if computed.
    """
    metadata: SeriesMeta
    arima: Optional[ModelResult] = None
    ets: Optional[ModelResult] = None
