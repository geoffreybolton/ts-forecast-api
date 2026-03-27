import csv
from typing import List

import pandas as pd


def _bool_str(x: bool) -> str:
    """
    Convert a boolean flag to the lowercase string "true" or "false".

    Used when sending boolean fields in form-encoded requests.

    Args:
        x:
            Boolean value to convert.

    Returns:
        str:
            "true" if x is True, otherwise "false".
    """
    return "true" if x else "false"


def _post_sales_forecast(client, csv_bytes: bytes, **form):
    """
    Helper to call the /forecast/sales endpoint in tests.

    Builds a multipart/form-data request with an in-memory CSV file and
    accompanying form fields, then posts it to the forecast endpoint.

    Args:
        client:
            FastAPI TestClient (or compatible) used to send the request.
        csv_bytes:
            CSV payload containing the sales time series with columns
            "date" and "sales".
        **form:
            Additional form field overrides for the forecast request. Accepts
            the following keys:
                - horizon (int): Forecast horizon
                - model (str): "arima", "ets", or "both".
                - seasonal (bool): Whether to use seasonal models.
                - freq (str): Pandas frequency string, e.g. "MS" or "D".
                - log_transform (bool): Whether to request log-transform.
                - persist (str): "none", "save", or "load".
                - m (int): Seasonal period.
                - m_id (str): Explicit model ID for persistence.

    Returns:
        The response object returned by the client.
    """
    files = {"file": ("sales.csv", csv_bytes, "text/csv")}
    data = {
        "date_col": "date",
        "value_col": "sales",
        "horizon": str(form.get("horizon", 3)),
        "model": form.get("model", "arima"),
        "seasonal": _bool_str(form.get("seasonal", False)),
        "freq": form.get("freq", "MS"),
        "log_transform": _bool_str(form.get("log_transform", False)),
        "persist": form.get("persist", "none"),
    }
    if "m" in form and form["m"] is not None:
        data["m"] = str(form["m"])
    if "m_id" in form and form["m_id"]:
        data["m_id"] = form["m_id"]

    return client.post("/forecast/sales", files=files, data=data)


def _post_sales_download(client, csv_bytes: bytes, **form):
    """
    Helper to call the /download/sales endpoint in tests.

    Similar to _post_sales_forecast, but targets the CSV download endpoint
    and includes the include_history flag to control whether the historical
    series is present in the output file.
    """
    files = {"file": ("sales.csv", csv_bytes, "text/csv")}
    data = {
        "date_col": "date",
        "value_col": "sales",
        "horizon": str(form.get("horizon", 3)),
        "model": form.get("model", "arima"),
        "seasonal": _bool_str(form.get("seasonal", False)),
        "freq": form.get("freq", "MS"),
        "log_transform": _bool_str(form.get("log_transform", False)),
        "persist": form.get("persist", "none"),
        "include_history": _bool_str(form.get("include_history", True)),
    }
    if "m" in form and form["m"] is not None:
        data["m"] = str(form["m"])
    if "m_id" in form and form["m_id"]:
        data["m_id"] = form["m_id"]

    return client.post("/download/sales", files=files, data=data)


def test_health_ok(client):
    """
    Basic health check endpoint that returns HTTP 200 and status 'ok'.
    """
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


def test_forecast_sales_arima_structure_future_only(client, monthly_sales_csv):
    """
    ARIMA sales forecast returns expected structure and only future timestamps.

    Verifies:
        - Metadata has the correct number of observations.
        - Only ARIMA results are present (no ETS).
        - Forecast and confidence interval lengths match the horizon.
        - Forecast timestamps are strictly after the training end date.
    """
    r = _post_sales_forecast(client, monthly_sales_csv, model="arima",
                             horizon=3, freq="MS")
    assert r.status_code == 200, r.text
    payload = r.json()
    meta = payload["metadata"]
    assert meta["n_obs"] == 24
    assert isinstance(meta["start"], str) and isinstance(meta["end"], str)

    # ARIMA forecast present with CI, ETS absent
    assert payload["arima"] is not None
    assert payload.get("ets") is None

    arima_fc = payload["arima"]["forecast"]
    arima_ci = payload["arima"]["conf_int"]
    assert len(arima_fc) == 3
    assert len(arima_ci) == 3

    # Guard against leakage: forecast timestamps strictly after training end
    last_dt = pd.to_datetime(meta["end"])
    first_fc_dt = pd.to_datetime(arima_fc[0]["timestamp"])
    assert first_fc_dt > last_dt


def test_forecast_sales_ets_no_confint_reproducible_timestamps(
        client, monthly_sales_csv):
    """
    ETS forecast omits confidence intervals and yields stable timestamps.

    Runs the same ETS forecast twice and checks:
        - `conf_int` is None for ETS.
        - Forecast timestamps are identical across runs.
        - The number of forecast points matches the horizon.
    """
    r1 = _post_sales_forecast(client, monthly_sales_csv, model="ets",
                              horizon=4, freq="MS")
    r2 = _post_sales_forecast(client, monthly_sales_csv, model="ets",
                              horizon=4, freq="MS")
    assert r1.status_code == 200 and r2.status_code == 200
    p1, p2 = r1.json(), r2.json()

    # ETS should not have confidence intervals
    assert p1["ets"] is not None
    assert p1["ets"]["conf_int"] is None

    # Reproducibility (structure): timestamps match across identical runs
    ts1 = [pt["timestamp"] for pt in p1["ets"]["forecast"]]
    ts2 = [pt["timestamp"] for pt in p2["ets"]["forecast"]]
    assert ts1 == ts2
    assert len(ts1) == 4


def test_sales_log_transform_skipped_on_nonpositive(client,
                                                    daily_nonpositive_csv):
    """
    Log-transform request is ignored when the series has non-positive values.

    Ensures that when zeros/negatives are present in the input series, the
    service disables log-transform and records a descriptive note.
    """
    r = _post_sales_forecast(client, daily_nonpositive_csv, model="ets",
                             horizon=2, freq="D", log_transform=True)
    assert r.status_code == 200, r.text
    meta = r.json()["metadata"]
    # Because zeros/negatives exist, log_transform should be False with a note
    assert meta["log_transform"] is False
    assert isinstance(meta.get("log_transform_note"), str) and "Skipped" in \
           meta["log_transform_note"]


def test_sales_insufficient_observations_returns_400(client):
    """
    Short sales series returns HTTP 400 with a clear error message.

    Builds a CSV with only four daily observations and confirms that the
    forecast endpoint rejects it due to insufficient history.
    """
    # Only 4 daily points
    import io, numpy as np, pandas as pd
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    df = pd.DataFrame({"date": idx, "sales": np.arange(4, dtype=float)})
    buf = io.BytesIO()
    df.to_csv(buf, index=False);
    csv_bytes = buf.getvalue()
    r = _post_sales_forecast(client, csv_bytes, model="ets", horizon=2,
                             freq="D")
    assert r.status_code == 400
    assert "Not enough observations" in r.json().get("detail", "")


def test_download_sales_csv_has_expected_columns_and_attachment(
        client, monthly_sales_csv):
    """
    Downloaded sales CSV has the expected filename and columns.

    Verifies:
        - Response is an attachment with the correct filename.
        - Header row includes history and ARIMA-related columns.
    """
    r = _post_sales_download(client, monthly_sales_csv, model="arima",
                             horizon=3, freq="MS", include_history=True)
    assert r.status_code == 200
    # Attachment headers
    disp = r.headers.get("content-disposition", "") or r.headers.get(
        "Content-Disposition", "")
    assert "attachment" in disp and "forecast_sales_arima_3.csv" in disp

    # CSV columns include history and arima with bounds
    text = r.text
    reader = csv.reader(text.splitlines())
    header: List[str] = next(reader)
    assert "history" in header
    assert (
            "arima" in header
            and "arima_lower" in header
            and "arima_upper" in header
    )
