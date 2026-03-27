import io
import numpy as np
import pandas as pd
from typing import Sequence


def _monthly_csv(values: Sequence[float], start: str = "2019-01-01",
                 colname: str = "sales") -> io.BytesIO:
    """
    Build a monthly time-series CSV-like buffer for tests.

    Creates a DataFrame with a monthly-start date column and a single numeric
    column, writes it to an in-memory BytesIO buffer, and rewinds it, so it can
    be used as an uploaded file payload.

    Args:
        values:
            Sequence of numeric values for the series.
        start:
            Start date for the monthly index (e.g. "2019-01-01").
        colname:
            Name of the numeric column (default "sales").

    Returns:
        A buffer positioned at the start, containing CSV data with columns
        "date" and `colname`.
    """
    dates = pd.date_range(start=start, periods=len(values), freq="MS")
    df = pd.DataFrame({"date": dates, colname: values})
    bio = io.BytesIO()
    df.to_csv(bio, index=False)
    bio.seek(0)
    return bio


def test_sales_persistence_save_then_load_same_id(client, tmp_path,
                                                  monkeypatch):
    """
    Loading with same m_id reuses the saved ETS model (identical forecasts).

    Steps:
      1. Save an ETS model with a given m_id for a base series.
      2. Call the endpoint again with the same dates but scaled values, using
         persist='load' and the same m_id.
      3. Verify that forecast values and timestamps match exactly, confirming
         that the saved model was reused instead of refit.
    """
    # Redirect model storage to a temp directory
    import app.persistence as P
    monkeypatch.setattr(P, "BASE_DIR", tmp_path, raising=False)

    # Save with explicit m_id
    base_vals = np.linspace(100.0, 200.0, 24)
    csv1 = _monthly_csv(base_vals)
    files = {"file": ("sales.csv", csv1, "text/csv")}
    m_id = "ets-http-roundtrip"
    data_save = {
        "date_col": "date",
        "value_col": "sales",
        "horizon": "3",
        "model": "ets",
        "seasonal": "false",
        "freq": "MS",
        "log_transform": "false",
        "persist": "save",
        "m_id": m_id,
    }
    r1 = client.post("/forecast/sales", files=files, data=data_save)
    assert r1.status_code == 200, r1.text
    body1 = r1.json()
    ets1 = body1["ets"]["forecast"]
    vals1 = [pt["value"] for pt in ets1]
    ts1 = [pt["timestamp"] for pt in ets1]
    # Ensure a model artifact exists
    joblibs_after_save = list(tmp_path.glob("*.joblib"))
    assert len(joblibs_after_save) >= 1

    # Load the same model id, but upload scaled values (same dates)
    scaled_vals = base_vals * 10.0  # Substantial change ensures refit differs
    csv2 = _monthly_csv(scaled_vals)
    files2 = {"file": ("sales.csv", csv2, "text/csv")}
    data_load = {
        "date_col": "date",
        "value_col": "sales",
        "horizon": "3",
        "model": "ets",
        "seasonal": "false",
        "freq": "MS",
        "log_transform": "false",
        "persist": "load",
        "m_id": m_id,
    }
    r2 = client.post("/forecast/sales", files=files2, data=data_load)
    assert r2.status_code == 200, r2.text
    body2 = r2.json()
    ets2 = body2["ets"]["forecast"]
    vals2 = [pt["value"] for pt in ets2]
    ts2 = [pt["timestamp"] for pt in ets2]

    # Reusing the saved model means forecasts and timestamps must match
    assert vals2 == vals1
    assert ts2 == ts1


def test_sales_persistence_auto_id_creates_artifact(client, tmp_path,
                                                    monkeypatch):
    """
    When persist='save' and m_id is omitted, the endpoint auto-derives a
    stable ID. We confirm that at least one new .joblib appears in the
    temp model directory after the call.
    """
    import app.persistence as P
    monkeypatch.setattr(P, "BASE_DIR", tmp_path, raising=False)

    before = set(tmp_path.glob("*.joblib"))

    # Small but valid series (>=5 points); ETS is fast and reliable here
    vals = np.linspace(50.0, 60.0, 8)
    csvb = _monthly_csv(vals)
    files = {"file": ("sales.csv", csvb, "text/csv")}
    data = {
        "date_col": "date",
        "value_col": "sales",
        "horizon": "2",
        "model": "ets",
        "seasonal": "false",
        "freq": "MS",
        "log_transform": "false",
        "persist": "save",  # No m_id provided, so auto-derive it
        # Intentionally omit m_id
    }
    r = client.post("/forecast/sales", files=files, data=data)
    assert r.status_code == 200, r.text

    after = set(tmp_path.glob("*.joblib"))
    # At least one new artifact must have been created
    assert len(after - before) >= 1
