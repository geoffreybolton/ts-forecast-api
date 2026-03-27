import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# Ensure the project root (which contains the "app" package) is importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    return TestClient(app)


def make_csv_bytes(start: str, periods: int, freq: str, colname: str = "value",
                   positive: bool = True, include_zero: bool = False) -> bytes:
    """
    Build an in-memory CSV bytes payload with a 'date' column.

    Generates a deterministic numeric series that can be strictly positive or
    include zeros/negatives for log-transform edge cases.
    """
    idx = pd.date_range(start=start, periods=periods, freq=freq)
    # Simple deterministic trajectory
    vals = np.linspace(100.0, 100.0 + periods - 1, periods, dtype=float)
    if not positive:
        vals = vals - (periods // 2 + 5)
    if include_zero:
        vals[0] = 0.0
    df = pd.DataFrame({"date": idx, colname: vals})
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


@pytest.fixture
def monthly_sales_csv():
    return make_csv_bytes(start="2019-01-01", periods=24, freq="MS",
                          colname="sales")


@pytest.fixture
def daily_nonpositive_csv():
    # Includes a zero and negatives for log-transform edge case
    return make_csv_bytes(start="2024-01-01", periods=10, freq="D",
                          colname="sales", positive=False, include_zero=True)
