# ts-forecast-api

A FastAPI service that runs classic time series forecasts over HTTP.

It supports:
- sales forecasts from an uploaded CSV
- stock forecasts from Yahoo Finance (falls back to Stooq)
- weather forecasts from Meteostat (nearest station to a latitude and longitude)
- ARIMA (pmdarima) and ETS / Holt-Winters (statsmodels)
- optional model save/load using `persist` + `m_id`

Not financial advice.

---

## Run

Python 3.10+

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
uvicorn app.main:app --reload
```

Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
Health: `GET /health`

On Windows there's also:

```powershell
.\setup_and_run.ps1
```

---

## Endpoints

### Sales (upload CSV)

You send a CSV with a date column and a numeric value column.

**JSON**

```bash
curl -X POST "http://127.0.0.1:8000/forecast/sales" ^
  -F "file=@data/samples/sales_sample.csv" ^
  -F "date_col=date" ^
  -F "value_col=sales" ^
  -F "horizon=12" ^
  -F "model=both"
```

**CSV download**

```bash
curl -X POST "http://127.0.0.1:8000/download/sales" ^
  -F "file=@data/samples/sales_sample.csv" ^
  -F "date_col=date" ^
  -F "value_col=sales" ^
  -F "horizon=12" ^
  -F "model=arima" ^
  -F "include_history=true" ^
  -o forecast_sales.csv
```

Common fields:

- `model`: `arima`, `ets`, or `both`
- `horizon`: number of future steps
- optional: `freq`, `seasonal`, `m`, `log_transform`, `persist`, `m_id`

### Stocks

- `GET /forecast/stocks/{ticker}`
- `GET /download/stocks/{ticker}`

Example:

```bash
curl "http://127.0.0.1:8000/forecast/stocks/MSFT?horizon=30&model=both&period=5y&interval=1d"
```

### Weather

- `GET /forecast/weather`
- `GET /download/weather`

Example:

```bash
curl "http://127.0.0.1:8000/forecast/weather?lat=40.7128&lon=-74.0060&var=tavg&horizon=14&model=ets"
```

---

## Persistence (persist, m_id)

If you want to reuse a fitted model:

- `persist=save&m_id=my-id` saves a fitted model under that ID
- `persist=load&m_id=my-id` loads it and forecasts without refitting

If you set `persist` but omit `m_id`, the API derives one automatically:

- sales: based on the uploaded series
- stocks and weather: based on request params

Models are stored under `app/saved_models/`. Use it via `persist` + `m_id`.

---

## Notes

- Minimum observations: sales >= 5, stocks >= 20, weather >= 30
- `log_transform=true` only applies if all values are > 0 (otherwise, it's skipped and noted in metadata)
- ARIMA returns a 95% confidence interval when available; ETS returns point forecasts only

---

## Project structure

```text
app/
  main.py           FastAPI app and routes
  models/
    forecasting.py  series prep and ARIMA/ETS fit/forecast
  persistence.py    joblib save/load helpers
  schemas.py        Pydantic response models
  utils.py          JSON/CSV helpers

data/
  samples/          sample CSV inputs

tests/              pytest tests

pytest.ini          pytest config
requirements.txt    pip dependencies
setup_and_run.ps1   PowerShell run helper
```

---

## Tests

```bash
pip install pytest httpx
pytest
```

The tests focus on the sales endpoints (offline), core series handling, and persistence via `persist` + `m_id`.

---

## License

MIT. See `LICENSE`.
