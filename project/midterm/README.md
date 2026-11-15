# CryptoQuant ML

End-to-end machine learning project for predicting the direction of the next
**BTCUSDT 1-hour candle** using Binance Spot kline data.

This repository contains the complete midterm workflow:

- Reproducible Binance archive download and checksum verification.
- Timestamp normalization for both millisecond and microsecond Spot archives.
- Data validation, conservative cleaning and gap reporting.
- Exploratory data analysis.
- Leakage-safe technical and statistical feature engineering.
- Chronological train/validation/test splits.
- Model comparison and time-aware hyperparameter tuning.
- One-time test evaluation, feature importance and a long-only paper-trading simulation.
- A FastAPI prediction service, Docker packaging, tests and metadata.

> **Disclaimer:** This is educational research and paper-trading analysis. It is
> not financial advice and does not execute real trades.

---

## 1. Problem Statement

Cryptocurrency markets trade continuously and can change regime quickly.
Manually reviewing years of candles to judge short-term direction is difficult
and inconsistent.

The project asks:

> Can a supervised model use historical BTCUSDT 1h OHLCV data and derived
> technical indicators to estimate whether the next candle will close higher
> than the current candle?

At the close of candle `t`:

```text
r[t+1] = Close[t+1] / Close[t] - 1
y[t]   = 1 if r[t+1] > threshold else 0
```

`1` means **UP**; `0` means **NOT_UP**. The default threshold is `0.0`; a
cost-aware threshold can be configured through `configs/config.yaml`.

---

## 2. Dataset and Target

| Setting | Value |
|---|---|
| Market | Binance Spot |
| Symbol | `BTCUSDT` |
| Data type | Klines / candlesticks |
| Interval | `1h` |
| Range | 2021-01-01 to 2025-12-31 |
| Source | <https://data.binance.vision/> |
| Prediction horizon | Next 1-hour candle |
| Task | Binary classification (UP / NOT_UP) |

### Timestamp handling

Binance Spot timestamps are **milliseconds before 2025-01-01** and
**microseconds from 2025-01-01 onward**. The loader keeps the raw integer,
detects the unit by magnitude (`>= 1e14` means microseconds), normalizes all
timestamps to UTC, sorts chronologically and verifies duplicate timestamps.

### Kline data dictionary

| Column | Meaning | Use |
|---|---|---|
| `open_time` | Candle opening timestamp | Index/time features |
| `open` | Opening price | Feature |
| `high` | Highest price | Feature |
| `low` | Lowest price | Feature |
| `close` | Closing price | Feature/target |
| `volume` | Base-asset volume | Feature |
| `close_time` | Candle closing timestamp | Validation |
| `quote_asset_volume` | Quote-asset volume | Feature |
| `number_of_trades` | Trades in candle | Feature |
| `taker_buy_base_asset_volume` | Taker-buy base volume | Feature |
| `taker_buy_quote_asset_volume` | Taker-buy quote volume | Feature |
| `ignore` | Unused archive placeholder | Dropped |

### Data policy

- `data/raw/` is immutable.
- `data/interim/` contains the cleaned canonical Parquet and quality report.
- `data/processed/` contains the model-ready feature dataset.
- Missing candles are reported, never synthesized.
- Rows affected by indicator warm-up, missing features or an unavailable next
  candle are excluded from training.

See [`data/README.md`](data/README.md) for the storage policy.

---

## 3. Feature Engineering

All features are computable at prediction time from candle `t` and earlier.
Indicators are calculated inside contiguous segments, so rolling and recursive
features never bridge a timestamp gap.

| Group | Examples |
|---|---|
| Returns | `return_1`, `return_3`, `return_6`, `return_12`, `return_24` |
| Candle structure | `price_range`, `body_return`, `upper_shadow`, `lower_shadow`, `close_position` |
| Moving averages | EMA 10/20/50, SMA 10/20 and relative distances |
| Momentum | RSI 14, MACD, MACD signal/histogram, ROC 12 |
| Volatility | ATR 14, rolling volatility 6/12/24, high-low range, Bollinger width |
| Volume/activity | volume change, log volume, quote volume, trades, taker-buy ratios |
| Time | hour, weekday, weekend flag, sine/cosine encodings |

The exact ordered feature contract is defined by `FEATURE_COLUMNS` in
`src/cryptoquant/features.py` and stored in the model artifact and metadata.

Indicator conventions:

- RSI and ATR use Wilder-style exponential smoothing with `alpha = 1 / window`.
- MACD is `EMA(12) - EMA(26)`; the signal line is `EMA(9)` of MACD.
- Bollinger width is `4 * rolling_std(close, 20) / SMA(20)`.
- Returns and rolling statistics use trailing windows only.
- Package versions are pinned in `requirements.txt` and recorded in
  `models/model_metadata.json` after training.

### Leakage prevention

- No negative shifts in feature columns.
- Target is created after features and only from the next candle.
- Scalers/imputers are inside scikit-learn pipelines and are fit on training data only.
- Chronological splits; no random shuffling.
- `TimeSeriesSplit(gap=1)` during tuning.
- Rows whose label candle crosses a partition boundary are purged.
- Feature generation segments the data at gaps.
- The final test period is evaluated once after model/threshold selection.

---

## 4. Repository Structure

```text
cryptoquant_ml_midterm_project.md   # Original project specification
README.md
requirements.txt
requirements-dev.txt
pyproject.toml
Dockerfile
.dockerignore
.gitignore
.env.example

configs/
└── config.yaml

data/
├── README.md
├── raw/binance/spot/BTCUSDT/1h/
├── interim/
└── processed/

notebooks/
└── notebook.ipynb

src/cryptoquant/
├── __init__.py
├── config.py
├── data_loader.py
├── validation.py
├── preprocessing.py
├── features.py
├── target.py
├── modeling.py
├── evaluation.py
└── schemas.py

app/
├── __init__.py
└── main.py

tests/
├── conftest.py
├── helpers.py
├── test_data_validation.py
├── test_features.py
└── test_api.py

models/
├── .gitkeep
└── model_metadata.json       # placeholder until train.py runs

reports/                      # generated by train.py
scripts/
├── download_data.py
└── prepare_data.py

train.py
predict.py
```

---

## 5. Quickstart

### 5.1 Environment

Python 3.9+ is required. Python 3.11 is used by the Docker image.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Optional editable install (recommended for imports outside the repository root):

```bash
pip install -e .
```

### 5.2 Download the Binance data

```bash
python scripts/download_data.py
```

This downloads monthly `BTCUSDT-1h-YYYY-MM.zip` archives and `.CHECKSUM`
files, verifies SHA-256, checks ZIP integrity and writes
`data/raw/binance/spot/BTCUSDT/1h/manifest.json`.

Useful options:

```bash
python scripts/download_data.py --start 2021-01-01 --end 2025-12-31
python scripts/download_data.py --workers 4
python scripts/download_data.py --overwrite
python scripts/download_data.py --skip-checksum   # not recommended
```

The manifest records the source URL, download date, checksum status and any
archives that were missing at the source.

### 5.3 Prepare the dataset

```bash
python scripts/prepare_data.py
```

Outputs:

- `data/interim/BTCUSDT_1h_clean.parquet`
- `data/interim/data_quality_report.json`
- `data/processed/BTCUSDT_1h_features.parquet`

The report records row counts, duplicates, invalid OHLC rows, gaps and the
number of rows excluded during feature/target warm-up.

### 5.4 Train and select a model

```bash
python train.py \
  --input data/processed/BTCUSDT_1h_features.parquet \
  --output models/
```

The default run compares:

- Logistic Regression
- Random Forest
- HistGradientBoosting

Each candidate is tuned with `RandomizedSearchCV` and an expanding-window
`TimeSeriesSplit`, selecting on validation **F1 for the UP class**. The final
model is refit on train + validation and evaluated once on the 2025 test
period.

Faster smoke runs:

```bash
python train.py --models logistic_regression random_forest --search-iterations 5
python train.py --no-tune --skip-permutation
```

If the processed dataset is absent but raw archives exist, `train.py` rebuilds
the processed dataset automatically.

### 5.5 Generated artifacts

```text
models/
├── cryptoquant_model.joblib   # fitted pipeline + feature contract + threshold
└── model_metadata.json        # metrics, splits, versions, importance, backtest

reports/
├── model_comparison.csv
├── feature_importance_native.csv
├── feature_importance_permutation.csv
├── test_predictions.csv
└── backtest_equity_test.csv
```

The metadata includes model name/version, training range, split boundaries,
target definition, feature order, validation/test metrics, best parameters,
library versions, training timestamp and paper-trading assumptions.

> Only load artifacts you trust. `joblib`/pickle files can execute code when
> loaded.

---

## 6. Run the API Locally

Start the service from the repository root:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The model path defaults to `models/cryptoquant_model.joblib`. Override it with:

PowerShell:

```powershell
$env:MODEL_PATH = "models/cryptoquant_model.joblib"
```

Linux/macOS:

```bash
export MODEL_PATH=models/cryptoquant_model.joblib
```

Endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Health and model-loading status |
| GET | `/metadata` | Model metadata |
| POST | `/predict` | Next-candle prediction |
| GET | `/docs` | Interactive OpenAPI documentation |

Health check:

```bash
curl http://localhost:8000/health
```

The service stays up in a **degraded** state if the artifact is missing;
`/predict` and `/metadata` return `503` until a model is available.

### Prediction request

The API accepts a recent, consecutive sequence of candles. It calculates the
same features used during training and rejects too-few, duplicated, gapped or
out-of-order candles.

Build a request from the end of the processed dataset:

```python
import json
import pandas as pd
import requests

frame = pd.read_parquet("data/processed/BTCUSDT_1h_features.parquet").tail(80)
columns = [
    "open_time", "open", "high", "low", "close", "volume",
    "quote_asset_volume", "number_of_trades",
    "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume",
]

candles = []
for row in frame[columns].to_dict(orient="records"):
    row["open_time"] = pd.Timestamp(row["open_time"]).isoformat().replace("+00:00", "Z")
    candles.append({key: (value if key == "open_time" else float(value)) for key, value in row.items()})

payload = {
    "symbol": "BTCUSDT",
    "interval": "1h",
    "candles": candles,
}

response = requests.post("http://localhost:8000/predict", json=payload, timeout=30)
print(json.dumps(response.json(), indent=2))
```

Example response shape:

```json
{
  "symbol": "BTCUSDT",
  "interval": "1h",
  "prediction": "UP",
  "probability_up": 0.57,
  "model_version": "1.0.0",
  "prediction_horizon": "next_1h",
  "threshold": 0.5,
  "as_of": "2025-12-31T22:00:00Z"
}
```

The numbers above illustrate the schema only.

### CLI prediction

```bash
python predict.py \
  --model models/cryptoquant_model.joblib \
  --input data/processed/recent_candles.csv
```

The CSV must contain the same OHLCV columns used by the API and at least 60
consecutive candles.

---

## 7. Docker

Train the model first so the artifact exists inside the build context.

```bash
docker build -t cryptoquant-ml .
docker run --rm -p 8000:8000 cryptoquant-ml
```

Test:

```bash
curl http://localhost:8000/health
```

Open <http://localhost:8000/docs>.

The `.dockerignore` excludes raw data, notebooks, tests and the virtual
environment. The image installs pinned dependencies and runs Uvicorn as a
non-root user. No API keys or secrets are included.

To use a model trained outside the image:

```bash
docker run --rm -p 8000:8000 -v "${PWD}/models:/app/models" cryptoquant-ml
```

---

## 8. Tests

```bash
python -m pytest
```

The suite uses synthetic candles and a temporary model artifact; it does **not**
download data. Coverage includes:

- Millisecond and microsecond timestamp parsing.
- Kline column assignment and embedded-header handling.
- Duplicate timestamps, invalid OHLC, negative volume and gap detection.
- Conservative cleaning that preserves valid large price moves.
- No future information in features.
- Features do not bridge gaps.
- Target alignment with the next candle and boundary purging.
- Valid prediction requests, metadata and health endpoints.
- Rejection of too-few, duplicated, out-of-order, gapped and invalid candles.
- Degraded behavior when the model artifact is absent.

---

## 9. Notebook

```bash
jupyter notebook notebooks/notebook.ipynb
```

The notebook covers dataset overview, data quality, price/volume charts,
returns, target balance, correlations, leakage checks, model comparison, final
test evaluation, backtesting and feature importance. It can load the processed
Parquet or rebuild it from raw archives.

---

## 10. Experimental Design

| Split | Period | Purpose |
|---|---|---|
| Train | 2021-01-01 to 2023-12-31 | Fit candidate models |
| Validation | 2024-01-01 to 2024-12-31 | Tune, compare, select threshold |
| Test | 2025-01-01 to 2025-12-31 | Final one-time evaluation |

Selection metric: **F1 for the UP class**, also reporting precision, recall,
ROC-AUC, PR-AUC and the confusion matrix. Accuracy alone is not used because a
majority-class baseline can look deceptively strong.

### Paper-trading assumptions

A LONG signal is generated when `probability_up >= threshold`; otherwise the
strategy is flat. Execution is simulated at the **next candle open** and exit
at the **next candle close**. Costs are configurable in `configs/config.yaml`:

- Entry and exit fee: `0.001` per side.
- Slippage: `0.0005` per side.
- Round-trip cost: `2 * (fee + slippage) = 0.003`.

These are simulation assumptions, not a claim about any user's Binance fee tier
or execution quality.

---

## 11. Results

Real-data metrics are produced by `train.py` into `models/model_metadata.json`
and `reports/`. This repository does not ship a pre-trained artifact because
the raw Binance dataset is intentionally not committed; run the quickstart to
generate reproducible metrics on your machine.

After training, fill this table from the generated reports:

| Model | Val F1 | Val PR-AUC | Val ROC-AUC | Test F1 | Test PR-AUC | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | — | — | — | — | — | — |
| Random Forest | — | — | — | — | — | — |
| HistGradientBoosting | — | — | — | — | — | — |

Paper-trading evidence is written to `reports/backtest_equity_test.csv`.

---

## 12. Evaluation Checklist

| Criterion | Evidence in this repository |
|---|---|
| Problem description | README problem statement and target design |
| EDA | `notebooks/notebook.ipynb` with written observation cells |
| Model training | Three model families, time-aware tuning, validation comparison |
| Export notebook | Reproducible `train.py` |
| Reproducibility | Download script, manifest, checksums and pinned dependencies |
| Model deployment | FastAPI service with `/predict`, `/health`, `/metadata`, `/docs` |
| Dependency management | `requirements.txt`, `requirements-dev.txt`, `pyproject.toml` |
| Containerization | `Dockerfile`, `.dockerignore`, documented build/run commands |
| Local Docker deployment | Dockerfile, `.dockerignore`, and documented build/run commands |

---

## 13. Local Docker Deployment

Cloud Run is not required. Use the local Docker workflow only.

Start the local full-stack services:

```bash
docker compose up --build
```

The stack runs:

- FastAPI prediction service on `http://localhost:8000`.
- Next.js dashboard on `http://localhost:3000`.

The frontend calls the FastAPI service at `http://localhost:8000`.

---

## 14. Reproducibility Checklist

1. Clone the repository.
2. Create and activate the environment.
3. Install pinned dependencies.
4. Download the specified Binance archives and verify checksums.
5. Run `scripts/prepare_data.py`.
6. Run the notebook from top to bottom.
7. Run `train.py` and confirm the artifact and metadata are written.
8. Start the API and test `/health`, `/metadata` and `/predict`.
9. Build and run the Docker image.
10. Record the random seed, package versions, data range and any missing source files.

---

## 15. Limitations and Responsible Use

- Historical patterns may not persist in future market conditions.
- A high classification score does not imply a profitable strategy.
- Fees, spread, slippage and execution timing can materially change returns.
- Technical indicators are transformations of past prices/volume, not
  independent guarantees of predictive information.
- Repeated experiments on the test set can cause overfitting.
- Binance archives can be revised; preserve manifests and checksums.
- Spot and Futures datasets have different semantics; do not mix them without
  documenting the differences.
- This project is educational research and paper-trading analysis, not
  financial advice or an automated investment system.

---

## 16. Official References

1. Binance Public Data: <https://github.com/binance/binance-public-data>
2. Binance Data Vision archive: <https://data.binance.vision/>
3. Binance kline schema and README: <https://github.com/binance/binance-public-data/blob/master/README.md>
4. Binance Python downloader: <https://github.com/binance/binance-public-data/tree/master/python>
5. Scikit-learn `TimeSeriesSplit`: <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html>
6. FastAPI: <https://fastapi.tiangolo.com/>
7. Docker: <https://docs.docker.com/>
