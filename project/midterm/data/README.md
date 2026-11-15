# Data Directory

This project uses **Binance Spot kline** data for `BTCUSDT` at the `1h`
interval, downloaded from <https://data.binance.vision/>.

## Layout

```text
data/
├── raw/
│   └── binance/
│       └── spot/
│           └── BTCUSDT/
│               └── 1h/          # monthly ZIP archives, immutable
├── interim/                     # cleaned canonical dataset + quality report
└── processed/                   # model-ready features and targets
```

## Policy

- `raw/` is immutable. Never edit a downloaded archive by hand.
- `interim/` contains `BTCUSDT_1h_clean.parquet` and
  `data_quality_report.json`.
- `processed/` contains `BTCUSDT_1h_features.parquet`, which includes the
  current-row features, the next-candle return and the binary target.
- Raw archives and generated Parquet files are git-ignored because they can be
  reconstructed from the documented download command.
- Missing candles are reported, never synthesized. Rows affected by warm-up,
  missing features or an unavailable next candle are excluded from training.

## Rebuild

```bash
python scripts/download_data.py
python scripts/prepare_data.py
```

See the repository `README.md` for the full workflow.
