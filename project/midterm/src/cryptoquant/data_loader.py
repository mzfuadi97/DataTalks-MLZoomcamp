"""Loading and timestamp normalization for Binance kline archives.

Binance Spot timestamps are milliseconds before 2025-01-01 and microseconds
from 2025-01-01 onward. The parser below determines the unit from timestamp
magnitude, which is robust when monthly files from both eras are concatenated,
and keeps the raw integer until it has chosen a unit.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

KLINE_COLUMNS: List[str] = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
    "ignore",
]

NUMERIC_COLUMNS: List[str] = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
]

# 2025+ Spot timestamps in microseconds are around 1.7e15, while 2021-2024
# millisecond timestamps are around 1.6e12. 1e14 cleanly separates the two.
MICROSECOND_THRESHOLD = 10**14

PathLike = Union[str, Path]


def iter_months(start: str, end: str) -> List[Tuple[int, int]]:
    """Return inclusive (year, month) pairs covering ``start`` through ``end``."""

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts > end_ts:
        raise ValueError("start must be earlier than or equal to end")
    periods = pd.period_range(start=start_ts, end=end_ts, freq="M")
    return [(period.year, period.month) for period in periods]


def monthly_archive_name(symbol: str, interval: str, year: int, month: int) -> str:
    return f"{symbol}-{interval}-{year:04d}-{month:02d}.zip"


MARKET_PATH_MAP = {
    "spot": "spot",
    "futures": "futures/um",
    "futures-um": "futures/um",
    "futures-cm": "futures/cm",
}


def monthly_archive_url(
    symbol: str,
    interval: str,
    year: int,
    month: int,
    market: str = "spot",
    base_url: str = "https://data.binance.vision",
) -> str:
    filename = monthly_archive_name(symbol, interval, year, month)
    market_path = MARKET_PATH_MAP.get(market, market)
    return (
        f"{base_url.rstrip('/')}/data/{market_path}/monthly/klines/"
        f"{symbol}/{interval}/{filename}"
    )


def parse_binance_timestamps(
    values: Union[Sequence[int], pd.Series],
    market: str = "spot",
) -> pd.Series:
    """Parse integer Binance timestamps into UTC datetimes.

    ``market`` is accepted for documentation purposes. Unit detection is based
    on magnitude because that also works for mixed monthly files and avoids
    incorrect parsing when a date boundary is not available.
    """

    if isinstance(values, pd.Series):
        index = values.index
        raw = values.to_numpy()
    else:
        raw = np.asarray(list(values))
        index = pd.RangeIndex(len(raw))

    if len(raw) == 0:
        return pd.Series([], index=index, dtype="datetime64[ns, UTC]")

    numeric = pd.to_numeric(pd.Series(raw, index=index), errors="coerce")
    if numeric.isna().any():
        bad = int(numeric.isna().sum())
        raise ValueError(f"{bad} timestamp value(s) are not numeric")

    integer_values = numeric.astype("int64").to_numpy()
    micro_mask = np.abs(integer_values) >= MICROSECOND_THRESHOLD

    parsed = pd.Series(pd.NaT, index=index, dtype="datetime64[ns, UTC]")
    ms_positions = np.flatnonzero(~micro_mask)
    us_positions = np.flatnonzero(micro_mask)
    if len(ms_positions):
        parsed.iloc[ms_positions] = pd.to_datetime(
            integer_values[ms_positions], unit="ms", utc=True
        ).to_numpy()
    if len(us_positions):
        parsed.iloc[us_positions] = pd.to_datetime(
            integer_values[us_positions], unit="us", utc=True
        ).to_numpy()
    return parsed


def _drop_embedded_header(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop a header-looking first row from a headerless Binance CSV."""

    if frame.empty:
        return frame
    first_open_time = pd.to_numeric(frame.iloc[0]["open_time"], errors="coerce")
    if pd.isna(first_open_time):
        return frame.iloc[1:].reset_index(drop=True)
    return frame


def _finalize_kline_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Kline file contains no data rows")

    frame = _drop_embedded_header(frame)
    missing = [column for column in KLINE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing kline columns: {missing}")

    result = frame.copy()
    result["open_time_raw"] = pd.to_numeric(result["open_time"], errors="coerce")
    result["close_time_raw"] = pd.to_numeric(result["close_time"], errors="coerce")
    if result["open_time_raw"].isna().any():
        raise ValueError("Kline file contains non-numeric open_time values")

    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    result["open_time"] = parse_binance_timestamps(result["open_time_raw"])
    result["close_time"] = parse_binance_timestamps(result["close_time_raw"])
    result = result.drop(columns=["open_time_raw", "close_time_raw", "ignore"])
    return result.reset_index(drop=True)


def load_kline_csv(path: PathLike) -> pd.DataFrame:
    """Load a headerless Binance kline CSV and normalize timestamps."""

    frame = pd.read_csv(
        Path(path),
        header=None,
        names=KLINE_COLUMNS,
        dtype=str,
    )
    return _finalize_kline_frame(frame)


def load_kline_zip(path: PathLike) -> pd.DataFrame:
    """Load the first CSV found inside a Binance kline ZIP archive."""

    with zipfile.ZipFile(Path(path)) as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError(f"No CSV file found in {path}")
        payload = archive.read(csv_members[0])
    frame = pd.read_csv(io.BytesIO(payload), header=None, names=KLINE_COLUMNS, dtype=str)
    return _finalize_kline_frame(frame)


def discover_raw_files(path: PathLike, extensions: Iterable[str] = (".zip", ".csv")) -> List[Path]:
    """Return sorted raw kline files, accepting either a file or a directory."""

    candidate = Path(path)
    if candidate.is_file():
        return [candidate]
    if not candidate.exists():
        return []
    allowed = tuple(extension.lower() for extension in extensions)
    return sorted(
        file_path
        for file_path in candidate.iterdir()
        if file_path.is_file() and file_path.suffix.lower() in allowed
    )


def load_raw_klines(paths: Iterable[PathLike]) -> pd.DataFrame:
    """Load, concatenate and chronologically sort multiple kline files."""

    files: List[Path] = []
    for path in paths:
        files.extend(discover_raw_files(path))
    if not files:
        raise FileNotFoundError("No .zip or .csv kline files were found")

    frames = []
    for file_path in files:
        if file_path.suffix.lower() == ".zip":
            frames.append(load_kline_zip(file_path))
        else:
            frames.append(load_kline_csv(file_path))

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("open_time").reset_index(drop=True)
    return combined


def download_month_archive(
    symbol: str,
    interval: str,
    year: int,
    month: int,
    output_dir: PathLike,
    market: str = "spot",
    base_url: str = "https://data.binance.vision",
    session: Optional[object] = None,
    overwrite: bool = False,
) -> Tuple[Path, bool]:
    """Download one monthly archive. Returns (path, downloaded_now)."""

    import requests

    output_path = Path(output_dir) / monthly_archive_name(symbol, interval, year, month)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        return output_path, False

    url = monthly_archive_url(symbol, interval, year, month, market=market, base_url=base_url)
    http = session or requests.Session()
    response = http.get(url, stream=True, timeout=60)
    if response.status_code == 404:
        raise FileNotFoundError(f"Archive not available (404): {url}")
    response.raise_for_status()

    temporary_path = output_path.with_suffix(output_path.suffix + ".part")
    with temporary_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 256):
            if chunk:
                handle.write(chunk)
    temporary_path.replace(output_path)
    return output_path, True


def read_dataset(path: PathLike) -> pd.DataFrame:
    """Read a prepared Parquet or CSV dataset."""

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if dataset_path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(dataset_path)
    else:
        frame = pd.read_csv(dataset_path)
    if "open_time" in frame.columns and not pd.api.types.is_datetime64_any_dtype(frame["open_time"]):
        frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    return frame
