"""Download Binance monthly kline archives with checksum verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cryptoquant.config import load_config, resolve_path  # noqa: E402
from cryptoquant.data_loader import (  # noqa: E402
    iter_months,
    monthly_archive_name,
    monthly_archive_url,
)

USER_AGENT = "cryptoquant-ml/1.0 (+https://github.com/binance/binance-public-data)"


def build_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checksum(checksum_path: Path) -> str:
    content = checksum_path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Checksum file is empty: {checksum_path}")
    return content.split()[0].lower()


def download_checksum(
    session: requests.Session,
    url: str,
    destination: Path,
    overwrite: bool = False,
) -> Optional[Path]:
    if destination.exists() and not overwrite:
        return destination
    response = session.get(url, timeout=60)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def verify_zip_integrity(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except zipfile.BadZipFile:
        return False


def process_month(
    symbol: str,
    interval: str,
    market: str,
    base_url: str,
    output_dir: Path,
    year: int,
    month: int,
    overwrite: bool,
    verify_checksum: bool,
) -> Dict[str, Any]:
    session = build_session()
    url = monthly_archive_url(
        symbol=symbol,
        interval=interval,
        year=year,
        month=month,
        market=market,
        base_url=base_url,
    )
    filename = monthly_archive_name(symbol, interval, year, month)
    archive_path = output_dir / filename
    record: Dict[str, Any] = {
        "year": year,
        "month": month,
        "filename": filename,
        "source_url": url,
        "status": "unknown",
        "checksum_verified": False,
    }

    try:
        if archive_path.exists() and not overwrite:
            record["downloaded"] = False
        else:
            response = session.get(url, stream=True, timeout=120)
            if response.status_code == 404:
                record["status"] = "missing_at_source"
                return record
            response.raise_for_status()
            temporary = archive_path.with_suffix(archive_path.suffix + ".part")
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        handle.write(chunk)
            temporary.replace(archive_path)
            record["downloaded"] = True

        record["bytes"] = archive_path.stat().st_size
        record["zip_valid"] = verify_zip_integrity(archive_path)
        record["status"] = "downloaded"

        if verify_checksum:
            checksum_path = archive_path.with_name(filename + ".CHECKSUM")
            checksum_source = download_checksum(
                session,
                url + ".CHECKSUM",
                checksum_path,
                overwrite=overwrite,
            )
            if checksum_source is None:
                record["checksum_status"] = "checksum_not_available"
            else:
                expected = read_checksum(checksum_source)
                actual = sha256_file(archive_path)
                record["sha256"] = actual
                record["checksum_expected"] = expected
                record["checksum_verified"] = expected == actual
                record["checksum_status"] = "verified" if expected == actual else "mismatch"
                if expected != actual:
                    record["status"] = "checksum_mismatch"
        return record
    except Exception as exc:  # noqa: BLE001 - manifest must record failures
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    config = load_config()
    data = config["data"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default=data["symbol"])
    parser.add_argument("--interval", default=data["interval"])
    parser.add_argument(
        "--market",
        default=data["market"],
        choices=["spot", "futures", "futures-um", "futures-cm"],
    )
    parser.add_argument("--start", default=str(data["start"]))
    parser.add_argument("--end", default=str(data["end"]))
    parser.add_argument("--output-dir", default=data["raw_dir"])
    parser.add_argument("--base-url", default=data.get("source_base_url", "https://data.binance.vision"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-checksum", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    months = iter_months(args.start, args.end)
    print(f"Downloading {len(months)} monthly archive(s) to {output_dir}")

    records = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(
                process_month,
                args.symbol,
                args.interval,
                args.market,
                args.base_url,
                output_dir,
                year,
                month,
                args.overwrite,
                not args.skip_checksum,
            ): (year, month)
            for year, month in months
        }
        for future in as_completed(futures):
            year, month = futures[future]
            record = future.result()
            records.append(record)
            print(
                f"{year}-{month:02d}: {record['status']}"
                + (f" (checksum {record.get('checksum_status')})" if record.get("checksum_status") else "")
            )

    records.sort(key=lambda item: (item["year"], item["month"]))
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "symbol": args.symbol,
        "market": args.market,
        "interval": args.interval,
        "start": args.start,
        "end": args.end,
        "source_base_url": args.base_url,
        "files": records,
        "summary": {
            "requested": len(records),
            "downloaded": sum(1 for item in records if item["status"] == "downloaded"),
            "missing": sum(1 for item in records if item["status"] == "missing_at_source"),
            "errors": sum(1 for item in records if item["status"] == "error"),
            "checksum_mismatch": sum(
                1 for item in records if item.get("status") == "checksum_mismatch"
            ),
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest["summary"], indent=2))
    print(f"Manifest written to {manifest_path}")
    if manifest["summary"]["errors"] or manifest["summary"]["checksum_mismatch"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
