"""Fetch the complete macroeconomic values dump and metadata from datos.gob.ar."""

from pathlib import Path
from typing import List, Optional
from io import BytesIO
from zipfile import ZipFile
import pandas as pd
import requests
import urllib3

from src.config import RAW_DATA_DIR, RAW_MACRO_METADATA_PATH
from src.utils.helpers import setup_logger

logger = setup_logger("fetch_raw_macro")

# verify=False works around intermittent TLS/Cloudflare issues on apis.datos.gob.ar;
# silence the resulting urllib3 warning.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

VALUES_ZIP_URL = "https://apis.datos.gob.ar/series/api/dump/series-tiempo-valores-csv.zip"
METADATA_URL = "https://apis.datos.gob.ar/series/api/dump/series-tiempo-metadatos.csv"


def _download(url: str, attempts: int = 3, timeout: int = 180) -> bytes:
    """Download bytes with retries -- apis.datos.gob.ar sits behind Cloudflare and
    occasionally drops connections or times out; a retry usually succeeds."""
    last_err: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            logger.info(f"Downloading {url} (attempt {attempt}/{attempts})...")
            resp = requests.get(url, timeout=timeout, verify=False)
            resp.raise_for_status()
            return resp.content
        except requests.RequestException as err:
            last_err = err
            logger.warning(f"Attempt {attempt}/{attempts} failed for {url}: {err}")
    raise ConnectionError(
        f"Could not download {url} after {attempts} attempts. "
        "apis.datos.gob.ar (Cloudflare) fails intermittently -- retry later "
        "or download the file manually."
    ) from last_err


def fetch_macro_metadata(output_path: Optional[Path] = None) -> Path:
    """Download the series-level metadata catalog (title, description, source, units)."""
    out = output_path or RAW_MACRO_METADATA_PATH
    content = _download(METADATA_URL)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(content)
    logger.info(f"Saved macro series metadata ({len(content) / 1024:.0f} KB) to: {out}")
    return out


def fetch_macro_values(output_dir: Optional[Path] = None) -> List[Path]:
    """Download all observations and split the raw dump into two CSV files."""
    out_dir = output_dir or RAW_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_bytes = _download(VALUES_ZIP_URL)
    with ZipFile(BytesIO(zip_bytes)) as zf:
        csv_members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError("The downloaded ZIP does not contain any CSV file.")
        out_paths = [out_dir / "serie-mensual-1.csv", out_dir / "serie-mensual-2.csv"]
        rows_written = [0, 0]
        chunk_index = 0
        for member in csv_members:
            with zf.open(member) as stream:
                for chunk in pd.read_csv(stream, chunksize=500_000, low_memory=False):
                    part_index = min(chunk_index, 1)
                    chunk.to_csv(
                        out_paths[part_index],
                        mode="w" if rows_written[part_index] == 0 else "a",
                        header=rows_written[part_index] == 0,
                        index=False,
                    )
                    rows_written[part_index] += len(chunk)
                    chunk_index += 1

    for path, row_count in zip(out_paths, rows_written):
        logger.info(
            f"Saved {row_count:,} raw macro observations "
            f"({path.stat().st_size / 1024 / 1024:.1f} MB) to: {path}"
        )
    return out_paths


def build_raw_macro_files(output_dir: Optional[Path] = None) -> None:
    """Fetch both the metadata catalog and the full values dump."""
    fetch_macro_metadata()
    fetch_macro_values(output_dir)


if __name__ == "__main__":
    try:
        build_raw_macro_files()
    except ConnectionError as err:
        logger.warning(f"Raw macro fetch failed: {err}")
