"""Fetch the raw hydrocarbons panel (production, sales, internal prices) from data.economia.gob.ar.

Source: https://www.economia.gob.ar/catalogo-sspmi/nuevo_dataset/hidrocarburos.csv
(Secretaría de Energía, published via the Ministerio de Economía open-data catalog).

Note: the download redirects to www.mecon.gob.ar, whose TLS certificate chain is
occasionally rejected by strict verifiers, and requests to *.gob.ar can fail
intermittently behind Cloudflare. `verify=False` and a small retry loop are used
to work around both; re-run the script if it fails.
"""

from pathlib import Path
from typing import Optional
import requests
import urllib3

from src.config import RAW_HIDROCARBUROS_PATH
from src.utils.helpers import setup_logger

logger = setup_logger("fetch_raw_hidrocarburos")

# verify=False is required for this endpoint (known cert chain issue on the
# www.mecon.gob.ar redirect target); silence the resulting urllib3 warning.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HIDROCARBUROS_URL = "https://www.economia.gob.ar/catalogo-sspmi/nuevo_dataset/hidrocarburos.csv"


def fetch_raw_hidrocarburos(output_path: Optional[Path] = None, attempts: int = 3) -> Path:
    """Download the raw hydrocarbons CSV, retrying on the flaky gob.ar/Cloudflare endpoint."""
    out = output_path or RAW_HIDROCARBUROS_PATH
    last_err: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        try:
            logger.info(f"Downloading hidrocarburos.csv (attempt {attempt}/{attempts})...")
            resp = requests.get(HIDROCARBUROS_URL, timeout=60, verify=False)
            resp.raise_for_status()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(resp.content)
            logger.info(f"Saved raw hydrocarbons panel ({len(resp.content) / 1024:.0f} KB) to: {out}")
            return out
        except requests.RequestException as err:
            last_err = err
            logger.warning(f"Attempt {attempt}/{attempts} failed: {err}")

    raise ConnectionError(
        f"Could not download {HIDROCARBUROS_URL} after {attempts} attempts. "
        "gob.ar endpoints behind Cloudflare fail intermittently -- retry later "
        "or download the file manually into data/raw/hidrocarburos.csv."
    ) from last_err


if __name__ == "__main__":
    try:
        fetch_raw_hidrocarburos()
    except ConnectionError as err:
        logger.warning(f"Raw hidrocarburos fetch failed: {err}")
