"""Download the official historical retail fuel prices from Secretaría de Energía.

The source reports station-level price changes for gasoline, diesel, and CNG.
The historical CSV is large, so it is streamed to disk and kept out of Git.
"""

from pathlib import Path
import time

import requests

from src.config import RAW_RETAIL_FUEL_PRICES_PATH
from src.utils.helpers import setup_logger

logger = setup_logger("fetch_retail_fuel_prices")

HISTORICAL_PRICES_URL = (
    "https://datos.energia.gob.ar/dataset/"
    "1c181390-5045-475e-94dc-410429be4b17/resource/"
    "f8dda0d5-2a9f-4d34-b79b-4e63de3995df/download/precios-historicos.csv"
)


def fetch_retail_fuel_prices(
    output_path: Path = RAW_RETAIL_FUEL_PRICES_PATH,
    attempts: int = 3,
) -> Path:
    """Stream the historical prices CSV to `output_path`, retrying transient failures."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_suffix(output_path.suffix + ".part")
    last_error = None

    for attempt in range(1, attempts + 1):
        downloaded = 0
        try:
            logger.info(
                f"Downloading historical retail fuel prices "
                f"(attempt {attempt}/{attempts})..."
            )
            with requests.get(
                HISTORICAL_PRICES_URL,
                stream=True,
                timeout=(20, 180),
            ) as response:
                response.raise_for_status()
                expected_size = int(response.headers.get("Content-Length", 0))

                with partial_path.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        output.write(chunk)
                        downloaded += len(chunk)
                        if downloaded and downloaded % (128 * 1024 * 1024) < len(chunk):
                            logger.info(f"Downloaded {downloaded / 1024**2:.0f} MiB...")

            if expected_size and downloaded != expected_size:
                raise IOError(
                    f"Incomplete download: received {downloaded} bytes, "
                    f"expected {expected_size}."
                )

            partial_path.replace(output_path)
            logger.info(
                f"Saved historical retail prices ({downloaded / 1024**2:.1f} MiB) "
                f"to: {output_path}"
            )
            return output_path
        except (requests.RequestException, OSError) as error:
            last_error = error
            partial_path.unlink(missing_ok=True)
            logger.warning(f"Attempt {attempt}/{attempts} failed: {error}")
            if attempt < attempts:
                time.sleep(attempt * 2)

    raise ConnectionError(
        f"Could not download {HISTORICAL_PRICES_URL} after {attempts} attempts. "
        "Retry later or download the historical CSV manually."
    ) from last_error


if __name__ == "__main__":
    fetch_retail_fuel_prices()
