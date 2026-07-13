"""
Ingestion module.

Downloads Inside Airbnb files for a given city into data/raw/{city}/ and
keeps a small metadata record of when each file was fetched (used later
for the "metadata management layer" ).

"""

import gzip
import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("ingest")

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _download_with_retry(url: str, dest: Path, max_retries: int = 3, timeout: int = 60) -> bool:
    """
    Stream-download a URL to `dest`. Returns True on success.

    Note on bot-protection: Inside Airbnb's file host sits behind Cloudflare,
    which actively blocks scripted requests (JS challenges, TLS fingerprinting,
    IP reputation) regardless of headers sent. This function does NOT attempt
    to evade that -- it retries transient network errors only, and treats a
    403/429 as a signal to fall back to manual staging (see ingest_city()),
    not as something to retry around.
    """
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Downloading {url} (attempt {attempt}/{max_retries})")
            with requests.get(url, stream=True, timeout=timeout) as resp:
                if resp.status_code in (403, 429):
                    logger.warning(
                        f"Got HTTP {resp.status_code} from {url} -- likely bot-protection "
                        f"(Cloudflare) rather than a transient error. Not retrying; "
                        f"falling back to manual staging."
                    )
                    return False
                resp.raise_for_status()
                with open(dest, "wb") as f:
                    shutil.copyfileobj(resp.raw, f)
            return True
        except requests.exceptions.RequestException as e:
            wait = 2 ** attempt
            logger.warning(f"Download failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    logger.error(f"Giving up on {url} after {max_retries} attempts")
    return False


def _check_manual_staging(city_dir: Path, file_name: str) -> Path | None:
    """
    Fallback path for sources that block scripted downloads.

    Looks for a manually-downloaded file in data/raw/{city}/manual_staging/
    and, if found, moves it into place. This keeps the pipeline "repeatable"
    in the sense that matters: once a file is staged (by hand, once), every
    subsequent run of the pipeline picks it up automatically, extracts it,
    profiles it, and reports on it with zero manual steps beyond that one
    download -- the same as an SFTP drop or partner export would work in a
    real production pipeline.
    """
    staging_dir = city_dir / "manual_staging"
    candidate = staging_dir / file_name
    if candidate.exists():
        dest = city_dir / file_name
        shutil.move(str(candidate), str(dest))
        logger.info(f"Picked up manually-staged file: {candidate} -> {dest}")
        return dest
    return None


def _extract_if_gzip(path: Path) -> Path:
    """If `path` is a .gz file, decompress it next to itself (keeps the .gz too)."""
    if path.suffix != ".gz":
        return path
    out_path = path.with_suffix("")  # strip .gz
    with gzip.open(path, "rb") as f_in, open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    return out_path


def ingest_city(city: str, force: bool = False) -> dict:
    """
    Downloads and extracts all configured files for `city`.
    Returns a metadata dict describing what was ingested (also written to
    data/raw/{city}/_ingestion_metadata.json for lineage/audit purposes).
    """
    config = load_config()
    if city not in config["cities"]:
        raise ValueError(f"City '{city}' not found in config.yaml. Add it under `cities:` first.")

    city_dir = RAW_DIR / city
    city_dir.mkdir(parents=True, exist_ok=True)
    (city_dir / "manual_staging").mkdir(exist_ok=True)

    sources = config["cities"][city]
    metadata = {"city": city, "ingested_at": datetime.now(timezone.utc).isoformat(), "files": {}}

    for file_key, url in sources.items():
        file_name = url.rstrip("/").split("/")[-1]
        raw_path = city_dir / file_name

        source_method = None

        if raw_path.exists() and not force:
            logger.info(f"{file_name} already present, skipping download (use force=True to refetch)")
            success = True
            source_method = "cached"
        else:
            success = _download_with_retry(url, raw_path)
            source_method = "automated_download"

            if not success:
                staged = _check_manual_staging(city_dir, file_name)
                if staged:
                    success = True
                    source_method = "manual_staging"
                else:
                    logger.error(
                        f"Automated download blocked for {file_name} and no staged file found. "
                        f"Download it manually from the Inside Airbnb website and place it at: "
                        f"{city_dir / 'manual_staging' / file_name}"
                    )

        extracted_path = None
        if success and raw_path.exists():
            try:
                extracted_path = _extract_if_gzip(raw_path)
            except Exception as e:
                logger.error(f"Failed to extract {raw_path}: {e}")
                success = False

        metadata["files"][file_key] = {
            "source_url": url,
            "source_method": source_method,
            "raw_path": str(raw_path),
            "extracted_path": str(extracted_path) if extracted_path else None,
            "download_success": success,
            "size_bytes": raw_path.stat().st_size if raw_path.exists() else None,
        }

    meta_path = city_dir / "_ingestion_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Ingestion metadata written to {meta_path}")

    return metadata


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest an Inside Airbnb city dataset.")
    parser.add_argument("city", help="City key as defined in config/config.yaml")
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist")
    args = parser.parse_args()

    result = ingest_city(args.city, force=args.force)
    print(json.dumps(result, indent=2))
