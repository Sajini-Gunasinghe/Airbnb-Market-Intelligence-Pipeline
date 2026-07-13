

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from dedup import duplicate_summary
from ingest import ingest_city
from profiling import profile_dataframe, profile_to_markdown
from validate import outlier_summary, validate_against_rules
from clean import clean_listings, clean_calendar
from enrich import build_master_table
from model import build_data_warehouse

import pipeline_metadata as meta
from retry_utils import with_retry

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("pipeline")

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "config.yaml"
REPORTS_DIR = ROOT / "reports"

RAW_FILES = [("listings.csv", "listings"), ("calendar.csv", "calendar"), ("reviews.csv", "reviews")]


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _read_csv_safely(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        logger.warning(f"Expected file not found: {path}")
        return None
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception as e:
        logger.error(f"Failed to read {path}: {e}")
        return None


# --- Phase 3.5: retry wrappers for transient failures -----------------------

@with_retry(max_attempts=3, initial_backoff=2.0, backoff_multiplier=2.0,
            exceptions=(ConnectionError, TimeoutError, OSError))
def _ingest_with_retry(city: str, force: bool):
    """Network calls are the most likely transient failure point in the whole
    pipeline (flaky wifi, Inside Airbnb rate limiting, DNS blips) -- retry
    with exponential backoff before giving up."""
    ingest_city(city, force=force)


@with_retry(max_attempts=3, initial_backoff=1.0, backoff_multiplier=2.0,
            exceptions=(PermissionError, OSError))
def _write_csv_with_retry(df: pd.DataFrame, path: Path):
    """On Windows specifically, antivirus/OneDrive/Explorer preview handlers
    can transiently lock a file mid-write, producing a PermissionError that
    resolves itself a second later -- worth a couple of retries rather than
    failing the whole pipeline run."""
    df.to_csv(path, index=False)


def _generate_report(tables: dict, city: str, config: dict, stage: str) -> dict:
    """Helper function to generate the profiler report for either raw or cleaned data.
    Returns the report dict so callers can also feed validation counts into the
    metadata layer without re-running profiling/validation a second time."""
    report = {
        "city": city,
        "stage": stage,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tables_profiled": list(tables.keys()),
        "profiles": {},
        "duplicates": {},
        "validation": {},
        "outliers": {},
    }

    md_sections = [f"# {stage.upper()} Data Quality Report — {city.title()}", "", f"_Generated: {report['generated_at']}_", ""]

    for key, df in tables.items():
        # 1. Profiling
        profile = profile_dataframe(df, key)
        report["profiles"][key] = profile
        md_sections.append(profile_to_markdown(profile))

        # 2. Duplicates
        if key == "listings":
            dup = duplicate_summary(df)
            report["duplicates"][key] = dup
            md_sections.append(
                f"**Duplicates in `{key}`**: {dup['exact_id_duplicates']} exact-id, "
                f"{dup['composite_key_duplicates']} composite-key, "
                f"{dup['fuzzy_duplicate_pairs']} fuzzy-matched pairs.\n"
            )

        # 3. Validation against domain rules
        rules = config.get("validation_rules", {}).get(key, {})
        if rules:
            val = validate_against_rules(df, rules)
            report["validation"][key] = val
            violated = {f: v["n_violations"] for f, v in val.items() if v.get("n_violations", 0) > 0}
            md_sections.append(f"**Validation violations in `{key}`**: {violated or 'none'}\n")

        # 4. Outliers
        outlier_fields = config.get("outlier_detection", {}).get("fields", {}).get(key, [])
        if outlier_fields:
            method = config["outlier_detection"]["method"]
            out = outlier_summary(
                df,
                outlier_fields,
                method=method,
                iqr_multiplier=config["outlier_detection"]["iqr_multiplier"],
                zscore_threshold=config["outlier_detection"]["zscore_threshold"],
            )
            report["outliers"][key] = out
            outlier_counts = {f: v.get("n_outliers", "n/a") for f, v in out.items()}
            md_sections.append(f"**Outlier counts in `{key}`** ({method}): {outlier_counts}\n")

    REPORTS_DIR.mkdir(exist_ok=True)
    json_path = REPORTS_DIR / f"{city}_data_quality_report_{stage}.json"
    md_path = REPORTS_DIR / f"{city}_data_quality_report_{stage}.md"

    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    with open(md_path, "w", encoding='utf-8') as f:
        f.write("\n".join(md_sections))

    logger.info(f"Successfully generated {stage.upper()} report: {md_path}")
    return report


def _validation_counts_for(report: dict, key: str) -> dict:
    """Pulls duplicate/violation/outlier counts for one table out of a report
    dict produced by _generate_report, for logging into the metadata layer."""
    dup = report.get("duplicates", {}).get(key, {})
    val = report.get("validation", {}).get(key, {})
    out = report.get("outliers", {}).get(key, {})

    n_violations = sum(v.get("n_violations", 0) for v in val.values()) if val else 0
    n_outliers = sum(v.get("n_outliers", 0) for v in out.values() if isinstance(v.get("n_outliers"), (int, float))) if out else 0

    return {
        "n_duplicate_exact": dup.get("exact_id_duplicates", 0),
        "n_duplicate_composite": dup.get("composite_key_duplicates", 0),
        "n_validation_violations": n_violations,
        "n_outliers": n_outliers,
    }


def run(city: str, skip_download: bool = False, force_download: bool = False,
        incremental: bool = True) -> dict:
    """
    Runs the full pipeline for one city.

    incremental: if True (default), raw source files are hashed and compared
        against the hash recorded for the last *successful* run of this city.
        - If NONE of listings/calendar/reviews changed, and a master enriched
          table already exists on disk, cleaning/enrichment/reporting are
          skipped entirely and the existing master table is reused.
        - If only SOME sources changed, only those tables are re-cleaned;
          unchanged tables' existing clean CSVs are reused. Enrichment still
          re-runs in this case, since build_master_table joins across all
          three tables -- a change in reviews.csv, for example, changes the
          review-summary columns joined onto every listing.
        Pass incremental=False to force a full reprocess regardless of hashes
        (equivalent to a "backfill" / full-refresh run).
    """
    meta.init_metadata_db()
    run_id = meta.start_pipeline_run(city, mode="incremental" if incremental else "full")

    try:
        config = load_config()

        # --- INGEST (Phase 3.1, with retry) ---
        if not skip_download:
            try:
                _ingest_with_retry(city, force_download)
            except Exception as e:
                logger.error(f"Ingestion failed after retries for '{city}': {e}")
                meta.finish_pipeline_run(run_id, status="failed", error_message=f"ingestion: {e}")
                raise

        city_dir = ROOT / "data" / "raw" / city
        raw_tables: dict[str, pd.DataFrame] = {}
        raw_file_hashes: dict[str, str | None] = {}
        source_changed: dict[str, bool] = {}

        for filename, key in RAW_FILES:
            path = city_dir / filename
            file_hash = meta.compute_file_hash(path)
            raw_file_hashes[key] = file_hash

            df = _read_csv_safely(path)
            if df is not None:
                # Pre-clean just the raw prices so the raw validation math doesn't crash Python
                if 'price' in df.columns:
                    df['price'] = df['price'].astype(str).str.replace(r'[$\s,]', '', regex=True)
                    df['price'] = pd.to_numeric(df['price'], errors='coerce')
                raw_tables[key] = df

            last_hash = meta.get_last_successful_hash(city, filename)
            changed = (not incremental) or (file_hash != last_hash)
            source_changed[key] = changed

            meta.record_ingestion(
                run_id, city, filename, file_hash,
                file_size_bytes=path.stat().st_size if path.exists() else None,
                row_count=int(len(df)) if df is not None else None,
                status="success" if df is not None else "failed",
                error_message=None if df is not None else "file missing or unreadable",
            )
            logger.info(
                f"[{key}] hash={(file_hash[:10] + '...') if file_hash else 'N/A'} "
                f"changed_since_last_run={changed}"
            )

        if not raw_tables:
            err = f"No data files could be read for '{city}'."
            meta.finish_pipeline_run(run_id, status="failed", error_message=err)
            raise RuntimeError(err)

        # STEP 1: Generate the RAW baseline report (cheap; run every time for auditability)
        logger.info("--- GENERATING RAW DATA BASELINE REPORT ---")
        raw_report = _generate_report(raw_tables, city, config, stage="raw")
        for key, df in raw_tables.items():
            counts = _validation_counts_for(raw_report, key)
            meta.record_validation(run_id, city, stage="raw", table_name=key, n_rows=len(df), **counts)

        interim_dir = ROOT / "data" / "interim" / city
        interim_dir.mkdir(parents=True, exist_ok=True)
        processed_dir = ROOT / "data" / "processed" / city
        processed_dir.mkdir(parents=True, exist_ok=True)
        master_path = processed_dir / f"{city}_master_enriched.csv"

        any_source_changed = any(source_changed.values())

# ---- INCREMENTAL FAST PATH ----
        if incremental and not any_source_changed and master_path.exists():
            logger.info(
                f"No changes detected in any raw source for '{city}' since last successful "
                f"run -- skipping clean/enrich stages. Use incremental=False / --full to force a rebuild."
            )
            master_df = pd.read_csv(master_path, low_memory=False)
            meta.record_processing(
                run_id, city, stage="enrich", table_name="master_enriched",
                input_hash=None, output_row_count=len(master_df), output_col_count=master_df.shape[1],
                started_at=datetime.now(timezone.utc).isoformat(), duration_seconds=0.0,
                status="skipped_unchanged",
            )
            
            # ---> ADD THESE TWO LINES <---
            logger.info("--- EXECUTING PHASE 3.4: VERIFYING DATA WAREHOUSE ---")
            build_data_warehouse(city)
            
            meta.finish_pipeline_run(run_id, status="success")
            logger.info("PIPELINE EXECUTION COMPLETE (incremental no-op)! 🎉")
            return {"status": "success", "incremental_skip": True}
       
        # STEP 2: Phase 3.2 Cleaning -- per-table incremental skip
        logger.info("--- EXECUTING PHASE 3.2: DATA CLEANING & STANDARDIZATION ---")
        clean_tables: dict[str, pd.DataFrame] = {}

        for key, df in raw_tables.items():
            clean_path = interim_dir / f"{key}_clean.csv"
            reuse_existing = incremental and not source_changed[key] and clean_path.exists()
            stage_start = datetime.now(timezone.utc)

            if reuse_existing:
                logger.info(f"[{key}] unchanged since last run -- reusing existing clean file.")
                df_clean = pd.read_csv(clean_path, low_memory=False)
                status, error_message = "skipped_unchanged", None
            else:
                try:
                    if key == "listings":
                        df_clean = clean_listings(df.copy())
                    elif key == "calendar":
                        df_clean = clean_calendar(df.copy())
                    else:
                        df_clean = df.copy()  # Reviews stay raw for now
                    _write_csv_with_retry(df_clean, clean_path)
                    logger.info(f"Saved clean {key} to {clean_path}")
                    status, error_message = "success", None
                except Exception as e:
                    logger.error(f"Cleaning stage failed for '{key}': {e}")
                    meta.record_processing(
                        run_id, city, stage=f"clean_{key}", table_name=key,
                        input_hash=raw_file_hashes.get(key), output_row_count=None, output_col_count=None,
                        started_at=stage_start.isoformat(),
                        duration_seconds=(datetime.now(timezone.utc) - stage_start).total_seconds(),
                        status="failed", error_message=str(e),
                    )
                    meta.finish_pipeline_run(run_id, status="failed", error_message=f"clean_{key}: {e}")
                    raise

            meta.record_processing(
                run_id, city, stage=f"clean_{key}", table_name=key,
                input_hash=raw_file_hashes.get(key), output_row_count=len(df_clean), output_col_count=df_clean.shape[1],
                started_at=stage_start.isoformat(),
                duration_seconds=(datetime.now(timezone.utc) - stage_start).total_seconds(),
                status=status, error_message=error_message,
            )
            clean_tables[key] = df_clean

        # STEP 3: Phase 3.3 Enrichment
        logger.info("--- EXECUTING PHASE 3.3: DATA ENRICHMENT & JOINING ---")

        if "listings" not in clean_tables or "calendar" not in clean_tables:
            msg = (
                f"Cannot run enrichment -- missing required table(s). "
                f"Have: {list(clean_tables.keys())}, need: listings, calendar."
            )
            logger.error(msg)
            meta.finish_pipeline_run(run_id, status="partial_success", error_message=msg)
            logger.info("PIPELINE EXECUTION COMPLETE (enrichment skipped)! 🎉")
            return {"status": "partial_success", "enrichment_skipped": True}

        logger.info(f"listings_clean columns: {clean_tables['listings'].columns.tolist()}")
        logger.info(f"calendar_clean columns: {clean_tables['calendar'].columns.tolist()}")

        enrich_start = datetime.now(timezone.utc)
        try:
            master_df = build_master_table(
                listings_clean=clean_tables["listings"],
                calendar_clean=clean_tables["calendar"],
                reviews_clean=clean_tables.get("reviews", pd.DataFrame()),
            )
            _write_csv_with_retry(master_df, master_path)
            logger.info(f"Saved Final Enriched Master Table to {master_path}")
        except Exception as e:
            logger.error(f"Enrichment stage failed: {e}")
            meta.record_processing(
                run_id, city, stage="enrich", table_name="master_enriched",
                input_hash=None, output_row_count=None, output_col_count=None,
                started_at=enrich_start.isoformat(),
                duration_seconds=(datetime.now(timezone.utc) - enrich_start).total_seconds(),
                status="failed", error_message=str(e),
            )
            meta.finish_pipeline_run(run_id, status="failed", error_message=f"enrich: {e}")
            raise

        meta.record_processing(
            run_id, city, stage="enrich", table_name="master_enriched",
            input_hash=None, output_row_count=len(master_df), output_col_count=master_df.shape[1],
            started_at=enrich_start.isoformat(),
            duration_seconds=(datetime.now(timezone.utc) - enrich_start).total_seconds(),
            status="success",
        )

        # STEP 4: Generate the ENRICHED post-scrubbing report
        # NOTE: keyed as "listings" (not "master_enriched") so it reuses the
        # existing validation_rules / outlier_detection.fields config already
        # defined for listings -- master_df IS the listings table, just enriched
        # with extra columns. Keying it differently would silently skip
        # validation/outlier/duplicate checks on the final table.
        # STEP 4: Generate the ENRICHED post-scrubbing report
        logger.info("--- GENERATING ENRICHED DATA REPORT ---")
        enriched_report = _generate_report({"listings": master_df}, city, config, stage="enriched")
        counts = _validation_counts_for(enriched_report, "listings")
        meta.record_validation(run_id, city, stage="enriched", table_name="listings",
                                n_rows=len(master_df), **counts)

        # ---> ADD THIS BLOCK <---
        logger.info("--- EXECUTING PHASE 3.4: BUILDING DATA WAREHOUSE ---")
        try:
            build_data_warehouse(city)
        except Exception as e:
            logger.error(f"Failed to build data warehouse for '{city}': {e}")
            meta.finish_pipeline_run(run_id, status="failed", error_message=f"model: {e}")
            raise
        # ------------------------

        meta.finish_pipeline_run(run_id, status="success")
        logger.info("PIPELINE EXECUTION COMPLETE! 🎉")
        return {"status": "success"}

    except Exception as e:
        try:
            meta.finish_pipeline_run(run_id, status="failed", error_message=str(e))
        except Exception:
            pass
        raise


def run_all_cities(config: dict, skip_download: bool = False, force_download: bool = False,
                    incremental: bool = True) -> dict:
    """Batch entry point: iterate every city listed under config['cities'].
    One city's failure does NOT abort the batch -- each city is isolated in
    its own try/except so a bad scrape for one city doesn't block the rest."""
    cities = config.get("cities", [])
    if not cities:
        raise RuntimeError("No 'cities' list found in config.yaml -- add one to use --all-cities.")

    results = {}
    for city in cities:
        logger.info(f"=== Starting pipeline for '{city}' ===")
        try:
            results[city] = run(city, skip_download=skip_download,
                                 force_download=force_download, incremental=incremental)
        except Exception as e:
            logger.error(f"Pipeline FAILED for '{city}': {e}")
            results[city] = {"status": "failed", "error": str(e)}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the data ingestion, profiling, and cleaning pipeline.")
    parser.add_argument("city", nargs="?", help="City key as defined in config/config.yaml")
    parser.add_argument("--skip-download", action="store_true", help="Reuse files already in data/raw/{city}/")
    parser.add_argument("--force", action="store_true", help="Force re-download even if files exist")
    parser.add_argument("--full", action="store_true",
                         help="Force a full reprocess of clean/enrich stages, ignoring incremental hash checks")
    parser.add_argument("--all-cities", action="store_true",
                         help="Run every city listed under config.yaml's 'cities' key")
    args = parser.parse_args()

    if args.all_cities:
        cfg = load_config()
        summary = run_all_cities(cfg, skip_download=args.skip_download,
                                  force_download=args.force, incremental=not args.full)
        logger.info(f"Batch run summary: {json.dumps(summary, indent=2)}")
    else:
        if not args.city:
            parser.error("city is required unless --all-cities is passed")
        run(args.city, skip_download=args.skip_download,
            force_download=args.force, incremental=not args.full)
