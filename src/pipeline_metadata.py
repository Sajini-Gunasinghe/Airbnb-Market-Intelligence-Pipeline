"""
Metadata Management Layer 

Tracks, in a lightweight SQLite database (deliberately kept separate from the
DuckDB analytical warehouse in model.py -- this is *operational* metadata
about the pipeline itself, not analytical data, and a separate file avoids
any lock contention with model.py's DuckDB connection), three things for
every pipeline run:

1. INGESTION metadata  -- when was each raw source file pulled, what was its
   content hash, how many rows did it have, did it succeed.
2. PROCESSING metadata -- when did each transformation stage run (clean per
   table, enrich), how long did it take, did it succeed, skip, or fail, and
   what shape (rows/cols) came out.
3. VALIDATION metadata -- what did profiling/duplicate/validation/outlier
   checks find for each table at each stage (raw vs. enriched).

This is what lets the incremental logic in pipeline.py answer "has anything
actually changed since last time?" without re-reading and re-diffing full
CSVs on every single run, and gives a queryable audit trail of every run.
"""

import hashlib
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger("pipeline_metadata")

ROOT = Path(__file__).resolve().parent.parent
METADATA_DB_PATH = ROOT / "data" / "metadata" / "pipeline_metadata.db"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection():
    METADATA_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(METADATA_DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")  # allow concurrent readers while a run writes
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_metadata_db():
    with get_connection() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            city TEXT NOT NULL,
            mode TEXT NOT NULL,                       -- 'full' | 'incremental'
            started_at TEXT NOT NULL,
            completed_at TEXT,
            status TEXT NOT NULL DEFAULT 'running',    -- running|success|partial_success|failed
            error_message TEXT
        );

        CREATE TABLE IF NOT EXISTS ingestion_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            city TEXT NOT NULL,
            source_file TEXT NOT NULL,
            file_hash TEXT,
            file_size_bytes INTEGER,
            row_count INTEGER,
            ingested_at TEXT NOT NULL,
            status TEXT NOT NULL,                      -- success | failed
            error_message TEXT,
            FOREIGN KEY(run_id) REFERENCES pipeline_runs(run_id)
        );

        CREATE TABLE IF NOT EXISTS processing_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            city TEXT NOT NULL,
            stage TEXT NOT NULL,                       -- clean_listings|clean_calendar|clean_reviews|enrich
            table_name TEXT NOT NULL,
            input_hash TEXT,
            output_row_count INTEGER,
            output_col_count INTEGER,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            duration_seconds REAL,
            status TEXT NOT NULL,                      -- success | skipped_unchanged | failed
            error_message TEXT,
            FOREIGN KEY(run_id) REFERENCES pipeline_runs(run_id)
        );

        CREATE TABLE IF NOT EXISTS validation_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            city TEXT NOT NULL,
            stage TEXT NOT NULL,                       -- raw | enriched
            table_name TEXT NOT NULL,
            n_rows INTEGER,
            n_duplicate_exact INTEGER,
            n_duplicate_composite INTEGER,
            n_validation_violations INTEGER,
            n_outliers INTEGER,
            validated_at TEXT NOT NULL,
            FOREIGN KEY(run_id) REFERENCES pipeline_runs(run_id)
        );

        CREATE INDEX IF NOT EXISTS idx_ingestion_city_file ON ingestion_log(city, source_file);
        CREATE INDEX IF NOT EXISTS idx_processing_city_stage ON processing_log(city, stage, table_name);
        CREATE INDEX IF NOT EXISTS idx_validation_city_stage ON validation_log(city, stage, table_name);
        """)
    logger.info(f"Metadata DB ready at {METADATA_DB_PATH}")


def compute_file_hash(path: Path, chunk_size: int = 8192) -> Optional[str]:
    """SHA-256 of file contents -- the change-detection signal for incremental runs."""
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


# --- pipeline_runs -------------------------------------------------------

def start_pipeline_run(city: str, mode: str) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO pipeline_runs (city, mode, started_at, status) VALUES (?, ?, ?, 'running')",
            (city, mode, _now()),
        )
        return cur.lastrowid


def finish_pipeline_run(run_id: int, status: str, error_message: str = None):
    with get_connection() as conn:
        conn.execute(
            "UPDATE pipeline_runs SET completed_at = ?, status = ?, error_message = ? WHERE run_id = ?",
            (_now(), status, error_message, run_id),
        )


def get_last_run_summary(city: str) -> Optional[dict]:
    with get_connection() as conn:
        row = conn.execute(
            """SELECT run_id, mode, started_at, completed_at, status, error_message
               FROM pipeline_runs WHERE city = ? ORDER BY started_at DESC LIMIT 1""",
            (city,),
        ).fetchone()
        if not row:
            return None
        keys = ["run_id", "mode", "started_at", "completed_at", "status", "error_message"]
        return dict(zip(keys, row))


# --- ingestion_log ---------------------------------------------------------

def record_ingestion(run_id: int, city: str, source_file: str, file_hash: Optional[str],
                      file_size_bytes: Optional[int], row_count: Optional[int],
                      status: str, error_message: str = None):
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO ingestion_log
               (run_id, city, source_file, file_hash, file_size_bytes, row_count,
                ingested_at, status, error_message)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, city, source_file, file_hash, file_size_bytes, row_count,
             _now(), status, error_message),
        )


def get_last_successful_hash(city: str, source_file: str) -> Optional[str]:
    """file_hash from the most recent successful ingestion of this source file
    for this city, or None if there's no prior successful run -- used to
    decide whether a raw file has actually changed since last time."""
    with get_connection() as conn:
        row = conn.execute(
            """SELECT file_hash FROM ingestion_log
               WHERE city = ? AND source_file = ? AND status = 'success'
               ORDER BY ingested_at DESC LIMIT 1""",
            (city, source_file),
        ).fetchone()
        return row[0] if row else None


# --- processing_log ------------------------------------------------------

def record_processing(run_id: int, city: str, stage: str, table_name: str,
                       input_hash: Optional[str], output_row_count: Optional[int],
                       output_col_count: Optional[int], started_at: str,
                       duration_seconds: float, status: str, error_message: str = None):
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO processing_log
               (run_id, city, stage, table_name, input_hash, output_row_count,
                output_col_count, started_at, completed_at, duration_seconds,
                status, error_message)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, city, stage, table_name, input_hash, output_row_count,
             output_col_count, started_at, _now(), duration_seconds, status, error_message),
        )


# --- validation_log ------------------------------------------------------

def record_validation(run_id: int, city: str, stage: str, table_name: str, n_rows: int,
                       n_duplicate_exact: int = 0, n_duplicate_composite: int = 0,
                       n_validation_violations: int = 0, n_outliers: int = 0):
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO validation_log
               (run_id, city, stage, table_name, n_rows, n_duplicate_exact,
                n_duplicate_composite, n_validation_violations, n_outliers, validated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, city, stage, table_name, n_rows, n_duplicate_exact,
             n_duplicate_composite, n_validation_violations, n_outliers, _now()),
        )
