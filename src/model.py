

import argparse
import duckdb
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("model")

ROOT = Path(__file__).resolve().parent.parent

def build_data_warehouse(city: str, db_path: Path = None):
    """Builds the DuckDB star schema for a single city. `city` must match the
    slug used by pipeline.py (i.e. a folder under data/processed/{city}/ and
    data/interim/{city}/ must already exist -- run pipeline.py for that city
    first). Each city gets its own warehouse file by default
    (data/{city}_warehouse.db) so multiple cities' star schemas don't
    overwrite each other; pass db_path explicitly to combine cities into one
    shared DuckDB file instead."""
    if db_path is None:
        db_path = ROOT / "data" / f"{city}_warehouse.db"

    logger.info(f"Initializing DuckDB Analytical Database for '{city}' at {db_path}...")
    conn = duckdb.connect(str(db_path))

    # Define paths
    master_csv = ROOT / "data" / "processed" / city / f"{city}_master_enriched.csv"
    calendar_csv = ROOT / "data" / "interim" / city / "calendar_clean.csv"
    reviews_csv = ROOT / "data" / "interim" / city / "reviews_clean.csv"

    for p in (master_csv, calendar_csv, reviews_csv):
        if not p.exists():
            raise FileNotFoundError(
                f"Required input not found: {p} -- run `python pipeline.py {city}` first."
            )

    # Load CSVs into temporary staging views
    conn.execute(f"CREATE OR REPLACE TEMP VIEW stg_master AS SELECT * FROM read_csv_auto('{master_csv}')")
    conn.execute(f"CREATE OR REPLACE TEMP VIEW stg_calendar AS SELECT * FROM read_csv_auto('{calendar_csv}')")
    conn.execute(f"CREATE OR REPLACE TEMP VIEW stg_reviews AS SELECT * FROM read_csv_auto('{reviews_csv}')")

    # --- 1. BUILD DIMENSIONS (Generating Surrogate Keys) ---
    logger.info("Building Dimension Tables...")
    
    conn.execute("""
        CREATE OR REPLACE TABLE dim_host AS 
        SELECT 
            ROW_NUMBER() OVER(ORDER BY host_id) AS host_key,
            host_id AS natural_host_id,
            host_name, 
            host_since, 
            host_tenure_years
        FROM (SELECT DISTINCT host_id, host_name, host_since, host_tenure_years FROM stg_master WHERE host_id IS NOT NULL)
    """)

    conn.execute("""
        CREATE OR REPLACE TABLE dim_neighbourhood AS 
        SELECT 
            ROW_NUMBER() OVER(ORDER BY neighbourhood_cleansed) AS neighbourhood_key,
            neighbourhood_cleansed AS natural_neighbourhood,
            city_standardized, 
            nbr_median_price, 
            nbr_listing_density, 
            nbr_avg_rating
        FROM (SELECT DISTINCT neighbourhood_cleansed, city_standardized, nbr_median_price, nbr_listing_density, nbr_avg_rating FROM stg_master WHERE neighbourhood_cleansed IS NOT NULL)
    """)

    conn.execute("""
        CREATE OR REPLACE TABLE dim_listing AS 
        SELECT 
            ROW_NUMBER() OVER(ORDER BY m.id) AS listing_key,
            m.id AS natural_listing_id,
            m.name, 
            m.property_type, 
            m.room_type, 
            m.bedrooms,
            h.host_key,
            n.neighbourhood_key
        FROM stg_master m
        LEFT JOIN dim_host h ON m.host_id = h.natural_host_id
        LEFT JOIN dim_neighbourhood n ON m.neighbourhood_cleansed = n.natural_neighbourhood
        WHERE m.id IS NOT NULL
    """)

    conn.execute("""
        CREATE OR REPLACE TABLE dim_date AS 
        SELECT 
            CAST(STRFTIME(range, '%Y%m%d') AS INTEGER) AS date_key,
            CAST(range AS DATE) AS actual_date,
            EXTRACT(year FROM range) AS year,
            EXTRACT(month FROM range) AS month,
            EXTRACT(dayofweek FROM range) AS day_of_week
        FROM range(DATE '2023-01-01', DATE '2026-12-31', INTERVAL 1 DAY)
    """)

    # --- 2. BUILD FACT TABLES ---
    logger.info("Building Fact Tables...")

    # Fact 1: Listing Snapshot (Enriched metrics)
    # NOTE: enrich.py renames "estimated_revenue" -> "estimated_revenue_calendar_based"
    # (and adds "estimated_revenue_platform") whenever the source listings.csv contains
    # Airbnb's own estimated_revenue_l365d field. Since that rename is conditional,
    # the column that ends up in the master CSV varies by run/city. Detect what's
    # actually present in stg_master instead of hard-coding a column name.
    master_cols = {row[0] for row in conn.execute("DESCRIBE stg_master").fetchall()}

    revenue_select_parts = []
    if "estimated_revenue_calendar_based" in master_cols:
        revenue_select_parts.append("m.estimated_revenue_calendar_based AS estimated_revenue_calendar_based")
    elif "estimated_revenue" in master_cols:
        # Older-format export where no platform figure was available, so
        # enrich.py never renamed the column.
        revenue_select_parts.append("m.estimated_revenue AS estimated_revenue_calendar_based")
    else:
        logger.warning("No calendar-based revenue column found in stg_master -- defaulting to NULL.")
        revenue_select_parts.append("CAST(NULL AS DOUBLE) AS estimated_revenue_calendar_based")

    if "estimated_revenue_platform" in master_cols:
        revenue_select_parts.append("m.estimated_revenue_platform AS estimated_revenue_platform")
    else:
        revenue_select_parts.append("CAST(NULL AS DOUBLE) AS estimated_revenue_platform")

    revenue_select_sql = ",\n            ".join(revenue_select_parts)

    conn.execute(f"""
        CREATE OR REPLACE TABLE fact_listing_snapshot AS 
        SELECT 
            l.listing_key,
            m.price,
            m.price_per_bedroom,
            m.occupancy_rate,
            {revenue_select_sql},
            m.review_frequency_per_year
        FROM stg_master m
        JOIN dim_listing l ON m.id = l.natural_listing_id
    """)

    # Fact 2: Calendar Days (Time-series)
    # We are bypassing the calendar's empty price column and forcing it to use the Master Listing Price.
    conn.execute("""
        CREATE OR REPLACE TABLE fact_calendar_day AS 
        SELECT 
            l.listing_key,
            CAST(STRFTIME(CAST(c.date AS DATE), '%Y%m%d') AS INTEGER) AS date_key,
            CAST(m.price AS FLOAT) AS price,
            CASE WHEN c.available IN ('f', 'false', '0', 'False') THEN 1 ELSE 0 END AS is_booked,
            CASE WHEN c.available IN ('f', 'false', '0', 'False') THEN CAST(m.price AS FLOAT) ELSE 0 END AS daily_revenue
        FROM stg_calendar c
        JOIN dim_listing l ON c.listing_id = l.natural_listing_id
        JOIN stg_master m ON c.listing_id = m.id 
        WHERE c.date IS NOT NULL
    """)

    # Fact 3: Review Transactions
    conn.execute("""
        CREATE OR REPLACE TABLE fact_review AS 
        SELECT 
            r.id AS natural_review_id,
            l.listing_key,
            CAST(STRFTIME(CAST(r.date AS DATE), '%Y%m%d') AS INTEGER) AS date_key,
            r.reviewer_id,
            r.comments
        FROM stg_reviews r
        JOIN dim_listing l ON r.listing_id = l.natural_listing_id
        WHERE r.date IS NOT NULL
    """)

    logger.info(f"✅ Star Schema Successfully Built in DuckDB for '{city}'!")
    conn.close()


def _load_cities_from_config() -> list:
    import yaml
    config_path = ROOT / "config" / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config.get("cities", [])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the DuckDB star schema for one or more cities.")
    parser.add_argument("city", nargs="?", help="City key matching the folder used by pipeline.py")
    parser.add_argument("--all-cities", action="store_true",
                         help="Build a warehouse for every city listed under config.yaml's 'cities' key")
    args = parser.parse_args()

    if args.all_cities:
        cities = _load_cities_from_config()
        if not cities:
            raise RuntimeError("No 'cities' list found in config.yaml -- add one to use --all-cities.")
        for c in cities:
            try:
                build_data_warehouse(c)
            except Exception as e:
                logger.error(f"Failed to build warehouse for '{c}': {e}")
    else:
        if not args.city:
            parser.error("city is required unless --all-cities is passed")
        build_data_warehouse(args.city)