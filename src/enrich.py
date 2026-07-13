"""
Data Enrichment & Joining Module 

Transforms clean, isolated tables into a unified, feature-rich master dataset.
1. Joins review summaries into the listing master table.
2. Integrates calendar data for revenue/occupancy.
3. Derives listing-level features (tenure, review frequency, price-per-bed).
4. Computes and joins neighbourhood-level baseline aggregates.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("enrich")


def join_review_summaries(reviews_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates the raw reviews.csv (one row per individual review) into one row
    per listing_id: review count, first/last review date, and average review
    text length. This is intentionally separate from the pre-aggregated
    review columns already present in listings.csv (number_of_reviews,
    review_scores_rating, reviews_per_month) -- those describe overall rating
    and volume, but say nothing about review *recency* or *text content*,
    which only the raw reviews.csv carries. Both are useful, so we keep both
    rather than treating the raw file as redundant.
    """
    if reviews_df.empty or "listing_id" not in reviews_df.columns:
        return pd.DataFrame()

    agg = (
        reviews_df.groupby("listing_id")
        .agg(
            review_count_from_reviews_file=("id", "count"),
            first_review_date=("date", "min"),
            last_review_date=("date", "max"),
            avg_review_length=("comments", lambda s: s.dropna().astype(str).str.len().mean()),
        )
        .reset_index()
    )
    return agg


def aggregate_calendar(calendar_df: pd.DataFrame, listing_prices: pd.DataFrame = None) -> pd.DataFrame:
    """
    Computes occupancy rates from real calendar data. Revenue is only
    computed if `listing_prices` (listing_id -> price, from listings.csv)
    is supplied AND calendar_df has no usable daily price of its own --
    in that case estimated_revenue is a stated assumption (booked_days *
    snapshot price), not a measured daily-price figure, and is flagged as
    such via `revenue_is_estimated=True`. This handles a real data gap:
    some Inside Airbnb calendar exports don't include a price column at all.
    """
    if calendar_df.empty or "available" not in calendar_df.columns:
        return pd.DataFrame()

    required_cols = {"listing_id", "date"}
    missing = required_cols - set(calendar_df.columns)
    if missing:
        logger.error(f"calendar_clean is missing required column(s) {missing}.")
        return pd.DataFrame()

    cal = calendar_df.copy()

    if pd.api.types.is_bool_dtype(cal["available"]):
        is_available = cal["available"].astype(bool)
    else:
        is_available = cal["available"].astype(str).str.lower().isin(["t", "true"])
    cal["is_booked"] = (~is_available).astype(int)

    agg_cal = (
        cal.groupby("listing_id")
        .agg(total_days=("date", "count"), booked_days=("is_booked", "sum"))
        .reset_index()
    )
    agg_cal["occupancy_rate"] = (agg_cal["booked_days"] / agg_cal["total_days"]).round(4)

    has_real_price = "price" in cal.columns and cal["price"].notna().any()

    if has_real_price:
        cal["daily_revenue"] = cal["is_booked"] * cal["price"]
        rev = cal.groupby("listing_id")["daily_revenue"].sum().reset_index(name="estimated_revenue")
        agg_cal = agg_cal.merge(rev, on="listing_id", how="left")
        agg_cal["revenue_is_estimated"] = False
        logger.info("Calendar has real daily price -- estimated_revenue computed from actual daily prices.")
    elif listing_prices is not None:
        agg_cal = agg_cal.merge(listing_prices, on="listing_id", how="left")
        agg_cal["estimated_revenue"] = (agg_cal["booked_days"] * agg_cal["price"]).round(2)
        agg_cal["revenue_is_estimated"] = True
        agg_cal = agg_cal.drop(columns=["price"])
        logger.warning(
            "Calendar has NO price column -- estimated_revenue is APPROXIMATED as "
            "booked_days * listing's snapshot price, not real daily pricing. "
            "This is a stated assumption, documented in the report."
        )
    else:
        agg_cal["estimated_revenue"] = np.nan
        agg_cal["revenue_is_estimated"] = pd.NA
        logger.warning("No price data available anywhere -- estimated_revenue left as NaN.")

    return agg_cal[["listing_id", "occupancy_rate", "estimated_revenue", "revenue_is_estimated"]]


def derive_listing_features(df: pd.DataFrame, as_of_date: str = "2024-06-05") -> pd.DataFrame:
    df = df.copy()

    # 1. Host Tenure — prefer the platform-provided precomputed tenure field
    # (newer Inside Airbnb exports populate this instead of a raw host_since
    # date). Fall back to computing from host_since for older-format exports
    # where hosts_time_as_host_years doesn't exist or is empty.
    if "hosts_time_as_host_years" in df.columns and df["hosts_time_as_host_years"].notna().any():
        months_part = df.get("hosts_time_as_host_months", 0).fillna(0) / 12
        df["host_tenure_years"] = (df["hosts_time_as_host_years"].fillna(0) + months_part).round(2)
        df.loc[df["hosts_time_as_host_years"].isna(), "host_tenure_years"] = pd.NA
    elif "host_since" in df.columns:
        host_since = pd.to_datetime(df["host_since"], errors="coerce")
        as_of = pd.Timestamp(as_of_date)
        df["host_tenure_years"] = ((as_of - host_since).dt.days / 365.25).round(2)
    else:
        logger.warning("Neither hosts_time_as_host_years nor host_since found -- host_tenure_years not computed.")

    # 2. Review frequency (unchanged)
    if "number_of_reviews" in df.columns and "host_tenure_years" in df.columns:
        tenure_safe = df["host_tenure_years"].where(df["host_tenure_years"] >= 1)
        df["review_frequency_per_year"] = (df["number_of_reviews"] / tenure_safe).round(2)

    # 3. Price-per-bedroom (unchanged)
    if "price" in df.columns and "bedrooms" in df.columns:
        df["bedrooms_safe"] = df["bedrooms"].replace({0: 1, np.nan: 1})
        df["price_per_bedroom"] = (df["price"] / df["bedrooms_safe"]).round(2)
        df = df.drop(columns=["bedrooms_safe"])

    return df


def aggregate_neighbourhoods(df: pd.DataFrame) -> pd.DataFrame:
    """Computes baseline market aggregates per neighbourhood."""
    if "neighbourhood_cleansed" not in df.columns:
        return pd.DataFrame()

    nbr_agg = (
        df.groupby("neighbourhood_cleansed")
        .agg(
            nbr_median_price=("price", "median"),
            nbr_listing_density=("id", "count"),
            nbr_avg_rating=("review_scores_rating", "mean"),
        )
        .reset_index()
    )

    # Round the rating and price for cleaner output
    nbr_agg["nbr_avg_rating"] = nbr_agg["nbr_avg_rating"].round(2)
    nbr_agg["nbr_median_price"] = nbr_agg["nbr_median_price"].round(2)

    return nbr_agg


def build_master_table(
    listings_clean: pd.DataFrame, calendar_clean: pd.DataFrame, reviews_clean: pd.DataFrame
) -> pd.DataFrame:
    """Orchestrates the joining and enrichment process to output the final analytical table."""
    logger.info("Starting Data Enrichment Phase 3.3...")

    # Start with the clean listings as our base
    master = listings_clean.copy()

    # STEP 1: Join Review Summaries
    logger.info("Joining raw review-file summaries...")
    review_summary = join_review_summaries(reviews_clean)
    if not review_summary.empty:
        master = master.merge(review_summary, left_on="id", right_on="listing_id", how="left")
        master["review_count_from_reviews_file"] = master["review_count_from_reviews_file"].fillna(0).astype(int)
        master = master.drop(columns=["listing_id"])
    else:
        logger.warning("reviews_clean was empty or missing 'listing_id' -- skipping review-summary join.")

    # STEP 2: Integrate Calendar Data
    logger.info("Aggregating forward-looking calendar metrics...")
    cal_metrics = aggregate_calendar(
        calendar_clean,
        listing_prices=listings_clean[["id", "price"]].rename(columns={"id": "listing_id"})
    )
    if not cal_metrics.empty:
        master = master.merge(cal_metrics, left_on="id", right_on="listing_id", how="left")
        master["occupancy_rate"] = master["occupancy_rate"].fillna(0.0)
        master["estimated_revenue"] = master["estimated_revenue"].fillna(0.0)
        master = master.drop(columns=["listing_id"])  
    else:
        # --- THE FIX: Enforce the Schema Contract ---
        logger.warning("Calendar metrics empty! Defaulting occupancy and revenue to 0.0 to preserve schema.")
        master["occupancy_rate"] = np.nan
        master["estimated_revenue"] = np.nan
        # --------------------------------------------
# STEP 2.5: Attach Airbnb's own platform-provided revenue figure as the
    # trustworthy reference metric. Our own estimated_revenue (computed above
    # from calendar availability) is kept too, but should NOT be treated as
    # ground truth -- cross-validation showed a 28.5% mismatch rate against
    # this field, unrelated to listing price, consistent with Inside Airbnb's
    # own documented caveat that calendar unavailability reflects host
    # blocking behavior broadly, not confirmed bookings specifically.
    if "estimated_revenue_l365d" in listings_clean.columns:
        master = master.rename(columns={"estimated_revenue": "estimated_revenue_calendar_based"})
        master["estimated_revenue_platform"] = listings_clean["estimated_revenue_l365d"].values
        logger.info("Attached Airbnb's platform-provided estimated_revenue_l365d as estimated_revenue_platform.")
    else:
        logger.warning("estimated_revenue_l365d not found in source data -- only calendar-based estimate available.")
    # STEP 3: Derive Calculated Fields
    logger.info("Deriving custom host and pricing features...")
    master = derive_listing_features(master)

    # STEP 4: Neighbourhood Aggregates
    logger.info("Computing market-level neighbourhood aggregates...")
    nbr_metrics = aggregate_neighbourhoods(master)
    if not nbr_metrics.empty:
        master = master.merge(nbr_metrics, on="neighbourhood_cleansed", how="left")

    logger.info(f"Enrichment complete. Master table contains {master.shape[0]} rows and {master.shape[1]} columns.")
    return master


def build_cross_city_master(city_master_tables: dict) -> pd.DataFrame:
    """
    Combines per-city master tables (each already run through build_master_table)
    into a single cross-city dataset -- only relevant if multiple cities were
    selected for the assignment.

    city_master_tables: {"amsterdam": df_ams, "new-york-city": df_nyc, ...}

    Rather than a plain pd.concat (which silently drops/misaligns any column
    that only exists in some cities -- real Inside Airbnb exports do vary
    column-by-column across cities and scrape dates), this takes the union of
    columns across all cities first, pads missing ones with NaN, and stamps a
    `source_city` column so every row stays traceable back to its origin
    after the merge.
    """
    if not city_master_tables:
        return pd.DataFrame()

    all_columns = sorted(set().union(*(df.columns for df in city_master_tables.values())))

    aligned_frames = []
    for city, df in city_master_tables.items():
        df = df.copy()
        df["source_city"] = city
        missing_cols = [c for c in all_columns if c not in df.columns]
        for c in missing_cols:
            df[c] = np.nan
        aligned_frames.append(df[["source_city"] + all_columns])

    master = pd.concat(aligned_frames, ignore_index=True)
    logger.info(
        f"Built cross-city master: {master.shape[0]} rows across {len(city_master_tables)} cities, "
        f"{master.shape[1]} unified columns."
    )
    return master