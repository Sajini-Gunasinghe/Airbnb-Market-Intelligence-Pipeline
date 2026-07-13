from __future__ import annotations

import argparse
import logging
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("eda")

sns.set_style("whitegrid")
ROOT = Path(__file__).resolve().parent.parent

def compute_descriptive_stats(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """
    Standard describe() plus skewness and kurtosis. Skew tells you whether
    mean or median is the honest "typical value" to report; kurtosis flags
    fat tails a plain mean/std summary would hide.
    """
    stats = df[numeric_cols].describe().T
    stats["skew"] = df[numeric_cols].skew()
    stats["kurtosis"] = df[numeric_cols].kurtosis()
    stats["missing_pct"] = (df[numeric_cols].isna().mean() * 100).round(2)
    return stats.round(2)

def interpret_descriptive_stats(stats: pd.DataFrame) -> str:
    lines = []
    for col in stats.index:
        row = stats.loc[col]
        mean_vs_median_ratio = row["mean"] / row["50%"] if row["50%"] not in (0, np.nan) else np.nan
        if pd.notna(mean_vs_median_ratio) and mean_vs_median_ratio > 1.5:
            lines.append(
                f"- **{col}**: mean ({row['mean']:.2f}) is {mean_vs_median_ratio:.1f}x the median ({row['50%']:.2f}), "
                f"indicating strong right-skew (skew={row['skew']:.2f}). Report median, not mean."
            )
        if row["missing_pct"] > 10:
            lines.append(f"- **{col}**: {row['missing_pct']:.1f}% missing -- treat any aggregate with caution.")
    return "\n".join(lines) if lines else "- No fields show severe skew or high missingness."

def plot_price_distributions(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(df["price"].dropna(), bins=50, ax=axes[0, 0], color="steelblue")
    axes[0, 0].set_title(f"{city.title()}: Price Distribution (all listings)")

    order = df.groupby("room_type")["price"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="room_type", y="price", order=order, ax=axes[0, 1], showfliers=False)
    axes[0, 1].set_title("Price by Room Type")
    axes[0, 1].tick_params(axis="x", rotation=30)

    top_property_types = df["property_type"].value_counts().head(8).index
    sns.boxplot(data=df[df["property_type"].isin(top_property_types)], x="property_type", y="price",
                ax=axes[1, 0], showfliers=False)
    axes[1, 0].set_title("Price by Property Type (top 8 by volume)")
    axes[1, 0].tick_params(axis="x", rotation=45)

    nbr_order = df.groupby("neighbourhood_cleansed")["price"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="neighbourhood_cleansed", y="price", order=nbr_order, ax=axes[1, 1], showfliers=False)
    axes[1, 1].set_title("Price by Neighbourhood")
    axes[1, 1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    path = out_dir / f"{city}_price_distributions.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    # Guard against tiny-n groups and the "Other" catch-all bucket from
    # section 3.2 categorical normalization -- a median from 3 rows in a
    # residual bucket is noise, not a finding.
    MIN_GROUP_SIZE = 5
    room_group_sizes = df["room_type"].value_counts()
    valid_room_types = [r for r in room_group_sizes[room_group_sizes >= MIN_GROUP_SIZE].index if r != "Other"]
    room_medians = df[df["room_type"].isin(valid_room_types)].groupby("room_type")["price"].median()

    nbr_group_sizes = df["neighbourhood_cleansed"].value_counts()
    valid_nbrs = nbr_group_sizes[nbr_group_sizes >= MIN_GROUP_SIZE].index
    nbr_medians = df[df["neighbourhood_cleansed"].isin(valid_nbrs)].groupby("neighbourhood_cleansed")["price"].median()

    most_expensive_room = room_medians.idxmax()
    most_expensive_nbr = nbr_medians.idxmax()
    cheapest_nbr = nbr_medians.idxmin()
    price_range_ratio = nbr_medians.max() / nbr_medians.min()

    interpretation = (
        f"**{most_expensive_room}** listings command the highest median price (groups under {MIN_GROUP_SIZE} "
        f"listings excluded to avoid noise). Geographically, **{most_expensive_nbr}** is the most expensive "
        f"neighbourhood and **{cheapest_nbr}** the cheapest -- a {price_range_ratio:.1f}x gap in median price. "
        f"Location alone explains a large share of achievable price, so a pricing tool should be "
        f"neighbourhood-aware rather than using a single city-wide baseline."
    )
    return {"path": str(path), "interpretation": interpretation}

def plot_host_power_law(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    host_counts = df.groupby("host_id").size().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(host_counts, bins=30, ax=axes[0], color="darkorange")
    axes[0].set_title(f"{city.title()}: Listings per Host (linear scale)")

    rank = np.arange(1, len(host_counts) + 1)
    axes[1].loglog(rank, host_counts.values, marker=".", linestyle="none")
    axes[1].set_title("Host Listing Counts: Rank vs. Count (log-log)")

    plt.tight_layout()
    path = out_dir / f"{city}_host_power_law.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    n_hosts = len(host_counts)
    top_decile_hosts = max(1, int(n_hosts * 0.1))
    pct_listings_top_decile = host_counts.head(top_decile_hosts).sum() / host_counts.sum() * 100
    pct_single_listing_hosts = (host_counts == 1).sum() / n_hosts * 100

    interpretation = (
        f"The top 10% of hosts ({top_decile_hosts} of {n_hosts}) control {pct_listings_top_decile:.1f}% of all "
        f"listings, while {pct_single_listing_hosts:.1f}% of hosts operate only a single listing -- a classic "
        f"power-law/long-tail pattern. Host-relationship efforts are disproportionately valuable when targeted "
        f"at the small group of multi-listing commercial operators."
    )
    return {"path": str(path), "interpretation": interpretation}

def plot_host_power_law(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    host_counts = df.groupby("host_id").size().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(host_counts, bins=30, ax=axes[0], color="darkorange")
    axes[0].set_title(f"{city.title()}: Listings per Host (linear scale)")

    rank = np.arange(1, len(host_counts) + 1)
    axes[1].loglog(rank, host_counts.values, marker=".", linestyle="none")
    axes[1].set_title("Host Listing Counts: Rank vs. Count (log-log)")

    plt.tight_layout()
    path = out_dir / f"{city}_host_power_law.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    n_hosts = len(host_counts)
    top_decile_hosts = max(1, int(n_hosts * 0.1))
    pct_listings_top_decile = host_counts.head(top_decile_hosts).sum() / host_counts.sum() * 100
    pct_single_listing_hosts = (host_counts == 1).sum() / n_hosts * 100

    interpretation = (
        f"The top 10% of hosts ({top_decile_hosts} of {n_hosts}) control {pct_listings_top_decile:.1f}% of all "
        f"listings, while {pct_single_listing_hosts:.1f}% of hosts operate only a single listing -- a classic "
        f"power-law/long-tail pattern. Host-relationship efforts are disproportionately valuable when targeted "
        f"at the small group of multi-listing commercial operators."
    )
    return {"path": str(path), "interpretation": interpretation}

def plot_review_score_distribution(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    scores = df["review_scores_rating"].dropna()

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(scores, bins=40, ax=ax, color="seagreen")
    ax.axvline(scores.median(), color="black", linestyle="--", label=f"Median = {scores.median():.2f}")
    ax.set_title(f"{city.title()}: Review Score Distribution")
    ax.legend()
    plt.tight_layout()
    path = out_dir / f"{city}_review_score_distribution.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    scale_max = scores.max()
    near_perfect_threshold = scale_max * 0.96
    pct_near_perfect = (scores >= near_perfect_threshold).mean() * 100
    pct_below_midpoint = (scores < scale_max * 0.6).mean() * 100

    interpretation = (
        f"{pct_near_perfect:.1f}% of listings score at or above {near_perfect_threshold:.2f} (top ~4% of scale), "
        f"while only {pct_below_midpoint:.1f}% score below the midpoint -- consistent with Airbnb's well-known "
        f"rating inflation pattern, where guests rarely leave critical public reviews. Review score is a weak "
        f"differentiator near the top of the distribution -- weight review count and recency alongside score."
    )
    return {"path": str(path), "interpretation": interpretation}

def plot_availability_patterns(con: duckdb.DuckDBPyConnection, city: str, out_dir: Path) -> dict:
    monthly = con.execute("""
            SELECT d.year, d.month, STRFTIME(d.actual_date, '%b') AS month_name,
                ROUND(AVG(CASE WHEN c.is_booked = 0 THEN 1.0 ELSE 0.0 END), 4) AS avg_availability
            FROM fact_calendar_day c
            JOIN dim_date d ON c.date_key = d.date_key
            GROUP BY d.year, d.month, month_name
            ORDER BY d.year, d.month
        """).fetchdf()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(range(len(monthly)), monthly["avg_availability"], marker="o", color="purple")
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(monthly["month_name"].str[:3] + " " + monthly["year"].astype(str), rotation=45)
    ax.set_title(f"{city.title()}: Average Listing Availability by Month")
    plt.tight_layout()
    path = out_dir / f"{city}_availability_by_month.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    lowest = monthly.loc[monthly["avg_availability"].idxmin()]
    highest = monthly.loc[monthly["avg_availability"].idxmax()]
    spread = highest["avg_availability"] - lowest["avg_availability"]

    interpretation = (
        f"Availability is lowest in {lowest['month_name']} {int(lowest['year'])} "
        f"({lowest['avg_availability']*100:.1f}% still open) and highest in "
        f"{highest['month_name']} {int(highest['year'])} ({highest['avg_availability']*100:.1f}%), a "
        f"{spread*100:.1f} point seasonal swing. Per the section 3.3 finding, treat this as a seasonality "
        f"*signal*, not a precise booking forecast -- calendar unavailability reflects host blocking broadly."
    )
    return {"path": str(path), "interpretation": interpretation}

def run_eda(city: str) -> Path:
    processed_dir = ROOT / "data" / "processed" / city
    out_dir = ROOT / "reports" / "eda" / city
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_dir / f"{city}_master_enriched.csv", low_memory=False)

    # Act on section 3.2's flag-don't-drop validation here
    if "_is_invalid_record" in df.columns:
        n_before = len(df)
        df = df[~df["_is_invalid_record"]].copy()
        logger.info(f"Excluded {n_before - len(df)} flagged-invalid record(s) from EDA.")

    con = duckdb.connect(str(ROOT / "data" / f"{city}_warehouse.db"))

    numeric_cols = [c for c in ["price", "minimum_nights", "maximum_nights", "availability_365",
                                 "number_of_reviews", "review_scores_rating", "accommodates",
                                 "bedrooms", "bathrooms"] if c in df.columns]

    stats = compute_descriptive_stats(df, numeric_cols)
    price_result = plot_price_distributions(df, city, out_dir)
    host_result = plot_host_power_law(df, city, out_dir)
    review_result = plot_review_score_distribution(df, city, out_dir)
    availability_result = plot_availability_patterns(con, city, out_dir)

    md = [f"# EDA Report -- {city.title()} (Section 4.1)", ""]
    md += ["## 4.1.1 Descriptive Statistics", "", stats.to_markdown(), "",
           "**Interpretation:**", interpret_descriptive_stats(stats), ""]
    md += ["## 4.1.2 Price Distributions", f"![]({Path(price_result['path']).name})", "",
           "**Interpretation:** " + price_result["interpretation"], ""]
    md += ["## 4.1.3 Listings per Host (Power Law)", f"![]({Path(host_result['path']).name})", "",
           "**Interpretation:** " + host_result["interpretation"], ""]
    md += ["## 4.1.4 Review Score Distribution", f"![]({Path(review_result['path']).name})", "",
           "**Interpretation:** " + review_result["interpretation"], ""]
    md += ["## 4.1.5 Seasonal Availability", f"![]({Path(availability_result['path']).name})", "",
           "**Interpretation:** " + availability_result["interpretation"], ""]

    report_path = out_dir / f"{city}_eda_4.1_report.md"
    report_path.write_text("\n".join(md))
    logger.info(f"EDA report written to {report_path}")

    con.close()
    return report_path
   
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run section 4.1 EDA for a city.")
    parser.add_argument("city", help="City key (must already have processed/enriched data)")
    args = parser.parse_args()
    run_eda(args.city)
