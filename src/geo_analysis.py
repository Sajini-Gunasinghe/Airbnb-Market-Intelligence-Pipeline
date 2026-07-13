from __future__ import annotations

import argparse
import logging
from pathlib import Path

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from folium.plugins import HeatMap

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("geo_analysis")

ROOT = Path(__file__).resolve().parent.parent

def plot_listing_density(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    valid = df.dropna(subset=["latitude", "longitude"])

    # Interactive heatmap -- shows continuous concentration, not just
    # discrete neighbourhood boundaries
    m = folium.Map(location=[valid["latitude"].mean(), valid["longitude"].mean()], zoom_start=12, tiles="cartodbpositron")
    HeatMap(valid[["latitude", "longitude"]].values.tolist(), radius=8, blur=6).add_to(m)
    heatmap_path = out_dir / f"{city}_density_heatmap.html"
    m.save(str(heatmap_path))

    # Static bar chart for the markdown report (folium HTML can't embed in a doc)
    density = valid["neighbourhood_cleansed"].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, max(4, len(density) * 0.35)))
    density.plot(kind="barh", ax=ax, color="teal")
    ax.invert_yaxis()
    ax.set_title(f"{city.title()}: Listing Density by Neighbourhood")
    plt.tight_layout()
    bar_path = out_dir / f"{city}_density_by_neighbourhood.png"
    fig.savefig(bar_path, dpi=120)
    plt.close(fig)

    top_nbr, top_count = density.index[0], density.iloc[0]
    top_pct = top_count / density.sum() * 100
    interpretation = (
        f"**{top_nbr}** has the highest listing concentration ({top_count} listings, {top_pct:.1f}% of city "
        f"total). **For a prospective host or investor**, this signals both opportunity and risk: high density "
        f"means proven guest demand and established infrastructure, but also the most direct competition -- "
        f"a new listing here needs a genuine differentiator (price, amenities, photos) to stand out rather than "
        f"relying on location alone. **For the platform**, dense clusters are where customer-support load, "
        f"review-fraud risk, and regulatory attention (many cities cap short-term-rental density by "
        f"neighbourhood) concentrate too -- this map is a reasonable starting point for where to prioritize "
        f"compliance monitoring and host-support resources. Open the interactive heatmap for finer-grained hot "
        f"spots the neighbourhood aggregate hides -- useful for siting decisions at street level, not just "
        f"neighbourhood level."
    )
    return {"heatmap_path": str(heatmap_path), "bar_path": str(bar_path), "interpretation": interpretation}

KNOWN_CITY_CENTERS = {
    "amsterdam": (52.3730, 4.8924),
    "new-york-city": (40.7580, -73.9855),  # Times Square / Midtown Manhattan
}

def _haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

def compute_price_gradient(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    valid = df.dropna(subset=["latitude", "longitude", "price"]).copy()
    center_lat, center_lon = KNOWN_CITY_CENTERS.get(city, (valid["latitude"].mean(), valid["longitude"].mean()))
    valid["distance_from_center_km"] = _haversine_km(valid["latitude"], valid["longitude"], center_lat, center_lon)

    correlation = valid["distance_from_center_km"].corr(valid["price"])

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(valid["distance_from_center_km"], valid["price"], alpha=0.3, s=15, color="crimson")
    # Binned median line -- robust to extreme-price outliers, unlike a raw scatter
    valid["distance_bin"] = pd.cut(valid["distance_from_center_km"], bins=15)
    binned = valid.groupby("distance_bin", observed=True).agg(mid=("distance_from_center_km","mean"), median_price=("price","median"))
    ax.plot(binned["mid"], binned["median_price"], color="black", linewidth=2, marker="o", label="Median price (binned)")
    ax.set_ylim(0, valid["price"].quantile(0.98))
    ax.set_title(f"{city.title()}: Price vs. Distance from City Center")
    ax.legend()
    plt.tight_layout()
    path = out_dir / f"{city}_price_distance_gradient.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    near_price = binned["median_price"].iloc[:3].mean()
    far_price = binned["median_price"].iloc[-3:].mean()
    pct_premium = (near_price - far_price) / far_price * 100 if far_price else float("nan")

    if correlation < -0.2:
        interpretation = (
            f"Price falls off meaningfully with distance from the center (r={correlation:.2f}) -- listings near "
            f"the core command roughly a {pct_premium:.0f}% median premium over the outer edge of the city. "
            f"**For investors/acquirers**, this quantifies the location premium directly: a property near the "
            f"center is worth paying more for if the yield uplift (higher achievable nightly rate) outweighs the "
            f"higher purchase/lease cost -- this correlation is the input to that math, not the conclusion. "
            f"**For a host outside the core**, competing on price alone against central listings is a losing "
            f"game; the more defensible strategy is differentiating on space, amenities, or a longer-stay guest "
            f"segment less sensitive to commute distance. **For the platform**, a strong center-outward gradient "
            f"is also where surge/dynamic pricing guidance would have the most room to add host value."
        )
    else:
        interpretation = (
            f"Price shows little relationship with distance from the center (r={correlation:.2f}) -- this city's "
            f"pricing is not primarily location-driven the way a strict monocentric market would be. "
            f"**For investors**, this means centrality is a weaker signal here than in cities with a strong "
            f"single downtown core -- other factors (neighbourhood character, transit access, amenity clusters) "
            f"likely matter more and should be modeled explicitly rather than assumed from distance alone. "
            f"**For hosts**, this is good news for outlying listings: proximity to downtown isn't the main "
            f"lever, so investment in property quality and guest experience is likely to pay off regardless of "
            f"location within the city."
        )

    return {"path": str(path), "correlation": round(float(correlation), 3), "interpretation": interpretation}

def plot_review_scores_spatial(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    valid = df.dropna(subset=["latitude", "longitude", "review_scores_rating"])
    fig, ax = plt.subplots(figsize=(9, 8))
    sc = ax.scatter(valid["longitude"], valid["latitude"], c=valid["review_scores_rating"], cmap="RdYlGn", s=20, alpha=0.7)
    plt.colorbar(sc, ax=ax, label="Review Score Rating")
    ax.set_title(f"{city.title()}: Review Scores by Location")
    plt.tight_layout()
    path = out_dir / f"{city}_review_scores_spatial.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    # Same tiny-n guard as section 4.1
    nbr_scores = valid.groupby("neighbourhood_cleansed")["review_scores_rating"].agg(["mean", "count"])
    nbr_scores = nbr_scores[nbr_scores["count"] >= 5]
    best_nbr, worst_nbr = nbr_scores["mean"].idxmax(), nbr_scores["mean"].idxmin()
    best_score, worst_score = nbr_scores.loc[best_nbr, "mean"], nbr_scores.loc[worst_nbr, "mean"]

    interpretation = (
        f"**{best_nbr}** has the highest average review score ({best_score:.2f}), **{worst_nbr}** the lowest "
        f"({worst_score:.2f}). **For the platform's trust & safety / quality team**, a neighbourhood with "
        f"persistently low scores is worth investigating as a cluster (not just individual listings) -- shared "
        f"causes like noise, building access issues, or a specific management company operating multiple "
        f"properties there tend to show up as geographic clusters rather than random scatter. **For a new host "
        f"considering {worst_nbr}**, this is a signal to over-invest in the guest experience relative to what "
        f"competitors in that area are delivering, since the local bar is already lower -- an easy opportunity "
        f"to stand out. **For an investor**, consistently high scores in {best_nbr} indicate a well-functioning, "
        f"guest-trusted market segment, which typically supports more stable occupancy and less price "
        f"sensitivity than a lower-trust area."
    )

    return {"path": str(path), "interpretation": interpretation}

def run_geo_analysis(city: str) -> Path:
    processed_dir = ROOT / "data" / "processed" / city
    out_dir = ROOT / "reports" / "geo" / city
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_dir / f"{city}_master_enriched.csv", low_memory=False)
    if "_is_invalid_record" in df.columns:
        n_before = len(df)
        df = df[~df["_is_invalid_record"]].copy()
        logger.info(f"Excluded {n_before - len(df)} flagged-invalid record(s) from geo analysis.")

    logger.info("Plotting listing density...")
    density_result = plot_listing_density(df, city, out_dir)

    logger.info("Computing price/distance gradient...")
    gradient_result = compute_price_gradient(df, city, out_dir)

    logger.info("Plotting review scores spatially...")
    review_result = plot_review_scores_spatial(df, city, out_dir)

    logger.info("Plotting room type clusters...")
    cluster_result = plot_property_room_clusters(df, city, out_dir)

    md = [f"# Geographic & Spatial Analysis -- {city.title()} (Section 4.2)", ""]
    md += ["## 4.2.1 Listing Density", f"![]({Path(density_result['bar_path']).name})", "",
           f"Interactive heatmap: `{Path(density_result['heatmap_path']).name}` (open in a browser)", "",
           "**Interpretation:** " + density_result["interpretation"], ""]
    md += ["## 4.2.2 Price Gradient by Distance from Center", f"![]({Path(gradient_result['path']).name})", "",
           f"**Correlation:** r = {gradient_result['correlation']}", "",
           "**Interpretation:** " + gradient_result["interpretation"], ""]
    md += ["## 4.2.3 Review Scores Spatially", f"![]({Path(review_result['path']).name})", "",
           "**Interpretation:** " + review_result["interpretation"], ""]
    md += ["## 4.2.4 Room Type Clustering", f"![]({Path(cluster_result['path']).name})", "",
           f"**Most clustered:** {cluster_result['most_clustered']} | **Least clustered:** {cluster_result['least_clustered']}", "",
           "**Interpretation:** " + cluster_result["interpretation"], ""]

    report_path = out_dir / f"{city}_geo_4.2_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    logger.info(f"Geo analysis report written to {report_path}")
    return report_path

def plot_property_room_clusters(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    valid = df.dropna(subset=["latitude", "longitude", "room_type"])
    fig, ax = plt.subplots(figsize=(9, 8))
    for rt, color in zip(valid["room_type"].unique(), plt.cm.tab10(np.linspace(0, 1, valid["room_type"].nunique()))):
        subset = valid[valid["room_type"] == rt]
        ax.scatter(subset["longitude"], subset["latitude"], label=rt, s=15, alpha=0.5, color=color)
    ax.legend(markerscale=2)
    plt.tight_layout()
    path = out_dir / f"{city}_room_type_clusters.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    # Tiny-n / "Other" bucket guard -- I hit this exact bug testing it: with
    # only 3 rows the "Other" category's spread is meaningless noise, not a finding
    MIN_GROUP_SIZE = 5
    group_sizes = valid["room_type"].value_counts()
    valid_types = [rt for rt in group_sizes[group_sizes >= MIN_GROUP_SIZE].index if rt != "Other"]
    spread_by_type = valid[valid["room_type"].isin(valid_types)].groupby("room_type").apply(
        lambda g: np.sqrt(g["latitude"].std()**2 + g["longitude"].std()**2), include_groups=False
    ).sort_values()

    most_clustered, least_clustered = spread_by_type.index[0], spread_by_type.index[-1]
    interpretation = (
        f"**{most_clustered}** listings are the most geographically clustered room type, while "
        f"**{least_clustered}** listings are the most spread out across the city. **For an investor or new "
        f"host choosing a property type**, a tightly clustered category (like {most_clustered} here) usually "
        f"means that segment thrives on being near specific demand drivers (a business district, nightlife, a "
        f"transit hub) -- placing that room type far from the existing cluster is a higher-risk bet than "
        f"following the pattern, unless you have a specific reason to believe an underserved area would work. "
        f"A spread-out category like {least_clustered} suggests city-wide, location-agnostic demand for that "
        f"format, meaning locational risk matters less for that choice. **For the platform**, this shapes where "
        f"targeted host-acquisition campaigns for a given room type would be most effective -- recruiting more "
        f"{most_clustered} hosts outside its existing cluster is unlikely to convert as well as recruiting "
        f"within it."
    )

    return {"path": str(path), "most_clustered": most_clustered, "least_clustered": least_clustered,
            "interpretation": interpretation}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run section 4.2 geographic analysis for a city.")
    parser.add_argument("city", help="City key (must already have processed/enriched data)")
    args = parser.parse_args()
    run_geo_analysis(args.city)