from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("review_analysis")
sns.set_style("whitegrid")

ROOT = Path(__file__).resolve().parent.parent


def _corr_strength(r: float) -> str:
    r = abs(r)
    if r < 0.1: return "negligible"
    elif r < 0.3: return "weak"
    elif r < 0.5: return "moderate"
    else: return "strong"


def analyze_count_score_price_relationship(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    """
    Examines how review count, review score, and price relate to each other.
    Uses Spearman (rank) correlation throughout, not Pearson -- review counts
    are heavily right-skewed count data (most listings sit in the low tens,
    a handful have 300+), so a linear correlation would be dragged around by
    those few extreme points. Spearman only cares about relative ordering,
    which is the more honest read of a skewed count metric.
    """
    valid = df.dropna(subset=["number_of_reviews", "review_scores_rating", "price"]).copy()

    corr_count_price = valid["number_of_reviews"].corr(valid["price"], method="spearman")
    corr_score_price = valid["review_scores_rating"].corr(valid["price"], method="spearman")
    corr_count_score = valid["number_of_reviews"].corr(valid["review_scores_rating"], method="spearman")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: review count vs price (log-x -- counts are skewed)
    axes[0].scatter(valid["number_of_reviews"] + 1, valid["price"], alpha=0.25, s=12, color="teal")
    axes[0].set_xscale("log")
    axes[0].set_ylim(0, valid["price"].quantile(0.98))
    axes[0].set_xlabel("Number of reviews (log scale, +1)")
    axes[0].set_ylabel("Price")
    axes[0].set_title(f"Review Count vs. Price (ρ={corr_count_price:.2f})")

    # Panel 2: review score vs price, binned median -- scores cluster near
    # the top of the scale, so a raw scatter is a dense blob; binning shows
    # the trend the blob hides.
    valid["score_bin"] = pd.cut(valid["review_scores_rating"], bins=10)
    score_binned = valid.groupby("score_bin", observed=True).agg(
        mid=("review_scores_rating", "mean"), median_price=("price", "median")
    )
    axes[1].plot(score_binned["mid"], score_binned["median_price"], marker="o", color="crimson")
    axes[1].set_ylim(0, valid["price"].quantile(0.98))
    axes[1].set_xlabel("Review score rating")
    axes[1].set_ylabel("Median price")
    axes[1].set_title(f"Review Score vs. Price (ρ={corr_score_price:.2f})")

    # Panel 3: review count vs score, decile-binned median
    valid["count_bin"] = pd.qcut(valid["number_of_reviews"], q=10, duplicates="drop")
    count_binned = valid.groupby("count_bin", observed=True).agg(
        mid=("number_of_reviews", "mean"), median_score=("review_scores_rating", "median")
    )
    axes[2].plot(count_binned["mid"], count_binned["median_score"], marker="o", color="darkorange")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Number of reviews (log scale, decile bins)")
    axes[2].set_ylabel("Median review score")
    axes[2].set_title(f"Review Count vs. Score (ρ={corr_count_score:.2f})")

    plt.tight_layout()
    path = out_dir / f"{city}_count_score_price_relationship.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    interpretation = (
        f"Review count vs. price: ρ={corr_count_price:.2f} ({_corr_strength(corr_count_price)}). "
        f"Review score vs. price: ρ={corr_score_price:.2f} ({_corr_strength(corr_score_price)}). "
        f"Review count vs. score: ρ={corr_count_score:.2f} ({_corr_strength(corr_count_score)}). "
        "All three are correlational, not causal -- e.g. cheaper listings may simply book more often and "
        "accumulate reviews faster, rather than review volume itself driving price. "
        + (
            "**For a host setting prices**, the near-absence of a score-price relationship means guests aren't "
            "systematically paying more for a higher-rated stay in this market -- price is being set (or "
            "constrained) by other factors, so a host with strong reviews shouldn't assume the market will "
            "reward a rating-based premium without testing it directly. **For a platform pricing-guidance "
            "product**, this argues against building an algorithmic \"raise your price, your reviews support "
            "it\" recommendation here -- the data doesn't back that suggestion in this market, even if it does "
            "in others. **For an investor**, don't use review score as a price-justification input in this "
            "market's underwriting model; it isn't predictive of achievable rate here."
            if abs(corr_score_price) < 0.15 else
            "**For a host**, a real score-price relationship is direct evidence that investing in guest "
            "experience (cleanliness, communication, amenities) pays back through pricing power, not just "
            "through booking volume -- reviews are worth actively soliciting and acting on. **For an investor**, "
            "a listing's review history becomes a genuine pricing-power asset when acquiring it, not just a "
            "trust signal -- factor it into valuation. **For the platform**, this relationship supports "
            "surfacing review-score-based pricing guidance to hosts as a credible, data-backed recommendation."
        )
    )
    return {
        "path": str(path),
        "correlations": {
            "count_vs_price": round(float(corr_count_price), 3),
            "score_vs_price": round(float(corr_score_price), 3),
            "count_vs_score": round(float(corr_count_score), 3),
        },
        "interpretation": interpretation,
    }


def analyze_review_frequency_as_demand_proxy(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    """
    review_frequency_per_year (computed in enrich.py as number_of_reviews /
    host_tenure_years) is used here as a proxy for booking demand. This is a
    standard short-term-rental-industry heuristic -- not every completed stay
    generates a review, so it's a directional demand signal, not a literal
    booking count. Rows where enrich.py left review_frequency_per_year as NaN
    (hosts with <1 year tenure, to avoid dividing by a fractional year) are
    excluded rather than treated as zero demand.
    """
    valid = df.dropna(subset=["review_frequency_per_year", "occupancy_rate", "price"]).copy()

    corr_freq_occ = valid["review_frequency_per_year"].corr(valid["occupancy_rate"], method="spearman")
    corr_freq_price = valid["review_frequency_per_year"].corr(valid["price"], method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    valid["freq_bin"] = pd.qcut(valid["review_frequency_per_year"], q=10, duplicates="drop")

    freq_occ_binned = valid.groupby("freq_bin", observed=True).agg(
        mid=("review_frequency_per_year", "mean"), median_occ=("occupancy_rate", "median")
    )
    axes[0].plot(freq_occ_binned["mid"], freq_occ_binned["median_occ"] * 100, marker="o", color="steelblue")
    axes[0].set_xlabel("Review frequency per year (decile bins)")
    axes[0].set_ylabel("Median occupancy rate (%)")
    axes[0].set_title(f"Review Frequency vs. Occupancy (ρ={corr_freq_occ:.2f})")

    freq_price_binned = valid.groupby("freq_bin", observed=True).agg(
        mid=("review_frequency_per_year", "mean"), median_price=("price", "median")
    )
    axes[1].plot(freq_price_binned["mid"], freq_price_binned["median_price"], marker="o", color="darkorange")
    axes[1].set_ylim(0, valid["price"].quantile(0.98))
    axes[1].set_xlabel("Review frequency per year (decile bins)")
    axes[1].set_ylabel("Median price")
    axes[1].set_title(f"Review Frequency vs. Price (ρ={corr_freq_price:.2f})")

    plt.tight_layout()
    path = out_dir / f"{city}_review_frequency_demand_proxy.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    signal_strength = "a meaningful demand signal" if abs(corr_freq_occ) >= 0.3 else "only a weak demand signal in this data"
    interpretation = (
        f"Review frequency correlates with occupancy at ρ={corr_freq_occ:.2f} -- {signal_strength}. "
        f"Correlates with price at ρ={corr_freq_price:.2f}. Treat review frequency as a *directional* demand "
        f"proxy, not a literal booking count. "
        + (
            "**For a host or investor without direct access to booking data**, review frequency is a reasonable "
            "way to gauge a comparable listing's real demand before setting a price or making an acquisition "
            "decision -- a listing with high review velocity is plausibly a strong booker even if its listed "
            "price looks unremarkable. **For the platform**, review frequency could support a \"trending "
            "demand\" signal surfaced to hosts or in search ranking, since it correlates meaningfully with "
            "actual occupancy rather than just being a vanity metric."
            if abs(corr_freq_occ) >= 0.3 else
            "**For a host or investor**, this weak relationship is a caution against using review count/"
            "frequency as a demand proxy in this specific market -- rely on occupancy_rate and calendar data "
            "directly where available rather than inferring demand from review activity, since the two aren't "
            "moving together strongly enough here to substitute for one another."
        )
    )
    return {
        "path": str(path),
        "correlations": {
            "freq_vs_occupancy": round(float(corr_freq_occ), 3),
            "freq_vs_price": round(float(corr_freq_price), 3),
        },
        "interpretation": interpretation,
    }


def identify_high_volume_low_score_listings(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    """
    Flags listings in the top quartile of review count AND bottom quartile of
    review score -- i.e. listings that get booked/reviewed often despite
    guests rating them poorly. Uses quartile thresholds (not a fixed cutoff
    like "50+ reviews" or "below 4.0") so this adapts automatically to each
    city's actual review-count and score distributions rather than a number
    tuned to one city.
    """
    valid = df.dropna(subset=["number_of_reviews", "review_scores_rating", "price"]).copy()

    count_threshold = valid["number_of_reviews"].quantile(0.75)
    score_threshold = valid["review_scores_rating"].quantile(0.25)

    flagged = valid[(valid["number_of_reviews"] >= count_threshold) & (valid["review_scores_rating"] <= score_threshold)]
    rest = valid.drop(flagged.index)

    # Same tiny-n guard used elsewhere in this codebase (geo_analysis's
    # room-type clustering, host_analysis's segment tables) -- a handful of
    # flagged rows produces noise, not a characterization.
    MIN_FLAGGED = 5
    if len(flagged) < MIN_FLAGGED:
        return {
            "path": None,
            "n_flagged": int(len(flagged)),
            "interpretation": (
                f"Only {len(flagged)} listing(s) meet the high-volume/low-score criteria "
                f"(>= {count_threshold:.0f} reviews, <= {score_threshold:.2f} rating) -- too few to "
                f"characterize reliably. This city's high-volume listings are not systematically low-rated."
            ),
        }

    compare_cols = [c for c in ["price", "occupancy_rate", "host_tenure_years", "review_frequency_per_year"] if c in valid.columns]
    comparison = pd.DataFrame({
        "flagged_median": flagged[compare_cols].median(),
        "rest_median": rest[compare_cols].median(),
    })
    comparison["pct_diff"] = ((comparison["flagged_median"] - comparison["rest_median"]) / comparison["rest_median"] * 100).round(1)

    room_type_dist = None
    if "room_type" in valid.columns:
        room_type_dist = (flagged["room_type"].value_counts(normalize=True) * 100).round(1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(rest["number_of_reviews"], rest["review_scores_rating"], alpha=0.15, s=10, color="gray", label="Other listings")
    ax.scatter(flagged["number_of_reviews"], flagged["review_scores_rating"], alpha=0.6, s=20, color="crimson", label="High-volume / low-score")
    ax.axvline(count_threshold, color="crimson", linestyle="--", linewidth=1)
    ax.axhline(score_threshold, color="crimson", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Number of reviews (log scale)")
    ax.set_ylabel("Review score rating")
    ax.set_title(f"{city.title()}: High-Volume, Low-Score Listings ({len(flagged)} flagged)")
    ax.legend()
    plt.tight_layout()
    path = out_dir / f"{city}_high_volume_low_score.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    lines = [
        f"{len(flagged)} listings ({len(flagged) / len(valid) * 100:.1f}% of scored listings) are high-volume "
        f"(>= {count_threshold:.0f} reviews) yet low-scoring (<= {score_threshold:.2f} rating)."
    ]
    if not comparison.empty:
        biggest_diff_metric = comparison["pct_diff"].abs().idxmax()
        lines.append(
            f"They differ most on **{biggest_diff_metric}**: median {comparison.loc[biggest_diff_metric, 'flagged_median']:.2f} "
            f"vs. {comparison.loc[biggest_diff_metric, 'rest_median']:.2f} elsewhere "
            f"({comparison.loc[biggest_diff_metric, 'pct_diff']:+.1f}%)."
        )
    if room_type_dist is not None and len(room_type_dist):
        lines.append(f"Most common room type among flagged listings: **{room_type_dist.index[0]}** ({room_type_dist.iloc[0]:.1f}%).")

    lines.append(
        "**For the platform's trust & safety / quality team**, this segment is a natural target list for "
        "proactive outreach -- these listings are clearly getting booked (high review volume proves demand "
        "exists) but are systematically disappointing guests, which is exactly the pattern that erodes "
        "platform-wide trust even when any single listing's problem seems minor. A targeted host-improvement "
        "nudge (or, for repeat offenders, a search-ranking penalty) protects guest trust without suppressing "
        "supply that's clearly wanted. **For an investor screening acquisition targets**, a listing matching "
        "this profile is a red flag disguised as a strength -- high review count looks like proven demand on a "
        "summary dashboard, but the accompanying low score means that demand is likely fragile and vulnerable "
        "to a competitor or a platform policy change; underwrite these listings more conservatively than the "
        "review count alone would suggest. **For a host who owns a listing like this**, the metric that differs "
        "most from the rest of the market (above) is the concrete starting point for a turnaround plan, not "
        "score improvement in the abstract."
    )

    interpretation = " ".join(lines)
    return {
        "path": str(path),
        "n_flagged": int(len(flagged)),
        "comparison": comparison.round(2),
        "room_type_distribution": room_type_dist,
        "interpretation": interpretation,
    }


def analyze_review_subscores(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    """
    Inside Airbnb's listings.csv includes per-dimension review scores
    (accuracy, cleanliness, check-in, communication, location, value) on most
    scrapes -- but which sub-scores exist (or whether any do) varies by
    scrape vintage, so they're detected dynamically rather than assumed
    present.
    """
    subscore_cols = [c for c in df.columns if c.startswith("review_scores_") and c != "review_scores_rating"]

    if not subscore_cols:
        return {
            "path": None,
            "interpretation": (
                "This scrape's listings.csv has no review sub-dimension columns (only the aggregate "
                "review_scores_rating) -- sub-dimension analysis isn't possible for this city/vintage."
            ),
        }

    valid = df.dropna(subset=subscore_cols + ["price"]).copy()

    avg_scores = valid[subscore_cols].mean().sort_values()
    label_map = {c: c.replace("review_scores_", "").replace("_", " ").title() for c in subscore_cols}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh([label_map[c] for c in avg_scores.index], avg_scores.values, color="steelblue")
    axes[0].set_title(f"{city.title()}: Average Score by Sub-Dimension")
    axes[0].set_xlabel("Average score")

    corr_with_price = valid[subscore_cols + ["price"]].corr(method="spearman")["price"].drop("price").sort_values()
    colors = ["crimson" if v < 0 else "seagreen" for v in corr_with_price.values]
    axes[1].barh([label_map[c] for c in corr_with_price.index], corr_with_price.values, color=colors)
    axes[1].set_title("Correlation with Price (Spearman ρ)")
    axes[1].axvline(0, color="black", linewidth=0.8)

    plt.tight_layout()
    path = out_dir / f"{city}_review_subscores.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    weakest_col = avg_scores.index[0]
    strongest_price_driver_col = corr_with_price.abs().idxmax()

    interpretation = (
        f"**{label_map[weakest_col]}** scores lowest on average across listings -- the most common source of "
        f"guest dissatisfaction. **{label_map[strongest_price_driver_col]}** has the strongest relationship with "
        f"price (ρ={corr_with_price[strongest_price_driver_col]:.2f}), though as with the other relationships in "
        "this section, correlation doesn't establish that improving that dimension would raise achievable price. "
        f"**For a host deciding where to invest limited time/money**, {label_map[weakest_col]} is the dimension "
        f"with the most headroom for improvement (it's already the weakest, so gains are easiest to achieve "
        f"there), while {label_map[strongest_price_driver_col]} is the dimension most associated with what the "
        f"market actually pays for -- if those are different dimensions, that's useful information: fixing the "
        f"weakest score may improve overall rating without moving price, while investing in the price-linked "
        f"dimension is the more direct revenue lever even if it's not the biggest complaint. **For the "
        f"platform's host-education content**, {label_map[weakest_col]} is the dimension where "
        f"tips/best-practices guidance would help the most hosts across the market, not just outliers. **For an "
        f"investor evaluating a renovation or operational upgrade**, prioritize spend on "
        f"{label_map[strongest_price_driver_col]} if the goal is maximizing achievable nightly rate, since that's "
        f"the sub-dimension most tied to what guests are willing to pay more for in this market."
    )
    return {
        "path": str(path),
        "avg_scores": {label_map[c]: round(float(v), 3) for c, v in avg_scores.items()},
        "corr_with_price": {label_map[c]: round(float(v), 3) for c, v in corr_with_price.items()},
        "interpretation": interpretation,
    }


def run_review_analysis(city: str) -> Path:
    processed_dir = ROOT / "data" / "processed" / city
    out_dir = ROOT / "reports" / "review" / city
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_dir / f"{city}_master_enriched.csv", low_memory=False)
    if "_is_invalid_record" in df.columns:
        n_before = len(df)
        df = df[~df["_is_invalid_record"]].copy()
        logger.info(f"Excluded {n_before - len(df)} flagged-invalid record(s) from review analysis.")

    logger.info("Examining review count / score / price relationship...")
    relationship_result = analyze_count_score_price_relationship(df, city, out_dir)

    logger.info("Analyzing review frequency as a demand proxy...")
    demand_result = analyze_review_frequency_as_demand_proxy(df, city, out_dir)

    logger.info("Identifying high-volume, low-score listings...")
    flagged_result = identify_high_volume_low_score_listings(df, city, out_dir)

    logger.info("Analyzing review score sub-dimensions...")
    subscore_result = analyze_review_subscores(df, city, out_dir)

    md = [f"# Review & Demand-Side Analysis -- {city.title()} (Section 4.5)", ""]

    md += ["## 4.5.1 Review Count, Score & Price Relationship",
           f"![]({Path(relationship_result['path']).name})", "",
           "**Interpretation:** " + relationship_result["interpretation"], ""]

    md += ["## 4.5.2 Review Frequency as a Demand Proxy",
           f"![]({Path(demand_result['path']).name})", "",
           "**Interpretation:** " + demand_result["interpretation"], ""]

    md += ["## 4.5.3 High-Volume, Low-Score Listings", ""]
    if flagged_result["path"]:
        md += [f"![]({Path(flagged_result['path']).name})", ""]
    md += ["**Interpretation:** " + flagged_result["interpretation"], ""]

    md += ["## 4.5.4 Review Score Sub-Dimensions", ""]
    if subscore_result["path"]:
        md += [f"![]({Path(subscore_result['path']).name})", ""]
    md += ["**Interpretation:** " + subscore_result["interpretation"], ""]

    report_path = out_dir / f"{city}_review_4.5_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    logger.info(f"Review analysis report written to {report_path}")
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run section 4.5 review & demand-side analysis for a city.")
    parser.add_argument("city", help="City key (must already have processed/enriched data)")
    args = parser.parse_args()
    run_review_analysis(args.city)