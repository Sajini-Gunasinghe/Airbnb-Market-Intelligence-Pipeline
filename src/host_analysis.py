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
logger = logging.getLogger("host_analysis")
sns.set_style("whitegrid")

ROOT = Path(__file__).resolve().parent.parent

def segment_hosts_by_portfolio(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    """
    Segments by ACTUAL listing count observed in THIS dataset, not the
    pre-computed calculated_host_listings_count field -- that Inside Airbnb
    field can reflect a host's full platform-wide portfolio (including
    listings outside this city/scrape), which would misclassify a host based
    on activity we can't actually see here.
    """
    host_counts = df.groupby("host_id").size().rename("n_listings_in_dataset")
    df = df.merge(host_counts, on="host_id")

    def _segment(n):
        if n == 1: return "Single-listing"
        elif n <= 5: return "Multi-listing (2-5)"
        else: return "Commercial (6+)"

    df["host_segment"] = df["n_listings_in_dataset"].apply(_segment)
    segment_order = ["Single-listing", "Multi-listing (2-5)", "Commercial (6+)"]
    host_segment_counts = df.drop_duplicates("host_id")["host_segment"].value_counts().reindex(segment_order).fillna(0)
    listing_segment_counts = df["host_segment"].value_counts().reindex(segment_order).fillna(0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    host_segment_counts.plot(kind="bar", ax=axes[0], color="steelblue")
    axes[0].set_title(f"{city.title()}: Number of HOSTS by Segment")
    listing_segment_counts.plot(kind="bar", ax=axes[1], color="darkorange")
    axes[1].set_title(f"{city.title()}: Number of LISTINGS by Segment")
    plt.tight_layout()
    path = out_dir / f"{city}_host_segments.png"
    fig.savefig(path, dpi=120); plt.close(fig)

    pct_hosts_commercial = host_segment_counts["Commercial (6+)"] / host_segment_counts.sum() * 100
    pct_listings_commercial = listing_segment_counts["Commercial (6+)"] / listing_segment_counts.sum() * 100
    interpretation = (
        f"Commercial operators (6+ listings) are only {pct_hosts_commercial:.1f}% of hosts but control "
        f"{pct_listings_commercial:.1f}% of listings -- counting hosts alone understates how concentrated supply "
        f"actually is. **For platform policy/regulatory-affairs teams**, this is the number that matters when a "
        f"city proposes host-based caps (e.g. \"one listing per host\") vs. listing-based caps -- a host-based "
        f"cap looks lenient on paper but would remove a disproportionate share of actual inventory here. "
        f"**For an investor evaluating a commercial-scale acquisition**, this tells you how much company you'd "
        f"have: a market already dominated by professional operators has more competitive pricing pressure but "
        f"also more established demand and easier access to a proven playbook. **For an individual single-"
        f"listing host**, this signals whether you're competing against hobbyists or against professionally "
        f"managed portfolios with dynamic pricing tools -- the latter is a materially harder market to win price "
        f"wars in."
    )
    return {"path": str(path), "df_with_segment": df, "interpretation": interpretation}

def compare_pricing_by_host_segment(df_with_segment: pd.DataFrame, city: str, out_dir: Path) -> dict:
    valid = df_with_segment.dropna(subset=["price", "host_segment"])
    segment_order = ["Single-listing", "Multi-listing (2-5)", "Commercial (6+)"]

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.boxplot(data=valid, x="host_segment", y="price", order=segment_order, ax=ax, showfliers=False)
    plt.tight_layout()
    path = out_dir / f"{city}_price_by_host_segment.png"
    fig.savefig(path, dpi=120); plt.close(fig)

    # Quartile coefficient of dispersion, NOT std/mean CV -- see caught bug below
    stats = valid.groupby("host_segment", observed=True)["price"].agg(
        median="median", std="std", mean="mean",
        q1=lambda s: s.quantile(0.25), q3=lambda s: s.quantile(0.75),
    )
    stats["cv"] = (stats["std"] / stats["mean"]).round(3)
    stats["quartile_cv"] = ((stats["q3"] - stats["q1"]) / (stats["q3"] + stats["q1"])).round(3)
    stats = stats.reindex(segment_order)

    highest_median_segment = stats["median"].idxmax()
    most_consistent_segment = stats["quartile_cv"].idxmin()
    interpretation = (
        f"**{highest_median_segment}** hosts have the highest median price (${stats.loc[highest_median_segment,'median']:.0f}). "
        f"**{most_consistent_segment}** hosts show the most consistent pricing (quartile dispersion = "
        f"{stats.loc[most_consistent_segment,'quartile_cv']:.2f}). **For a new host deciding how to price**, the "
        f"low dispersion in {most_consistent_segment} suggests that segment has converged on a fairly "
        f"predictable rate band -- pricing far outside it is more likely to look like a mistake than a "
        f"differentiator, whereas segments with wider dispersion have more room for a deliberate premium or "
        f"discount positioning. **For an investor comparing segments**, the segment with both the highest "
        f"median AND low dispersion (if that's the same segment) is the safer bet -- high average returns "
        f"without needing to guess where in a wide range you'll land; a high-median but high-dispersion segment "
        f"is a bet on being above-average within it, not just being in it. **For the platform's pricing-"
        f"guidance tooling**, segments with tight dispersion are where an algorithmic price suggestion would be "
        f"most trusted by hosts, since it's closer to what the market has already converged on."
    )
    return {"path": str(path), "stats": stats.round(2), "interpretation": interpretation}

def analyze_superhost_performance(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    valid = df.dropna(subset=["host_is_superhost"]).copy()

    # Inside Airbnb stores this as 't'/'f' strings, not Python booleans --
    # confirmed against actual project data. Comparing `True in index`
    # against a string-valued column silently matches nothing, producing an
    # empty result with NO error raised.
    if not pd.api.types.is_bool_dtype(valid["host_is_superhost"]):
        valid["host_is_superhost"] = valid["host_is_superhost"].astype(str).str.lower().isin(["t", "true"])

    performance_cols = [c for c in ["occupancy_rate", "review_scores_rating", "estimated_revenue_platform"] if c in valid.columns]

    fig, axes = plt.subplots(1, len(performance_cols), figsize=(5*len(performance_cols), 5))
    if len(performance_cols) == 1: axes = [axes]
    for ax, col in zip(axes, performance_cols):
        sns.boxplot(data=valid, x="host_is_superhost", y=col, ax=ax, showfliers=False)
        ax.set_title(col.replace("_"," ").title())
    plt.tight_layout()
    path = out_dir / f"{city}_superhost_performance.png"
    fig.savefig(path, dpi=120); plt.close(fig)

    summary = valid.groupby("host_is_superhost", observed=True)[performance_cols].median()
    lines = []
    for col in performance_cols:
        if True in summary.index and False in summary.index:
            super_val, non_super_val = summary.loc[True, col], summary.loc[False, col]
            if pd.isna(super_val) or pd.isna(non_super_val):
                continue
            if non_super_val == 0:
                # % change undefined against a zero baseline -- report absolute value
                # instead of silently printing "nan%"
                lines.append(f"{col}: superhosts {super_val:.3f} vs. non-superhosts {non_super_val:.3f} (absolute)")
            else:
                pct_diff = (super_val - non_super_val) / non_super_val * 100
                lines.append(f"{col}: superhosts {'+' if pct_diff>0 else ''}{pct_diff:.1f}%")
    if not lines:
        lines = ["insufficient data to compare"]

    response_rate_note = ""
    if "host_response_rate" in valid.columns:
        rr_valid = valid.dropna(subset=["host_response_rate"])
        rr_valid = rr_valid[rr_valid["host_response_rate"] >= 0]  # exclude section 3.2's -1 sentinel
        if len(rr_valid) > 10 and "occupancy_rate" in rr_valid.columns:
            rr_corr = rr_valid["host_response_rate"].corr(rr_valid["occupancy_rate"])
            response_rate_note = f" Response rate correlates with occupancy at r={rr_corr:.3f}."

    interpretation = ("Superhost deltas: " + "; ".join(lines) + "." + response_rate_note +
                       " Note: correlational, not causal -- superhost status is partly AWARDED for good "
                       "performance, so this isn't proof the badge itself causes better outcomes. "
                       "**For the platform**, if these deltas are meaningfully positive, it validates continued "
                       "investment in the Superhost program (badge visibility, search-ranking boost) as a "
                       "quality-signaling mechanism that benefits guests; if they're small or mixed, it's a "
                       "signal the qualification bar may need recalibrating so the badge stays a meaningful "
                       "differentiator. **For a host near the Superhost threshold**, a large positive delta here "
                       "is a concrete business case for investing the extra effort (faster responses, fewer "
                       "cancellations) needed to qualify. **For a guest/market-participant reading this**, a "
                       "positive occupancy delta suggests Superhost status is a reasonable heuristic for booking "
                       "confidence when other signals are limited, though it shouldn't be the only one relied on.")
    return {"path": str(path), "summary": summary.round(3), "interpretation": interpretation}

def analyze_market_concentration(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    # TWO different orderings needed: Lorenz/Gini requires ASCENDING
    # (smallest host first); the "top X%" table requires DESCENDING.
    host_counts_desc = df.groupby("host_id").size().sort_values(ascending=False)
    host_counts_asc = host_counts_desc.sort_values(ascending=True)

    n_hosts = len(host_counts_asc)
    total_listings = host_counts_asc.sum()
    cum_hosts_pct = np.arange(1, n_hosts + 1) / n_hosts
    cum_listings_pct = host_counts_asc.cumsum().values / total_listings

    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2.0 renamed trapz
    gini = 1 - 2 * trapezoid_fn(cum_listings_pct, cum_hosts_pct)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(cum_hosts_pct*100, cum_listings_pct*100, color="crimson", linewidth=2, label="Lorenz curve")
    ax.plot([0,100],[0,100], color="gray", linestyle="--", label="Perfect equality")
    ax.fill_between(cum_hosts_pct*100, cum_listings_pct*100, cum_hosts_pct*100, alpha=0.15, color="crimson")
    ax.set_title(f"{city.title()}: Market Concentration (Gini = {gini:.3f})")
    ax.legend()
    plt.tight_layout()
    path = out_dir / f"{city}_market_concentration_lorenz.png"
    fig.savefig(path, dpi=120); plt.close(fig)

    thresholds = [0.01, 0.05, 0.10, 0.20]
    concentration_table = {}
    for t in thresholds:
        n_top = max(1, int(n_hosts * t))
        pct = host_counts_desc.head(n_top).sum() / total_listings * 100
        concentration_table[f"top_{int(t*100)}pct_hosts"] = round(pct, 1)

    gini_label = "highly concentrated" if gini > 0.5 else ("moderately concentrated" if gini > 0.3 else "relatively even")
    interpretation = (
        f"Gini = {gini:.3f} -- **{gini_label}**. Top 1% of hosts control {concentration_table['top_1pct_hosts']}%, "
        f"top 10% control {concentration_table['top_10pct_hosts']}% of all listings. "
        + (
            "**For regulators and city policymakers**, high concentration like this is exactly the pattern that "
            "prompts \"commercial operator\" legislation distinct from casual home-sharing rules -- a small "
            "number of accounts controlling this much inventory looks more like an unlicensed hotel operation "
            "than the peer-to-peer home-sharing the platform is often marketed as, and is a common target for "
            "stricter permitting requirements. **For an investor**, high concentration means the market has "
            "already been substantially consolidated by professional operators with negotiating power (cleaning "
            "vendors, dynamic pricing tools, portfolio-level marketing) that a single new entrant can't easily "
            "replicate -- entering here likely means partnering with or emulating an existing large operator "
            "rather than competing as an independent. **For the platform**, concentration risk cuts both ways: "
            "top hosts are valuable (reliable supply, professional standards) but also a business risk if a "
            "handful of accounts control enough inventory that losing them to a competitor materially dents "
            "local supply."
            if gini > 0.5 else
            "**For regulators**, this is a more genuinely peer-to-peer market -- broad-based home-sharing rules "
            "are less likely to be seen as regulatory workaround for de facto hotels here. **For an investor**, "
            "lower concentration means less entrenched competition from professional operators, but also less "
            "evidence of a proven playbook to copy -- more of the market's success factors are idiosyncratic to "
            "individual hosts rather than replicable at scale. **For the platform**, this is a healthier supply "
            "base from a concentration-risk standpoint -- no single host's departure meaningfully affects local "
            "inventory."
        )
    )
    return {"path": str(path), "gini": round(float(gini), 3), "concentration_table": concentration_table, "interpretation": interpretation}

def run_host_analysis(city: str) -> Path:
    processed_dir = ROOT / "data" / "processed" / city
    out_dir = ROOT / "reports" / "host" / city
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_dir / f"{city}_master_enriched.csv", low_memory=False)
    if "_is_invalid_record" in df.columns:
        n_before = len(df)
        df = df[~df["_is_invalid_record"]].copy()
        logger.info(f"Excluded {n_before - len(df)} flagged-invalid record(s) from host analysis.")

    logger.info("Segmenting hosts by portfolio size...")
    segment_result = segment_hosts_by_portfolio(df, city, out_dir)
    df_with_segment = segment_result["df_with_segment"]

    logger.info("Comparing pricing by host segment...")
    pricing_result = compare_pricing_by_host_segment(df_with_segment, city, out_dir)

    logger.info("Analyzing superhost/response rate performance...")
    performance_result = analyze_superhost_performance(df, city, out_dir)

    logger.info("Analyzing market concentration...")
    concentration_result = analyze_market_concentration(df, city, out_dir)

    md = [f"# Host & Supply-Side Analysis -- {city.title()} (Section 4.4)", ""]
    md += ["## 4.4.1 Host Portfolio Segmentation", f"![]({Path(segment_result['path']).name})", "",
           "**Interpretation:** " + segment_result["interpretation"], ""]
    md += ["## 4.4.2 Pricing by Host Segment", f"![]({Path(pricing_result['path']).name})", "",
           pricing_result["stats"].to_markdown(), "",
           "**Interpretation:** " + pricing_result["interpretation"], ""]
    md += ["## 4.4.3 Superhost / Response Rate vs. Performance", f"![]({Path(performance_result['path']).name})", "",
           "**Interpretation:** " + performance_result["interpretation"], ""]
    md += ["## 4.4.4 Market Supply Concentration", f"![]({Path(concentration_result['path']).name})", "",
           f"Gini coefficient: **{concentration_result['gini']}**", "",
           "**Interpretation:** " + concentration_result["interpretation"], ""]

    report_path = out_dir / f"{city}_host_4.4_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    logger.info(f"Host analysis report written to {report_path}")
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run section 4.4 host/supply-side analysis for a city.")
    parser.add_argument("city", help="City key (must already have processed/enriched data)")
    args = parser.parse_args()
    run_host_analysis(args.city)