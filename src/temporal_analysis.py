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
logger = logging.getLogger("temporal_analysis")
sns.set_style("whitegrid")

ROOT = Path(__file__).resolve().parent.parent

def analyze_price_seasonality(calendar_df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    cal = calendar_df.copy()
    cal["date"] = pd.to_datetime(cal["date"], errors="coerce")
    cal["month"] = cal["date"].dt.month
    cal["month_name"] = cal["date"].dt.month_name()

    has_real_price = "price" in cal.columns and cal["price"].notna().any()
    fig, ax = plt.subplots(figsize=(10, 5))

    if has_real_price:
        monthly = cal.groupby(["month", "month_name"], as_index=False)["price"].median().sort_values("month")
        ax.plot(monthly["month_name"].str[:3], monthly["price"], marker="o", color="darkgreen")
        ax.set_title(f"{city.title()}: Median Price by Month (real calendar pricing)")
        peak, trough = monthly.loc[monthly["price"].idxmax(), "month_name"], monthly.loc[monthly["price"].idxmin(), "month_name"]
        pct_swing = (monthly["price"].max() - monthly["price"].min()) / monthly["price"].min() * 100
        interpretation = (
            f"Median price peaks in **{peak}**, troughs in **{trough}**, a {pct_swing:.1f}% swing. "
            f"**For a host**, this is a concrete calendar to act on: pricing should ramp up ahead of {peak} "
            f"(not during it -- by the time demand visibly spikes, competitors have often already adjusted) and "
            f"can be relaxed or paired with longer-stay discounts around {trough} to protect occupancy during "
            f"the slow period rather than leaving the calendar empty at a stale rate. **For an investor "
            f"modeling returns**, a {pct_swing:.1f}% swing means annual revenue projections built on a single "
            f"average nightly rate will be systematically wrong -- monthly granularity is needed for realistic "
            f"cash-flow modeling, especially for seasonal financing/covenant purposes. **For the platform**, "
            f"this seasonal pattern is a natural trigger for proactively surfacing pricing-tool nudges to hosts "
            f"a few weeks ahead of {peak}, when the revenue upside from action is highest."
        )
        metric_used = "real_daily_price"
    else:
        # THIS IS THE PATH YOUR NYC DATA WILL TAKE -- confirmed no price in calendar
        if not pd.api.types.is_bool_dtype(cal["available"]):
            cal["available"] = cal["available"].astype(str).str.lower().isin(["t", "true"])
        monthly = cal.groupby(["month", "month_name"], as_index=False)["available"].mean().sort_values("month")
        monthly["booking_rate"] = 1 - monthly["available"]
        ax.plot(monthly["month_name"].str[:3], monthly["booking_rate"], marker="o", color="darkorange")
        ax.set_title(f"{city.title()}: Booking Rate by Month (PRICE PROXY -- see note)")
        peak, trough = monthly.loc[monthly["booking_rate"].idxmax(), "month_name"], monthly.loc[monthly["booking_rate"].idxmin(), "month_name"]
        interpretation = (
            f"**Data limitation:** this scrape's calendar.csv has no daily price field, so true price "
            f"seasonality cannot be computed. As a proxy, booking activity peaks in **{peak}**, lowest in "
            f"**{trough}** -- plausibly correlates with price but should NOT be read as an actual price curve. "
            f"**For a host**, booking-rate seasonality is still directly actionable even without a price curve: "
            f"{peak} is when to tighten minimum-stay requirements and hold firm on rate (demand is already high "
            f"enough that discounting leaves money on the table), while {trough} is when occupancy-boosting "
            f"tactics (flexible cancellation, shorter minimum stays, modest discounts) do the most good. "
            f"**For an investor or analyst**, this is a reason to source real daily-price data (e.g. a "
            f"dynamic-pricing tool's historical export) before finalizing a revenue model -- booking rate alone "
            f"cannot support a defensible pricing assumption on its own."
        )
        metric_used = "booking_rate_proxy"

    plt.xticks(rotation=45); plt.tight_layout()
    path = out_dir / f"{city}_price_seasonality.png"
    fig.savefig(path, dpi=120); plt.close(fig)
    return {"path": str(path), "interpretation": interpretation, "metric_used": metric_used}

def analyze_review_volume_trend(reviews_df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    rev = reviews_df.copy()
    rev["date"] = pd.to_datetime(rev["date"], errors="coerce")
    rev = rev.dropna(subset=["date"])
    monthly = rev.set_index("date").resample("ME").size().reset_index(name="review_count")
    monthly = monthly[monthly["review_count"] > 0]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(monthly["date"], monthly["review_count"], color="steelblue")
    ax.set_title(f"{city.title()}: Review Volume Over Time")
    plt.tight_layout()
    path = out_dir / f"{city}_review_volume_trend.png"
    fig.savefig(path, dpi=120); plt.close(fig)

    if len(monthly) >= 12:
        recent, prior = monthly["review_count"].tail(6).mean(), monthly["review_count"].iloc[-12:-6].mean()
        pct_change = (recent - prior) / prior * 100 if prior > 0 else np.nan
        direction = "growing" if pct_change > 5 else ("declining" if pct_change < -5 else "roughly flat")
        interpretation = (
            f"Review volume is **{direction}** -- recent 6mo avg {recent:.0f}/month vs. prior 6mo {prior:.0f} "
            f"({pct_change:+.1f}%). Note: a slowdown in the final 1-2 months of any scrape is often a "
            f"scrape-recency artifact, not real decline. "
            + (
                f"**For an investor**, sustained growth in review volume is one of the better available proxies "
                f"for actual market growth in guest demand -- it supports a more bullish assumption in a "
                f"multi-year revenue projection, though it should be cross-checked against listing-count growth "
                f"(more reviews could simply mean more listings, not more demand per listing). **For the "
                f"platform**, growing review volume is a leading indicator that supply/support infrastructure "
                f"(customer service capacity, payment processing volume, trust & safety review queues) should "
                f"scale ahead of it, not react to it after the fact."
                if direction == "growing" else
                f"**For an investor**, a declining trend (if it holds beyond the recency-artifact window noted "
                f"above) is a reason to discount forward revenue projections rather than extrapolating past "
                f"growth -- worth investigating whether this reflects market-wide softening or reallocation to "
                f"competing platforms. **For the platform**, a real decline (not just scrape-recency noise) "
                f"would justify examining whether host acquisition/retention or guest-demand-generation "
                f"marketing needs reinvestment in this market specifically."
                if direction == "declining" else
                f"**For an investor**, a flat trend suggests this market has reached a demand plateau -- "
                f"revenue growth here is more likely to come from price/occupancy optimization on existing "
                f"supply than from underlying market expansion. **For the platform**, a mature, flat market is "
                f"typically lower-risk but also lower-growth; resource allocation may be better spent on markets "
                f"still showing acceleration."
            )
        )
    else:
        interpretation = "Fewer than 12 months of review data -- not enough history for a reliable trend."
    return {"path": str(path), "interpretation": interpretation}

def analyze_host_tenure_pricing(df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    valid = df.dropna(subset=["host_tenure_years", "price"]).copy()
    bins, labels = [0, 1, 2, 5, 100], ["<1 year", "1-2 years", "2-5 years", "5+ years"]
    valid["tenure_bucket"] = pd.cut(valid["host_tenure_years"], bins=bins, labels=labels, include_lowest=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.boxplot(data=valid, x="tenure_bucket", y="price", ax=ax, showfliers=False, order=labels)
    plt.tight_layout()
    path = out_dir / f"{city}_price_by_host_tenure.png"
    fig.savefig(path, dpi=120); plt.close(fig)

    medians = valid.groupby("tenure_bucket", observed=True)["price"].median()
    correlation = valid["host_tenure_years"].corr(valid["price"])
    newest, oldest = medians.index[0], medians.index[-1]
    pct_diff = (medians.iloc[-1] - medians.iloc[0]) / medians.iloc[0] * 100 if medians.iloc[0] else np.nan

    # Check whether the bucketed comparison and the linear correlation
    # actually agree before asserting a causal-sounding claim -- caught this
    # as a real bug: my first version asserted "experienced hosts price at a
    # premium" based on the bucket difference alone, while the correlation
    # for the same data was actually negative. Silently picking whichever
    # number tells the cleaner story would misrepresent the data.
    bucket_pos, bucket_neg = pct_diff > 5, pct_diff < -5
    corr_pos, corr_neg = correlation > 0.1, correlation < -0.1
    conflict = (bucket_pos and corr_neg) or (bucket_neg and corr_pos)
    agree = (bucket_pos and corr_pos) or (bucket_neg and corr_neg)

    if conflict:
        note = (f"**Note: the bucketed comparison and correlation disagree** ({oldest} shows "
                f"{abs(pct_diff):.1f}% {'higher' if pct_diff>0 else 'lower'} price, but r={correlation:.3f} "
                f"points the opposite way) -- the relationship isn't simply linear; treat any tenure-pricing "
                f"claim as tentative.")
    elif agree:
        note = (f"Both signals agree: tenure and price move together (r={correlation:.3f}), consistent with "
                f"experienced hosts pricing at a premium, though correlation doesn't establish causation.")
    else:
        note = f"Neither signal (r={correlation:.3f}) shows a strong relationship -- tenure isn't a meaningful pricing driver here."

    interpretation = (f"Median price for **{oldest}** (${medians.iloc[-1]:.0f}) is {abs(pct_diff):.1f}% "
                       f"{'higher' if pct_diff>0 else 'lower'} than **{newest}** (${medians.iloc[0]:.0f}). " + note)

    if conflict:
        action_note = (
            " **For a new host**, this means tenure alone is not a reliable pricing benchmark to copy from "
            "established hosts -- price based on your specific property's merits (photos, amenities, reviews "
            "once you have them) rather than assuming \"charge more once I've been hosting longer\" is the right "
            "playbook here."
        )
    elif agree:
        action_note = (
            " **For a new host**, this is a legitimate reason to price conservatively at launch and raise rates "
            "gradually as tenure (and the review history/reputation that comes with it) builds -- undercutting "
            "the market initially to accumulate reviews faster, then trending toward the tenure-linked premium "
            "once established. **For an investor**, an established host's higher achievable price is a real "
            "asset when acquiring an existing listing with tenure/review history attached, not just the "
            "physical property."
        )
    else:
        action_note = (
            " **For a new host**, this is reassuring: you're not structurally disadvantaged on pricing just for "
            "being new -- competitive pricing should focus on property quality and guest experience rather than "
            "waiting out a tenure penalty that doesn't really exist in this market."
        )

    interpretation += action_note
    return {"path": str(path), "correlation": round(float(correlation), 3), "interpretation": interpretation}

def analyze_minimum_nights_seasonality(calendar_df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    cal = calendar_df.copy()
    if "minimum_nights" not in cal.columns:
        return {"path": None, "interpretation": "minimum_nights not available in calendar data."}

    cal["date"] = pd.to_datetime(cal["date"], errors="coerce")
    cal["month"], cal["month_name"] = cal["date"].dt.month, cal["date"].dt.month_name()
    monthly = cal.groupby(["month", "month_name"], as_index=False)["minimum_nights"].median().sort_values("month")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(monthly["month_name"].str[:3], monthly["minimum_nights"], color="slateblue")
    plt.xticks(rotation=45); plt.tight_layout()
    path = out_dir / f"{city}_minimum_nights_seasonality.png"
    fig.savefig(path, dpi=120); plt.close(fig)

    tightest = monthly.loc[monthly["minimum_nights"].idxmax(), "month_name"]
    loosest = monthly.loc[monthly["minimum_nights"].idxmin(), "month_name"]
    spread = monthly["minimum_nights"].max() - monthly["minimum_nights"].min()

    interpretation = (
        "Minimum-night requirements are essentially flat across the year -- not used as a seasonal lever here. "
        "**For a host**, this means adjusting minimum stay isn't part of the local competitive playbook for "
        "managing demand -- rate changes, not stay-length changes, are the lever the market actually uses, so "
        "that's where pricing effort is better spent."
        if spread < 0.5 else
        f"Requirements are tightest in **{tightest}**, loosest in **{loosest}** ({spread:.1f}-night spread) -- "
        f"hosts commonly raise minimum stays during high-demand periods to filter for longer, lower-turnover "
        f"bookings and reduce cleaning/turnover overhead exactly when demand doesn't require short stays to "
        f"stay booked. **For a host**, this is a directly copyable tactic: raising minimum nights ahead of "
        f"**{tightest}** captures the same revenue with fewer turnovers, while loosening around **{loosest}** "
        f"opens the calendar to shorter, more flexible bookings when longer-stay demand alone won't fill it. "
        f"**For an investor modeling operating costs**, minimum-stay seasonality directly affects cleaning and "
        f"turnover cost assumptions -- a property professionally managed to this pattern will have materially "
        f"lower per-booking overhead during peak months than one held to a flat minimum-stay policy year-round."
    )
    return {"path": str(path), "interpretation": interpretation}

def run_temporal_analysis(city: str) -> Path:
    processed_dir = ROOT / "data" / "processed" / city
    interim_dir = ROOT / "data" / "interim" / city
    out_dir = ROOT / "reports" / "temporal" / city
    out_dir.mkdir(parents=True, exist_ok=True)

    listings = pd.read_csv(processed_dir / f"{city}_master_enriched.csv", low_memory=False)
    if "_is_invalid_record" in listings.columns:
        listings = listings[~listings["_is_invalid_record"]].copy()

    calendar = pd.read_csv(interim_dir / "calendar_clean.csv", low_memory=False)
    reviews_path = interim_dir / "reviews_clean.csv"
    reviews = pd.read_csv(reviews_path, low_memory=False) if reviews_path.exists() \
        else pd.read_csv(ROOT / "data" / "raw" / city / "reviews.csv", low_memory=False)

    logger.info("Analyzing price seasonality...")
    price_result = analyze_price_seasonality(calendar, city, out_dir)

    logger.info("Analyzing review volume trend...")
    review_result = analyze_review_volume_trend(reviews, city, out_dir)

    logger.info("Analyzing host tenure vs pricing...")
    tenure_result = analyze_host_tenure_pricing(listings, city, out_dir)

    logger.info("Analyzing minimum night seasonality...")
    min_nights_result = analyze_minimum_nights_seasonality(calendar, city, out_dir)

    md = [f"# Temporal & Seasonal Trends -- {city.title()} (Section 4.3)", ""]
    md += ["## 4.3.1 Price Seasonality", f"![]({Path(price_result['path']).name})", "",
           "**Interpretation:** " + price_result["interpretation"], ""]
    md += ["## 4.3.2 Review Volume Trend", f"![]({Path(review_result['path']).name})", "",
           "**Interpretation:** " + review_result["interpretation"], ""]
    md += ["## 4.3.3 Host Tenure vs. Pricing", f"![]({Path(tenure_result['path']).name})", "",
           "**Interpretation:** " + tenure_result["interpretation"], ""]
    md += ["## 4.3.4 Minimum Night Policy Seasonality", ""]
    if min_nights_result["path"]:
        md += [f"![]({Path(min_nights_result['path']).name})", ""]
    md += ["**Interpretation:** " + min_nights_result["interpretation"], ""]

    report_path = out_dir / f"{city}_temporal_4.3_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    logger.info(f"Temporal analysis report written to {report_path}")
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run section 4.3 temporal analysis for a city.")
    parser.add_argument("city", help="City key (must already have processed/enriched data)")
    args = parser.parse_args()
    run_temporal_analysis(args.city)