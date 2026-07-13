from __future__ import annotations

import argparse
import ast
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler, normalize

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("recommendation_system")

ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# Amenities parsing
# =============================================================================

def parse_amenities(raw) -> list:
    """
    Inside Airbnb's amenities column is a JSON array serialized as a string
    (e.g. '["Wifi", "Kitchen", "Free parking on premises"]'), but real-world
    exports occasionally have malformed quoting that breaks strict json.loads
    -- ast.literal_eval and a manual bracket-strip are tried as fallbacks
    rather than dropping the row's amenity signal entirely.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    if isinstance(raw, list):
        return [str(a).strip() for a in raw]
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(a).strip() for a in parsed]
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return [str(a).strip() for a in parsed]
    except Exception:
        pass
    cleaned = str(raw).strip("[]")
    return [a.strip(' "\'') for a in cleaned.split(",") if a.strip(' "\'')]


# =============================================================================
# Content-based recommender
# =============================================================================

class ListingRecommender:
    """
    Content-based recommender combining three feature blocks into one vector
    space per listing:
      1. TEXT   -- TF-IDF over name + description + neighborhood_overview
      2. AMENITIES -- multi-hot encoding of the parsed amenities list
      3. STRUCTURED -- scaled numeric features (price, bedrooms, accommodates,
         bathrooms, review_scores_rating) + one-hot room_type

    Each block is L2-normalized per row before weighting, so no block
    dominates purely because it has more raw dimensions (amenities can have
    hundreds of unique terms; structured features have a handful) -- without
    this, cosine similarity would be almost entirely driven by whichever
    block happens to have the most columns.
    """

    STRUCTURED_NUMERIC_COLS = ["price", "bedrooms", "accommodates", "bathrooms", "review_scores_rating"]

    def __init__(self, text_weight: float = 0.40, amenity_weight: float = 0.35, structured_weight: float = 0.25):
        self.text_weight = text_weight
        self.amenity_weight = amenity_weight
        self.structured_weight = structured_weight
        self.df = None
        self.combined = None
        self.tfidf = None
        self.mlb = None
        self.scaler = None
        self.room_type_categories = None

    def fit(self, df: pd.DataFrame) -> "ListingRecommender":
        self.df = df.reset_index(drop=True).copy()

        # --- Text block ---
        text_corpus = (
            self.df.get("name", pd.Series([""] * len(self.df))).fillna("") + ". "
            + self.df.get("description", pd.Series([""] * len(self.df))).fillna("") + " "
            + self.df.get("neighborhood_overview", pd.Series([""] * len(self.df))).fillna("")
        )
        self.tfidf = TfidfVectorizer(max_features=3000, stop_words="english", ngram_range=(1, 2), min_df=2)
        text_matrix = self.tfidf.fit_transform(text_corpus)

        # --- Amenities block ---
        amenity_lists = self.df.get("amenities", pd.Series([[]] * len(self.df))).apply(parse_amenities)
        self.mlb = MultiLabelBinarizer()
        amenity_matrix = sparse.csr_matrix(self.mlb.fit_transform(amenity_lists).astype(float))

        # --- Structured block ---
        available_numeric = [c for c in self.STRUCTURED_NUMERIC_COLS if c in self.df.columns]
        structured_df = self.df[available_numeric].apply(lambda s: s.fillna(s.median()))
        self.scaler = StandardScaler()
        structured_scaled = self.scaler.fit_transform(structured_df) if available_numeric else np.empty((len(self.df), 0))

        room_type_series = self.df.get("room_type", pd.Series(["Unknown"] * len(self.df))).fillna("Unknown")
        room_dummies = pd.get_dummies(room_type_series, prefix="room_type")
        self.room_type_categories = room_dummies.columns.tolist()

        structured_full = np.hstack([structured_scaled, room_dummies.values.astype(float)])
        structured_matrix = sparse.csr_matrix(structured_full)

        # Normalize each block to unit L2 norm per row, then apply weights
        text_matrix = normalize(text_matrix) * self.text_weight
        amenity_matrix = normalize(amenity_matrix) * self.amenity_weight
        structured_matrix = normalize(structured_matrix) * self.structured_weight

        self.combined = sparse.hstack([text_matrix, amenity_matrix, structured_matrix]).tocsr()
        self._id_to_idx = {lid: i for i, lid in enumerate(self.df["id"])}
        self._available_numeric = available_numeric
        return self

    def recommend_similar(self, listing_id, top_n: int = 5, exclude_same_host: bool = True) -> pd.DataFrame:
        """Item-to-item recommendations: 'guests who liked this listing might also like...'"""
        idx = self._id_to_idx.get(listing_id)
        if idx is None:
            raise ValueError(f"listing_id {listing_id} not found in fitted data.")

        sims = cosine_similarity(self.combined[idx], self.combined).flatten()
        sims[idx] = -1
        if exclude_same_host and "host_id" in self.df.columns:
            same_host = (self.df["host_id"] == self.df.loc[idx, "host_id"]).values
            sims[same_host] = -1

        top_idx = np.argsort(sims)[::-1][:top_n]
        result_cols = [c for c in ["id", "name", "room_type", "neighbourhood_cleansed", "price", "review_scores_rating"] if c in self.df.columns]
        result = self.df.iloc[top_idx][result_cols].copy()
        result["similarity"] = sims[top_idx].round(3)
        return result.reset_index(drop=True)

    def recommend_from_preferences(self, preferences: dict, top_n: int = 5) -> pd.DataFrame:
        """
        Builds a synthetic query vector from STATED preferences instead of an
        existing listing -- this is the cold-start path for a brand-new user
        with no booking/interaction history: their stated preferences
        substitute for a listing's own attributes in the same feature space.

        preferences supports:
          keywords: str -- free-text description of what they want
          amenities: list[str] -- desired amenities
          room_type: str -- hard filter
          price_range: (low, high) -- hard filter
          min_bedrooms: int -- hard filter
        """
        text_query = preferences.get("keywords", "")
        text_vec = normalize(self.tfidf.transform([text_query])) * self.text_weight

        amenity_query = preferences.get("amenities", [])
        known_amenities = [a for a in amenity_query if a in self.mlb.classes_]
        amenity_vec = normalize(sparse.csr_matrix(self.mlb.transform([known_amenities]).astype(float))) * self.amenity_weight

        # Structured query vector: use the midpoint of price_range (or overall
        # median if not given), min_bedrooms (or overall median), median
        # review score (neutral assumption -- a new user has no basis to
        # prefer a specific score, so we don't bias toward or against it),
        # and a one-hot for the requested room_type.
        query_row = {}
        for col in self._available_numeric:
            if col == "price" and "price_range" in preferences:
                lo, hi = preferences["price_range"]
                query_row[col] = (lo + hi) / 2
            elif col == "bedrooms" and "min_bedrooms" in preferences:
                query_row[col] = preferences["min_bedrooms"]
            else:
                query_row[col] = self.df[col].median()
        structured_query = self.scaler.transform(pd.DataFrame([query_row])[self._available_numeric]) if self._available_numeric else np.empty((1, 0))

        room_type_query = np.zeros(len(self.room_type_categories))
        requested_room_type = preferences.get("room_type")
        if requested_room_type is not None:
            col_name = f"room_type_{requested_room_type}"
            if col_name in self.room_type_categories:
                room_type_query[self.room_type_categories.index(col_name)] = 1.0

        structured_full_query = np.hstack([structured_query, room_type_query.reshape(1, -1)])
        structured_vec = normalize(sparse.csr_matrix(structured_full_query)) * self.structured_weight

        combined_query = sparse.hstack([text_vec, amenity_vec, structured_vec]).tocsr()

        mask = np.ones(len(self.df), dtype=bool)
        if "price_range" in preferences and "price" in self.df.columns:
            lo, hi = preferences["price_range"]
            mask &= self.df["price"].between(lo, hi).fillna(False).values
        if "room_type" in preferences and "room_type" in self.df.columns:
            mask &= (self.df["room_type"] == preferences["room_type"]).values
        if "min_bedrooms" in preferences and "bedrooms" in self.df.columns:
            mask &= (self.df["bedrooms"].fillna(0) >= preferences["min_bedrooms"]).values

        if mask.sum() < top_n:
            logger.warning("Hard filters too strict for this city's inventory -- relaxing to full candidate pool.")
            mask = np.ones(len(self.df), dtype=bool)

        sims = cosine_similarity(combined_query, self.combined).flatten()
        sims_masked = np.where(mask, sims, -1)
        top_idx = np.argsort(sims_masked)[::-1][:top_n]

        result_cols = [c for c in ["id", "name", "room_type", "neighbourhood_cleansed", "price", "review_scores_rating"] if c in self.df.columns]
        result = self.df.iloc[top_idx][result_cols].copy()
        result["similarity"] = sims_masked[top_idx].round(3)
        return result.reset_index(drop=True)


# =============================================================================
# Collaborative filtering: feasibility exploration
# =============================================================================

def demonstrate_collaborative_filtering(reviews_df: pd.DataFrame, city: str, out_dir: Path) -> dict:
    """
    Explores THREE distinct collaborative-filtering paradigms against this
    dataset's actual reviewer/listing interaction structure (reviews.csv as
    an implicit "reviewer stayed at listing" signal), rather than treating
    one narrow demo as representative of "collaborative filtering" broadly:

      1. ITEM-BASED CF ("guests who booked X also booked Y") -- similarity
         between listings based on shared reviewers.
      2. USER-BASED CF ("guests similar to you booked...") -- similarity
         between reviewers based on shared listings.
      3. MODEL-BASED CF (matrix factorization / latent factors, e.g. SVD,
         ALS) -- doesn't need explicit item-item or user-user similarity,
         but its viability depends on overall interaction MATRIX DENSITY,
         which is computed here directly rather than assumed.

    All three share the same underlying limitation in this data: reviews.csv
    carries no explicit rating in this file (aggregate rating lives only on
    listings.csv), and represents only the subset of guests who left a
    public review, not real booking/interaction history.
    """
    reviews = reviews_df.dropna(subset=["listing_id", "reviewer_id"]).copy()

    interactions_per_reviewer = reviews.groupby("reviewer_id")["listing_id"].nunique()
    multi_listing_reviewers = interactions_per_reviewer[interactions_per_reviewer > 1]
    pct_multi = len(multi_listing_reviewers) / len(interactions_per_reviewer) * 100 if len(interactions_per_reviewer) else 0

    # Overall matrix density -- the metric that determines MODEL-BASED CF
    # (matrix factorization) feasibility, computed over the FULL
    # reviewer x listing matrix (not just the multi-listing subset used for
    # the item/user similarity demos below).
    n_reviewers_total = reviews["reviewer_id"].nunique()
    n_listings_total = reviews["listing_id"].nunique()
    n_interactions = len(reviews.drop_duplicates(subset=["reviewer_id", "listing_id"]))
    matrix_density_pct = (n_interactions / (n_reviewers_total * n_listings_total) * 100) if (n_reviewers_total and n_listings_total) else 0

    sparsity_note = (
        f"{n_reviewers_total} unique reviewers x {n_listings_total} unique listings in this city's review "
        f"history -- {n_interactions} actual reviewer-listing interactions, a matrix density of "
        f"{matrix_density_pct:.4f}%. Of those reviewers, only {len(multi_listing_reviewers)} ({pct_multi:.2f}%) "
        f"reviewed more than one listing (the minimum needed for ANY collaborative signal, item- or user-based)."
    )

    if len(multi_listing_reviewers) < 5:
        return {
            "path": None,
            "n_reviewers": int(n_reviewers_total), "n_multi_listing_reviewers": int(len(multi_listing_reviewers)),
            "matrix_density_pct": round(float(matrix_density_pct), 6),
            "interpretation": (
                f"{sparsity_note} This is far too sparse to build any usable collaborative-filtering signal -- "
                f"item-based, user-based, and model-based approaches all fail the same way here, for the same "
                f"underlying reason. See the concept-by-concept discussion below."
            ),
        }

    relevant_reviews = reviews[reviews["reviewer_id"].isin(multi_listing_reviewers.index)]
    reviewer_idx = {r: i for i, r in enumerate(relevant_reviews["reviewer_id"].unique())}
    listing_idx = {l: i for i, l in enumerate(relevant_reviews["listing_id"].unique())}
    idx_to_listing = {i: l for l, i in listing_idx.items()}
    idx_to_reviewer = {i: r for r, i in reviewer_idx.items()}

    rows = relevant_reviews["reviewer_id"].map(reviewer_idx).values
    cols = relevant_reviews["listing_id"].map(listing_idx).values
    data = np.ones(len(relevant_reviews))
    interaction_matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(reviewer_idx), len(listing_idx)))

    # --- 1. Item-based CF: listing-listing similarity via shared reviewers ---
    item_sim = cosine_similarity(interaction_matrix.T)
    np.fill_diagonal(item_sim, 0)
    item_has_signal = item_sim.max() > 0

    # --- 2. User-based CF: reviewer-reviewer similarity via shared listings ---
    user_sim = cosine_similarity(interaction_matrix)
    np.fill_diagonal(user_sim, 0)
    user_has_signal = user_sim.max() > 0
    n_user_pairs_with_overlap = int(np.sum(user_sim > 0) / 2)  # symmetric matrix, count each pair once
    n_total_user_pairs = len(reviewer_idx) * (len(reviewer_idx) - 1) // 2

    if not item_has_signal and not user_has_signal:
        return {
            "path": None,
            "n_reviewers": int(n_reviewers_total), "n_multi_listing_reviewers": int(len(multi_listing_reviewers)),
            "matrix_density_pct": round(float(matrix_density_pct), 6),
            "interpretation": f"{sparsity_note} Even among multi-listing reviewers, no two listings share a common reviewer and no two reviewers share a common listing -- zero usable signal for either item-based or user-based CF.",
        }

    top_item_pair, top_item_sim = None, 0.0
    if item_has_signal:
        top_pair_idx = np.unravel_index(np.argmax(item_sim), item_sim.shape)
        top_item_sim = float(item_sim[top_pair_idx])
        top_item_pair = (idx_to_listing[top_pair_idx[0]], idx_to_listing[top_pair_idx[1]])

    top_user_pair, top_user_sim = None, 0.0
    if user_has_signal:
        top_pair_idx = np.unravel_index(np.argmax(user_sim), user_sim.shape)
        top_user_sim = float(user_sim[top_pair_idx])
        top_user_pair = (idx_to_reviewer[top_pair_idx[0]], idx_to_reviewer[top_pair_idx[1]])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    item_nonzero = item_sim[item_sim > 0]
    user_nonzero = user_sim[user_sim > 0]
    axes[0].hist(item_nonzero, bins=min(30, max(5, len(item_nonzero))), color="steelblue")
    axes[0].set_title("Item-Item Similarity\n(shared-reviewer based)")
    axes[0].set_xlabel("Cosine similarity")
    axes[1].hist(user_nonzero, bins=min(30, max(5, len(user_nonzero))), color="darkorange") if len(user_nonzero) else axes[1].text(0.5, 0.5, "No overlapping\nuser pairs", ha="center", va="center")
    axes[1].set_title("User-User Similarity\n(shared-listing based)")
    axes[1].set_xlabel("Cosine similarity")
    plt.suptitle(f"{city.title()}: Collaborative Filtering Signal Availability")
    plt.tight_layout()
    path = out_dir / f"{city}_cf_similarity_distribution.png"
    fig.savefig(path, dpi=120); plt.close(fig)

    interpretation = (
        f"{sparsity_note}\n\n"
        f"**Item-based CF** (\"guests who reviewed listing A also reviewed listing B\"): "
        + (
            f"best co-reviewed pair found is listing {top_item_pair[0]} & listing {top_item_pair[1]} "
            f"(cosine similarity {top_item_sim:.3f}), out of {len(listing_idx)} listings with any multi-reviewer "
            f"signal at all."
            if item_has_signal else "zero listing pairs share a common reviewer -- no signal at all."
        ) + "\n\n"
        f"**User-based CF** (\"reviewers similar to you also reviewed...\"): "
        + (
            f"{n_user_pairs_with_overlap} of {n_total_user_pairs} possible reviewer pairs "
            f"({n_user_pairs_with_overlap/n_total_user_pairs*100:.3f}% of all pairs) share at least one "
            f"co-reviewed listing; best pair found has similarity {top_user_sim:.3f}. This is typically even "
            f"sparser than item-based CF, since it needs two DIFFERENT reviewers to have overlapping listing "
            f"sets, a rarer coincidence than one listing being reviewed by multiple people independently."
            if user_has_signal else "zero reviewer pairs share a common listing -- no signal at all."
        ) + "\n\n"
        f"**Model-based CF** (matrix factorization / latent factors, e.g. SVD or ALS): unlike the two above, "
        f"this doesn't need any specific pair to overlap -- it learns latent taste dimensions from the overall "
        f"interaction pattern. But it still depends on overall matrix density, and {matrix_density_pct:.4f}% "
        f"density is far below what these methods need to learn stable factors (production recommender "
        f"systems built on matrix factorization typically operate on datasets multiple orders of magnitude "
        f"denser than this, or compensate with side information/regularization this dataset doesn't provide "
        f"either). At this density, a factorization model would essentially be fitting noise for the vast "
        f"majority of reviewer-listing pairs it has never observed.\n\n"
        f"**For the platform**: all three CF paradigms fail here for the same root cause (this is a single-"
        f"city, single-scrape, review-only interaction signal, not real cross-listing booking history), not "
        f"because any one algorithm choice was wrong. See the design discussion below for what data would "
        f"actually fix this, and why content-based filtering was chosen as the primary mechanism instead."
    )

    return {
        "path": str(path),
        "n_reviewers": int(n_reviewers_total), "n_multi_listing_reviewers": int(len(multi_listing_reviewers)),
        "matrix_density_pct": round(float(matrix_density_pct), 6),
        "item_based": {"has_signal": item_has_signal, "top_pair": top_item_pair, "top_similarity": round(top_item_sim, 3)},
        "user_based": {"has_signal": user_has_signal, "top_pair": top_user_pair, "top_similarity": round(top_user_sim, 3),
                        "n_pairs_with_overlap": n_user_pairs_with_overlap, "n_total_pairs": n_total_user_pairs},
        "interpretation": interpretation,
    }


# =============================================================================
# Static design discussion sections
# =============================================================================

def _system_design_section() -> str:
    return (
        "This recommender combines three feature blocks per listing into one weighted vector space: "
        "**text** (TF-IDF over the listing name, description, and host's neighborhood overview, capturing "
        "*how a listing is described* -- \"cozy,\" \"modern loft,\" \"steps from downtown\"), **amenities** "
        "(a multi-hot vector over the parsed `amenities` JSON field, capturing *what's actually included*), "
        "and **structured features** (price, bedrooms, accommodates, bathrooms, review score, and room type, "
        "capturing *hard, comparable specs*). Each block is L2-normalized before weighting so no block "
        "dominates purely from having more raw dimensions -- amenities alone can have hundreds of unique "
        "terms, versus a handful of structured columns, so without normalization amenities would silently "
        "swamp everything else. Similarity between any two listings (or between a listing and a synthetic "
        "user-preference query) is cosine similarity in this combined space. **For the platform**, this "
        "design means a single similarity engine serves both \"more like this\" (item-to-item, for a listing "
        "detail page) and \"here's what matches what you asked for\" (preference-to-item, for a new user with "
        "no history yet) without needing two separate systems."
    )


def _cold_start_section(cf_result: dict) -> str:
    cf_note = (
        f"The collaborative-filtering exploration above found that only "
        f"{cf_result.get('n_multi_listing_reviewers', 0)} of {cf_result.get('n_reviewers', 0)} reviewers ever "
        f"reviewed more than one listing in this city -- meaning collaborative filtering is *permanently* in a "
        f"cold-start-like state for this dataset, not just for new listings/users. The proposed solutions below "
        f"reflect that constraint directly."
        if cf_result.get("n_reviewers") else
        "No reviewer interaction data was available to evaluate collaborative filtering's cold-start behavior directly."
    )
    return (
        "**New-listing cold start** (a listing with zero reviews/bookings) is fully solved by the content-based "
        "approach above: it needs no interaction history at all, only the listing's own description, amenities, "
        "and structured attributes, all of which exist from the moment a host publishes the listing. **For the "
        "platform**, this means new listings should be discoverable via content-based similarity to established "
        "listings from day one, rather than being invisible to any recommendation surface until they accumulate "
        "reviews -- a meaningful host-retention consideration, since a new host who gets zero visibility for "
        "their first month is more likely to churn before ever getting the reviews a collaborative system would need.\n\n"
        "**New-user cold start** (a guest with no booking/interaction history) is handled by "
        "`recommend_from_preferences()` above: a short onboarding form (desired price range, room type, "
        "must-have amenities, a free-text description of what they're looking for) is projected into the exact "
        "same feature space as listings, so a brand-new user gets genuinely personalized results on their first "
        "visit rather than a generic popularity-ranked list. A sensible fallback tier below that -- for a user "
        "who hasn't even filled out preferences yet -- is city/neighbourhood-level popularity (most-booked or "
        "highest-rated listings, already computed in this project's `enrich.py` neighbourhood aggregates), which "
        "requires no personalization signal at all.\n\n"
        f"**Collaborative filtering's cold start is structurally worse here than the standard case.** "
        f"{cf_note} Normally, collaborative-filtering cold start is framed as \"needs some initial interactions "
        f"before it works\" -- but the exploration above shows this dataset likely never accumulates enough "
        f"same-user, same-city, multi-listing interactions to escape cold start at all, because Inside Airbnb's "
        f"public export only has anonymized per-listing reviews, not a real cross-listing user identity or "
        f"booking history. **A real deployment would need**: (1) Airbnb's actual internal booking/click data, "
        f"where a logged-in user's activity is tracked across many listings and cities, not just the listings "
        f"they left a public review for; (2) session-based implicit signals (views, saves, search-to-click) "
        f"rather than only completed-and-reviewed stays, which is a far higher bar than most user interactions "
        f"ever clear; or (3) a hybrid approach that never relies on collaborative filtering alone -- blending "
        f"a content-based baseline (works immediately) with collaborative signals only as a re-ranking layer "
        f"once/if enough interaction density exists for a given user or listing, rather than as the primary "
        f"mechanism. **For the platform**, this is a legitimate architectural conclusion, not a shortfall of "
        f"this analysis: a pure collaborative-filtering recommender is not viable on Inside-Airbnb-shaped data, "
        f"and any production system modeled on this dataset should be content-based-first by design, not by "
        f"fallback."
    )


# =============================================================================
# Shared data loading
# =============================================================================

def _load_and_prepare_data(city: str) -> pd.DataFrame:
    """Loads the enriched master table and merges back any text columns
    (description/neighborhood_overview/amenities/name) that might be missing
    from it, from the raw listings.csv -- used by both the report generator
    and the interactive CLI so their input data is always identical."""
    processed_dir = ROOT / "data" / "processed" / city
    raw_dir = ROOT / "data" / "raw" / city

    df = pd.read_csv(processed_dir / f"{city}_master_enriched.csv", low_memory=False)
    if "_is_invalid_record" in df.columns:
        n_before = len(df)
        df = df[~df["_is_invalid_record"]].copy()
        logger.info(f"Excluded {n_before - len(df)} flagged-invalid record(s).")

    needed_text_cols = ["description", "neighborhood_overview", "amenities", "name"]
    missing_text_cols = [c for c in needed_text_cols if c not in df.columns]
    if missing_text_cols:
        raw_listings = pd.read_csv(raw_dir / "listings.csv", low_memory=False)
        available = [c for c in missing_text_cols if c in raw_listings.columns]
        if available:
            df = df.merge(raw_listings[["id"] + available], on="id", how="left")
            logger.info(f"Merged missing text columns from raw listings.csv: {available}")

    return df


# =============================================================================
# Orchestrator
# =============================================================================

def run_recommendation_analysis(city: str) -> Path:
    out_dir = ROOT / "reports" / "recommendation" / city
    out_dir.mkdir(parents=True, exist_ok=True)
    interim_dir = ROOT / "data" / "interim" / city
    raw_dir = ROOT / "data" / "raw" / city

    df = _load_and_prepare_data(city)

    logger.info("Fitting content-based recommender...")
    recommender = ListingRecommender().fit(df)

    sample_listing_id = df["id"].iloc[0]
    similar = recommender.recommend_similar(sample_listing_id, top_n=5)

    example_prefs = {
        "keywords": "quiet cozy apartment close to downtown with a great view",
        "amenities": ["Wifi", "Kitchen", "Air conditioning"],
        "room_type": "Entire home/apt",
        "price_range": (50, 200),
    }
    pref_based = recommender.recommend_from_preferences(example_prefs, top_n=5)

    logger.info("Exploring collaborative filtering feasibility...")
    reviews_path = interim_dir / "reviews_clean.csv"
    reviews = pd.read_csv(reviews_path, low_memory=False) if reviews_path.exists() \
        else pd.read_csv(raw_dir / "reviews.csv", low_memory=False)
    cf_result = demonstrate_collaborative_filtering(reviews, city, out_dir)

    sample_listing_name = df.loc[df["id"] == sample_listing_id, "name"].iloc[0] if "name" in df.columns else sample_listing_id

    md = [f"# Recommendation & Discovery Systems -- {city.title()} -- ", ""]

    md += ["## System Design", "", _system_design_section(), ""]

    md += ["## Content-Based Filtering: Example -- \"More Like This\"", "",
           f"Similar listings to **{sample_listing_name}** (id={sample_listing_id}):", "",
           similar.to_markdown(index=False), "",
           "**Interpretation:** This is the item-to-item recommendation surface -- e.g. a \"similar listings\" "
           "module on a listing detail page. **For the platform**, this keeps a guest engaged with alternatives "
           "even if their first choice is unavailable or doesn't convert, directly supporting booking "
           "completion rather than losing the guest to a search restart. **For a host**, appearing as a "
           "similar-listing recommendation next to an already-popular listing is meaningful organic exposure "
           "independent of search ranking.", ""]

    md += ["## Content-Based Filtering: Example -- Cold-Start Preference-Based Recommendation", "",
           f"Preferences: `{example_prefs}`", "",
           pref_based.to_markdown(index=False), "",
           "**Interpretation:** This is the new-user cold-start path -- no booking history required, just a "
           "short preference form projected into the same similarity space as the item-to-item recommender "
           "above. **For the platform**, this means first-session personalization is possible immediately "
           "after signup, rather than showing a generic list until enough behavioral data accumulates -- "
           "directly relevant to first-session conversion and retention.", ""]

    md += ["## Collaborative Filtering: Exploration & Applicability to This Dataset", ""]
    if cf_result.get("path"):
        md += [f"![]({Path(cf_result['path']).name})", ""]
    md += ["**Interpretation:** " + cf_result["interpretation"], ""]

    md += ["## Cold-Start Challenges & Proposed Solutions", "", _cold_start_section(cf_result), ""]

    report_path = out_dir / f"{city}_recommendation_7.3_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    logger.info(f"Recommendation analysis report written to {report_path}")
    return report_path


# =============================================================================
# Interactive CLI
# =============================================================================

def _print_recommendations(result: pd.DataFrame, title: str) -> None:
    print(f"\n{title}")
    if result.empty:
        print("  (no results)")
        return
    print(result.to_string(index=False))


def _search_listings(df: pd.DataFrame, query: str, top_n: int = 10) -> pd.DataFrame:
    """Simple substring search over name/neighbourhood/room_type -- stands in
    for the browse/search step a real guest would go through before ever
    landing on a specific listing (they don't know listing ids up front)."""
    query_lower = query.lower().strip()
    searchable_cols = [c for c in ["name", "neighbourhood_cleansed", "room_type"] if c in df.columns]
    if not query_lower or not searchable_cols:
        return df.head(top_n)

    mask = pd.Series(False, index=df.index)
    for col in searchable_cols:
        mask |= df[col].astype(str).str.lower().str.contains(query_lower, na=False)

    result_cols = [c for c in ["id", "name", "room_type", "neighbourhood_cleansed", "price", "review_scores_rating"] if c in df.columns]
    return df[mask][result_cols].head(top_n)


def _prompt_similar_listing(df: pd.DataFrame, recommender: "ListingRecommender") -> None:
    # A real guest doesn't know listing ids up front -- they browse or search
    # first, THEN land on a specific listing. This search step stands in for
    # that; in the real product, clicking a listing in search results is what
    # supplies the id to recommend_similar(), the guest never types it.
    query = input("Search for a listing by name or neighbourhood (e.g. 'downtown', 'loft'): ").strip()
    matches = _search_listings(df, query)

    if matches.empty:
        print("No listings matched that search. Try a different term.\n")
        return

    print("\nMatching listings:")
    print(matches.to_string(index=False))

    raw_id = input("\nEnter the id of the listing you're interested in: ").strip()
    try:
        listing_id = int(raw_id)
    except ValueError:
        print("That doesn't look like a valid listing id (expected an integer). Try again.\n")
        return

    raw_n = input("How many similar listings would you like? [default 5]: ").strip()
    try:
        top_n = int(raw_n) if raw_n else 5
    except ValueError:
        print("Not a valid number -- using 5.")
        top_n = 5

    try:
        result = recommender.recommend_similar(listing_id, top_n=top_n)
        _print_recommendations(result, f"Listings similar to id={listing_id}:")
    except ValueError as e:
        print(f"Error: {e}\n")


def _prompt_preference_based(recommender: "ListingRecommender") -> None:
    print("Leave any field blank to skip it.")
    keywords = input("Describe what you're looking for (free text): ").strip()
    amenities_raw = input("Must-have amenities, comma-separated: ").strip()
    room_type = input("Room type [Entire home/apt / Private room / Shared room]: ").strip()
    price_lo = input("Min price: ").strip()
    price_hi = input("Max price: ").strip()
    min_bedrooms_raw = input("Minimum bedrooms: ").strip()

    preferences = {}
    if keywords:
        preferences["keywords"] = keywords
    if amenities_raw:
        preferences["amenities"] = [a.strip() for a in amenities_raw.split(",") if a.strip()]
    if room_type:
        preferences["room_type"] = room_type
    if price_lo and price_hi:
        try:
            preferences["price_range"] = (float(price_lo), float(price_hi))
        except ValueError:
            print("Price values must be numbers -- skipping price filter.")
    if min_bedrooms_raw:
        try:
            preferences["min_bedrooms"] = int(min_bedrooms_raw)
        except ValueError:
            print("Bedroom count must be an integer -- skipping bedroom filter.")

    if not preferences:
        print("No preferences given -- nothing to search on.\n")
        return

    raw_n = input("How many recommendations? [default 5]: ").strip()
    try:
        top_n = int(raw_n) if raw_n else 5
    except ValueError:
        print("Not a valid number -- using 5.")
        top_n = 5

    result = recommender.recommend_from_preferences(preferences, top_n=top_n)
    _print_recommendations(result, f"Recommendations for {preferences}:")


def run_interactive_cli(city: str) -> None:
    """Interactive terminal demo of the recommender -- lets you type a
    listing id or a set of preferences and see live recommendations, without
    reading or writing any report files."""
    print(f"Loading data for '{city}'...")
    df = _load_and_prepare_data(city)
    print(f"Fitting recommender on {len(df)} listings... (a few seconds)")
    recommender = ListingRecommender().fit(df)
    print("Ready.\n")

    while True:
        print("=" * 60)
        print("Airbnb Listing Recommender -- interactive demo")
        print("  [1] Search for a listing, then see similar listings")
        print("  [2] Get recommendations from stated preferences (cold-start)")
        print("  [q] Quit")
        choice = input("Choose an option: ").strip().lower()

        if choice == "q":
            print("Goodbye.")
            break
        elif choice == "1":
            _prompt_similar_listing(df, recommender)
        elif choice == "2":
            _prompt_preference_based(recommender)
        else:
            print("Invalid option, try again.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run section 7.3 recommendation & discovery system analysis for a city.")
    parser.add_argument("city", help="City key (must already have processed/enriched and raw data)")
    parser.add_argument("--interactive", action="store_true",
                         help="Launch an interactive terminal demo to query the recommender directly, instead of generating the report")
    args = parser.parse_args()

    if args.interactive:
        run_interactive_cli(args.city)
    else:
        run_recommendation_analysis(args.city)