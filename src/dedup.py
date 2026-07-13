"""
Duplicate detection module.

Two layers, as required by the assignment:

1. Deterministic: exact duplicates on the primary key (`id`) and on a
   composite natural key (host_id + latitude + longitude + room_type),
   which catches re-scraped listings that got a new Airbnb id.

2. Fuzzy: for listings that are NOT exact duplicates, flag pairs whose
   `name` strings are highly similar (rapidfuzz token_sort_ratio) AND
   share the same host_id -- this catches the common case of a host
   relisting the same property with a slightly reworded title.

Fuzzy matching is O(n^2) in the naive form, so we block by host_id first
(only compare listings from the same host) to keep it tractable.
"""

from __future__ import annotations

import pandas as pd
from rapidfuzz import fuzz


def find_exact_duplicates(df: pd.DataFrame, subset: list[str] | None = None) -> pd.DataFrame:
    """Rows that are fully identical, or identical on `subset` columns."""
    mask = df.duplicated(subset=subset, keep=False)
    return df[mask].sort_values(subset or df.columns.tolist())


def find_composite_key_duplicates(
    df: pd.DataFrame,
    key_cols: list[str] = ["host_id", "latitude", "longitude", "room_type"],
) -> pd.DataFrame:
    """
    Same physical listing scraped under different `id`s. This is a stronger
    signal of a "true" duplicate than a shared id, since ids are supposed
    to be unique by construction -- if they collide it's a data bug, but if
    the composite key collides across different ids it likely means the
    same unit is listed twice (e.g. host re-created the listing).
    """
    key_cols = [c for c in key_cols if c in df.columns]
    if not key_cols:
        return df.iloc[0:0]
    mask = df.duplicated(subset=key_cols, keep=False)
    return df[mask].sort_values(key_cols)


def find_fuzzy_duplicates(
    df: pd.DataFrame,
    name_col: str = "name",
    block_col: str = "host_id",
    threshold: int = 92,
    id_col: str = "id",
) -> pd.DataFrame:
    """
    Returns a DataFrame of candidate fuzzy-duplicate pairs:
    columns = [id_a, id_b, name_a, name_b, similarity]
    """
    if name_col not in df.columns or block_col not in df.columns:
        return pd.DataFrame(columns=["id_a", "id_b", "name_a", "name_b", "similarity"])

    pairs = []
    working = df[[id_col, name_col, block_col]].dropna(subset=[name_col, block_col])

    for _, group in working.groupby(block_col):
        records = group.to_dict("records")
        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                a, b = records[i], records[j]
                score = fuzz.token_sort_ratio(str(a[name_col]), str(b[name_col]))
                if score >= threshold:
                    pairs.append(
                        {
                            "id_a": a[id_col],
                            "id_b": b[id_col],
                            "name_a": a[name_col],
                            "name_b": b[name_col],
                            "similarity": score,
                        }
                    )

    return pd.DataFrame(pairs).sort_values("similarity", ascending=False) if pairs else pd.DataFrame(
        columns=["id_a", "id_b", "name_a", "name_b", "similarity"]
    )


def duplicate_summary(
    df: pd.DataFrame,
    id_col: str = "id",
    composite_key: list[str] = ["host_id", "latitude", "longitude", "room_type"],
    name_col: str = "name",
    block_col: str = "host_id",
    fuzzy_threshold: int = 92,
) -> dict:
    exact = find_exact_duplicates(df, subset=[id_col]) if id_col in df.columns else df.iloc[0:0]
    composite = find_composite_key_duplicates(df, composite_key)
    fuzzy = find_fuzzy_duplicates(df, name_col, block_col, fuzzy_threshold, id_col)

    return {
        "exact_id_duplicates": int(len(exact)),
        "composite_key_duplicates": int(len(composite)),
        "composite_key_duplicate_groups": int(
            composite.drop_duplicates(subset=[c for c in composite_key if c in composite.columns]).shape[0] // 1
            if len(composite)
            else 0
        ),
        "fuzzy_duplicate_pairs": int(len(fuzzy)),
        "fuzzy_pairs_sample": fuzzy.head(10).to_dict("records"),
    }
