"""
Profiling module.

For any DataFrame, produces a per-column profile covering everything asked
for in assignment section 3.1:
    - row counts
    - column cardinality (n_unique)
    - null rates
    - inferred data type distribution
    - basic numeric range (min/max/mean) where applicable
    - a handful of sample values for quick human inspection
"""

from __future__ import annotations

import pandas as pd


def profile_dataframe(df: pd.DataFrame, name: str) -> dict:
    n_rows = len(df)
    column_profiles = []

    for col in df.columns:
        series = df[col]
        n_nulls = series.isna().sum()
        n_unique = series.nunique(dropna=True)

        profile = {
            "column": col,
            "dtype": str(series.dtype),
            "n_unique": int(n_unique),
            "cardinality_ratio": round(n_unique / n_rows, 4) if n_rows else None,
            "n_nulls": int(n_nulls),
            "null_rate": round(n_nulls / n_rows, 4) if n_rows else None,
            "sample_values": series.dropna().unique()[:5].tolist(),
        }

        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            if len(non_null):
                profile.update(
                    {
                        "min": float(non_null.min()),
                        "max": float(non_null.max()),
                        "mean": round(float(non_null.mean()), 3),
                        "median": float(non_null.median()),
                        "std": round(float(non_null.std()), 3) if len(non_null) > 1 else 0.0,
                    }
                )

        column_profiles.append(profile)

    return {
        "table": name,
        "row_count": n_rows,
        "column_count": len(df.columns),
        "duplicate_row_count": int(df.duplicated().sum()),
        "columns": column_profiles,
    }


def profile_to_markdown(profile: dict) -> str:
    """Render a single table's profile dict as a Markdown section for the report."""
    lines = [
        f"### `{profile['table']}`",
        "",
        f"- Rows: **{profile['row_count']:,}**",
        f"- Columns: **{profile['column_count']}**",
        f"- Fully duplicate rows: **{profile['duplicate_row_count']:,}**",
        "",
        "| Column | Dtype | Unique | Null rate | Min | Max | Mean |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in profile["columns"]:
        lines.append(
            f"| {c['column']} | {c['dtype']} | {c['n_unique']} | {c['null_rate']} "
            f"| {c.get('min', '')} | {c.get('max', '')} | {c.get('mean', '')} |"
        )
    lines.append("")
    return "\n".join(lines)
