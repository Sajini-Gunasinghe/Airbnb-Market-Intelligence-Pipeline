
from __future__ import annotations

import pandas as pd


def validate_against_rules(df: pd.DataFrame, rules: dict) -> dict:
    """
    `rules` example:
        {"price": {"min": 0, "allow_null": False}, "latitude": {"min": -90, "max": 90}}
    """
    results = {}
    for field, rule in rules.items():
        if field not in df.columns:
            results[field] = {"status": "column_not_found"}
            continue

        series = df[field]
        violations = pd.Series(False, index=df.index)
        details = {}

        if "min" in rule:
            below = series < rule["min"]
            violations |= below.fillna(False)
            details["below_min"] = int(below.sum())

        if "max" in rule:
            above = series > rule["max"]
            violations |= above.fillna(False)
            details["above_max"] = int(above.sum())

        if rule.get("allow_null") is False:
            nulls = series.isna()
            violations |= nulls
            details["null_not_allowed"] = int(nulls.sum())

        results[field] = {
            "rule": rule,
            "n_violations": int(violations.sum()),
            "violation_rate": round(float(violations.mean()), 4) if len(df) else 0,
            "violating_row_indices_sample": df.index[violations][:10].tolist(),
            **details,
        }

    return results


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """Returns a boolean mask marking outliers using the IQR rule."""
    clean = series.dropna()
    if len(clean) < 4:
        return pd.Series(False, index=series.index)
    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
    return (series < lower) | (series > upper)


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    clean = series.dropna()
    if len(clean) < 2 or clean.std() == 0:
        return pd.Series(False, index=series.index)
    z = (series - clean.mean()) / clean.std()
    return z.abs() > threshold


def outlier_summary(
    df: pd.DataFrame, fields: list[str], method: str = "iqr", iqr_multiplier: float = 1.5, zscore_threshold: float = 3.0
) -> dict:
    summary = {}
    for field in fields:
        if field not in df.columns or not pd.api.types.is_numeric_dtype(df[field]):
            summary[field] = {"status": "not_numeric_or_missing"}
            continue

        mask = (
            detect_outliers_iqr(df[field], iqr_multiplier)
            if method == "iqr"
            else detect_outliers_zscore(df[field], zscore_threshold)
        )
        summary[field] = {
            "method": method,
            "n_outliers": int(mask.sum()),
            "outlier_rate": round(float(mask.mean()), 4) if len(df) else 0,
            "sample_outlier_values": df.loc[mask, field].head(10).tolist(),
        }
    return summary
