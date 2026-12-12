"""Day 5-6 EDA statistical tests with effect sizes and publication-ready chart helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.config import ID_COL, TARGET_COL


def compute_mann_whitney_tests(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Run Mann-Whitney U tests across numeric features and compute rank-biserial effect size."""
    if numeric_cols is None:
        numeric_cols = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c not in {ID_COL, target_col}
        ]

    y = df[target_col]
    mask_1 = y == 1
    mask_0 = y == 0

    records = []
    for col in numeric_cols:
        g1 = df.loc[mask_1, col].dropna()
        g0 = df.loc[mask_0, col].dropna()
        if len(g1) < 10 or len(g0) < 10 or g1.nunique() < 2 and g0.nunique() < 2:
            continue

        u_stat, p_val = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        n1, n0 = len(g1), len(g0)
        # Rank-biserial correlation: r = 2*U / (n1*n0) - 1, in [-1, 1]
        rank_biserial = (2.0 * u_stat) / (n1 * n0) - 1.0
        records.append(
            {
                "feature": col,
                "median_target_0": float(g0.median()),
                "median_target_1": float(g1.median()),
                "mean_target_0": float(g0.mean()),
                "mean_target_1": float(g1.mean()),
                "u_statistic": float(u_stat),
                "p_value": float(p_val),
                "rank_biserial_r": float(rank_biserial),
                "abs_effect_size": float(abs(rank_biserial)),
            }
        )

    return (
        pd.DataFrame(records)
        .sort_values("abs_effect_size", ascending=False)
        .reset_index(drop=True)
    )


def compute_chi_square_tests(
    df: pd.DataFrame,
    categorical_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Run Chi-Square independence tests and compute Cramer's V effect size."""
    if categorical_cols is None:
        categorical_cols = [
            c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
        ]

    records = []
    for col in categorical_cols:
        contingency = pd.crosstab(df[col].fillna("Missing"), df[target_col])
        if contingency.shape[0] < 2 or contingency.shape[1] < 2:
            continue

        chi2, p_val, dof, _ = stats.chi2_contingency(contingency)
        n = int(contingency.to_numpy().sum())
        min_dim = min(contingency.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 else 0.0
        records.append(
            {
                "feature": col,
                "categories": int(contingency.shape[0]),
                "chi2": float(chi2),
                "dof": int(dof),
                "p_value": float(p_val),
                "cramers_v": cramers_v,
            }
        )

    return (
        pd.DataFrame(records)
        .sort_values("cramers_v", ascending=False)
        .reset_index(drop=True)
    )


def compute_target_correlations(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Rank Pearson correlations of numeric columns with TARGET."""
    num_df = df.select_dtypes(include=[np.number]).drop(
        columns=[c for c in (ID_COL,) if c in df.columns]
    )
    corr = num_df.corr()[target_col].drop(labels=[target_col]).dropna()
    out = pd.DataFrame(
        {
            "feature": corr.index,
            "pearson_r": corr.values,
            "abs_r": np.abs(corr.values),
        }
    )
    return out.sort_values("abs_r", ascending=False).reset_index(drop=True)


def find_highly_correlated_pairs(
    df: pd.DataFrame,
    threshold: float = 0.75,
    exclude_cols: tuple[str, ...] = (ID_COL, TARGET_COL),
) -> pd.DataFrame:
    """List numeric feature pairs with |Pearson r| >= threshold."""
    num_df = df.select_dtypes(include=[np.number]).drop(
        columns=[c for c in exclude_cols if c in df.columns]
    )
    corr_matrix = num_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    pairs = (
        upper.stack()
        .reset_index()
        .rename(columns={"level_0": "feature_a", "level_1": "feature_b", 0: "abs_pearson_r"})
    )
    pairs = pairs[pairs["abs_pearson_r"] >= threshold].sort_values(
        "abs_pearson_r", ascending=False
    )
    return pairs.reset_index(drop=True)


def default_rate_by_category(
    df: pd.DataFrame,
    col: str,
    target_col: str = TARGET_COL,
    top_n: int = 12,
) -> pd.DataFrame:
    """Return default rate (%) and sample counts per category ordered by count or rate."""
    summary = (
        df.assign(**{col: df[col].fillna("Missing")})
        .groupby(col, as_index=False)[target_col]
        .agg(sample_count="count", default_count="sum", default_rate="mean")
    )
    summary["default_pct"] = (summary["default_rate"] * 100.0).round(2)
    return summary.sort_values("sample_count", ascending=False).head(top_n).reset_index(drop=True)
