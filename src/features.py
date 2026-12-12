"""Phase 3: domain feature engineering and leak-free preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder

from src.cleaning import DataCleaner
from src.config import ID_COL, RANDOM_STATE, TARGET_COL, TRAIN_SPLIT_PATH, VAL_SPLIT_PATH

ENGINEERED_FEATURES = (
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "ANNUITY_CREDIT_RATIO",
    "CREDIT_GOODS_RATIO",
    "EMPLOYED_TO_AGE_RATIO",
    "INCOME_PER_PERSON",
    "EXT_SOURCE_MEAN",
    "EXT_SOURCE_STD",
    "EXT_SOURCE_COUNT",
    "LOG_AMT_INCOME_TOTAL",
    "LOG_AMT_CREDIT",
)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = denominator.replace(0, np.nan)
    return (numerator / denom).astype("float64")


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain financial ratios, employment-to-age ratio, and EXT_SOURCE aggregations."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "DomainFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()

        # 1-4. Core credit/income/annuity/goods financial ratios
        if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(out.columns):
            out["CREDIT_INCOME_RATIO"] = _safe_divide(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"])
        if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(out.columns):
            out["ANNUITY_INCOME_RATIO"] = _safe_divide(out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"])
        if {"AMT_ANNUITY", "AMT_CREDIT"}.issubset(out.columns):
            out["ANNUITY_CREDIT_RATIO"] = _safe_divide(out["AMT_ANNUITY"], out["AMT_CREDIT"])
        if {"AMT_CREDIT", "AMT_GOODS_PRICE"}.issubset(out.columns):
            out["CREDIT_GOODS_RATIO"] = _safe_divide(out["AMT_CREDIT"], out["AMT_GOODS_PRICE"])

        # 5. Employment duration relative to applicant age
        if {"YEARS_EMPLOYED", "AGE_YEARS"}.issubset(out.columns):
            out["EMPLOYED_TO_AGE_RATIO"] = _safe_divide(out["YEARS_EMPLOYED"], out["AGE_YEARS"])

        # 6. Household income per family member
        if {"AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"}.issubset(out.columns):
            out["INCOME_PER_PERSON"] = _safe_divide(out["AMT_INCOME_TOTAL"], out["CNT_FAM_MEMBERS"])

        # 7. External credit score summary across observed scores (ignore imputed placeholders)
        ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in out.columns]
        if ext_cols:
            ext_observed = out[ext_cols].copy()
            for col in ext_cols:
                miss_flag = f"{col}_MISSING"
                if miss_flag in out.columns:
                    ext_observed.loc[out[miss_flag] == 1, col] = np.nan
            out["EXT_SOURCE_MEAN"] = ext_observed.mean(axis=1, skipna=True)
            out["EXT_SOURCE_STD"] = ext_observed.std(axis=1, skipna=True).fillna(0.0)
            out["EXT_SOURCE_COUNT"] = ext_observed.notna().sum(axis=1).astype("int8")

        # 8. Log transforms for skewed monetary amounts
        if "AMT_INCOME_TOTAL" in out.columns:
            out["LOG_AMT_INCOME_TOTAL"] = np.log1p(out["AMT_INCOME_TOTAL"].clip(lower=0))
        if "AMT_CREDIT" in out.columns:
            out["LOG_AMT_CREDIT"] = np.log1p(out["AMT_CREDIT"].clip(lower=0))

        return out


def get_feature_column_groups(
    X: pd.DataFrame,
    high_cardinality_threshold: int = 10,
) -> tuple[list[str], list[str], list[str]]:
    """Split feature columns into (numeric_cols, low_card_cat_cols, high_card_cat_cols)."""
    drop_cols = {ID_COL, TARGET_COL}
    feature_cols = [c for c in X.columns if c not in drop_cols]

    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in feature_cols if c not in numeric_cols]

    low_card_cats = [
        c for c in cat_cols if X[c].nunique(dropna=True) <= high_cardinality_threshold
    ]
    high_card_cats = [
        c for c in cat_cols if X[c].nunique(dropna=True) > high_cardinality_threshold
    ]
    return numeric_cols, low_card_cats, high_card_cats


def build_preprocessing_pipeline(
    X_sample: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    high_cardinality_threshold: int = 10,
) -> Pipeline:
    """Build the full leak-free cleaning + feature engineering + ColumnTransformer pipeline."""
    cleaner = DataCleaner()
    engineer = DomainFeatureEngineer()

    # Determine post-cleaning/post-engineering schema without fitting statistical values globally.
    sample_cols_df = engineer.transform(cleaner.fit(X_sample).transform(X_sample.head(200)))
    numeric_cols, low_card_cats, high_card_cats = get_feature_column_groups(
        sample_cols_df, high_cardinality_threshold=high_cardinality_threshold
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    low_card_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    high_card_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "target_enc",
                TargetEncoder(
                    categories="auto",
                    target_type="binary",
                    smooth="auto",
                    cv=5,
                    shuffle=True,
                    random_state=random_state,
                ),
            ),
            ("scaler", RobustScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat_low", low_card_transformer, low_card_cats),
            ("cat_high", high_card_transformer, high_card_cats),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            ("cleaner", DataCleaner()),
            ("feature_engineer", DomainFeatureEngineer()),
            ("preprocessor", preprocessor),
        ]
    )


def verify_pipeline_on_splits() -> tuple[tuple[int, int], tuple[int, int], int]:
    """Fit full preprocessing pipeline on train_split only and transform val_split."""
    train_df = pd.read_csv(TRAIN_SPLIT_PATH)
    val_df = pd.read_csv(VAL_SPLIT_PATH)

    drop_cols = [c for c in (ID_COL, TARGET_COL) if c in train_df.columns]
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df[TARGET_COL]
    X_val = val_df.drop(columns=drop_cols)

    pipe = build_preprocessing_pipeline(X_train)
    X_train_t = pipe.fit_transform(X_train, y_train)
    X_val_t = pipe.transform(X_val)

    nan_count = int(np.isnan(X_train_t).sum() + np.isnan(X_val_t).sum())
    if nan_count != 0:
        raise ValueError(f"Transformed matrices contain {nan_count} NaNs.")

    return X_train_t.shape, X_val_t.shape, nan_count


if __name__ == "__main__":
    train_shape, val_shape, nans = verify_pipeline_on_splits()
    print(f"Transformed train shape: {train_shape}")
    print(f"Transformed val shape:   {val_shape}")
    print(f"Total NaNs after pipeline: {nans}")
