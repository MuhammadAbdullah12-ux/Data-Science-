"""Day 2-4 data auditing, structural fixes, stratified splitting, and leak-free cleaning."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

from src.config import (
    ID_COL,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TEST_CLEANED_PATH,
    TEST_RATIO,
    TEST_SPLIT_PATH,
    TRAIN_CLEANED_PATH,
    TRAIN_RATIO,
    TRAIN_SPLIT_PATH,
    VAL_CLEANED_PATH,
    VAL_RATIO,
    VAL_SPLIT_PATH,
)
from src.data_loader import _classify_column, load_application_data

PROTECTED_HIGH_MISSING_COLS = frozenset({"EXT_SOURCE_1", "OWN_CAR_AGE"})
OUTLIER_CAP_COLS = ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE")


def classify_missing_mechanism(col: str, missing_pct: float) -> tuple[str, str]:
    """Return (missingness_mechanism, remediation_decision) for a column."""
    if col == "OWN_CAR_AGE":
        return (
            "Structural",
            "Add OWN_CAR_AGE_MISSING flag; impute 0 when FLAG_OWN_CAR == 'N', train median otherwise",
        )
    if col == "DAYS_EMPLOYED":
        return (
            "Structural",
            "Flag 365243 in DAYS_EMPLOYED_ANOM, convert to NaN, convert to YEARS_EMPLOYED, impute train median",
        )
    if col == "OCCUPATION_TYPE":
        return (
            "Structural / MAR",
            "Add OCCUPATION_TYPE_MISSING flag and fill with explicit 'Missing' category",
        )
    if col == "EXT_SOURCE_1":
        return (
            "MAR",
            "Keep high-signal feature despite >50% missing; add EXT_SOURCE_1_MISSING flag + train-median impute",
        )
    if col.endswith(("_AVG", "_MODE", "_MEDI")):
        return (
            "MAR",
            "Preserve summary flag HAS_HOUSING_INFO_FLAG, then drop sparse housing block (>=45% missing)",
        )
    if col.startswith("AMT_REQ_CREDIT_BUREAU_"):
        return (
            "MAR",
            "Add CREDIT_BUREAU_REQ_MISSING flag + train-median impute",
        )
    if missing_pct < 1.0:
        return (
            "MCAR / Negligible",
            "Impute with train median (numeric) or train mode (categorical)",
        )
    return (
        "MAR",
        "Add missingness flag and impute with train median / 'Missing'",
    )


def audit_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Create a complete missing-value audit table for all columns with missing values."""
    n_rows = len(df)
    rows = []
    for col in df.columns:
        miss_count = int(df[col].isna().sum())
        if col == "DAYS_EMPLOYED":
            # Include the 365243 placeholder count so the audit documents effective missingness.
            anom_count = int((df[col] == 365243).sum())
            effective_miss = miss_count + anom_count
        else:
            anom_count = 0
            effective_miss = miss_count

        if effective_miss == 0:
            continue

        pct = (effective_miss / n_rows) * 100.0
        mechanism, decision = classify_missing_mechanism(col, pct)
        rows.append(
            {
                "column": col,
                "group": _classify_column(col),
                "dtype": str(df[col].dtype),
                "raw_missing_count": miss_count,
                "sentinel_count": anom_count,
                "effective_missing_count": effective_miss,
                "missing_pct": round(pct, 2),
                "mechanism": mechanism,
                "decision": decision,
            }
        )

    audit_df = (
        pd.DataFrame(rows)
        .sort_values("missing_pct", ascending=False)
        .reset_index(drop=True)
    )
    return audit_df


def apply_structural_fixes(df: pd.DataFrame) -> pd.DataFrame:
    """Apply strictly stateless row-level structural & encoding fixes before splitting."""
    out = df.copy()

    # 1. Flag and replace sentinel DAYS_EMPLOYED == 365243 (pensioners/unemployed).
    if "DAYS_EMPLOYED" in out.columns:
        out["DAYS_EMPLOYED_ANOM"] = (out["DAYS_EMPLOYED"] == 365243).astype("int8")
        out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].replace(365243, np.nan)

    # 2. Convert negative relative day counts to positive interpretable scales.
    if "DAYS_BIRTH" in out.columns:
        out["AGE_YEARS"] = (-out["DAYS_BIRTH"] / 365.25).astype("float64")
    if "DAYS_EMPLOYED" in out.columns:
        out["YEARS_EMPLOYED"] = (-out["DAYS_EMPLOYED"] / 365.25).astype("float64")
    if "DAYS_REGISTRATION" in out.columns:
        out["YEARS_REGISTRATION"] = (-out["DAYS_REGISTRATION"] / 365.25).astype("float64")
    if "DAYS_ID_PUBLISH" in out.columns:
        out["YEARS_ID_PUBLISH"] = (-out["DAYS_ID_PUBLISH"] / 365.25).astype("float64")
    if "DAYS_LAST_PHONE_CHANGE" in out.columns:
        out["DAYS_LAST_PHONE_CHANGE_POS"] = (-out["DAYS_LAST_PHONE_CHANGE"]).astype("float64")

    raw_day_cols = [
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "DAYS_REGISTRATION",
        "DAYS_ID_PUBLISH",
        "DAYS_LAST_PHONE_CHANGE",
    ]
    out = out.drop(columns=[c for c in raw_day_cols if c in out.columns])

    # 3. Handle XNA / Unknown categories deterministically.
    if "CODE_GENDER" in out.columns:
        out["CODE_GENDER"] = out["CODE_GENDER"].replace("XNA", np.nan)
    if "NAME_FAMILY_STATUS" in out.columns:
        out["NAME_FAMILY_STATUS"] = out["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)
    if "ORGANIZATION_TYPE" in out.columns:
        out["ORGANIZATION_TYPE"] = out["ORGANIZATION_TYPE"].replace("XNA", "Not_Employed_XNA")

    # 4. Preserve structural/MAR missingness signals before dropping sparse housing block.
    if "TOTALAREA_MODE" in out.columns:
        out["HAS_HOUSING_INFO_FLAG"] = out["TOTALAREA_MODE"].notna().astype("int8")
    if "EXT_SOURCE_1" in out.columns:
        out["EXT_SOURCE_1_MISSING"] = out["EXT_SOURCE_1"].isna().astype("int8")
    if "EXT_SOURCE_3" in out.columns:
        out["EXT_SOURCE_3_MISSING"] = out["EXT_SOURCE_3"].isna().astype("int8")
    if "OCCUPATION_TYPE" in out.columns:
        out["OCCUPATION_TYPE_MISSING"] = out["OCCUPATION_TYPE"].isna().astype("int8")
    if "AMT_REQ_CREDIT_BUREAU_YEAR" in out.columns:
        out["CREDIT_BUREAU_REQ_MISSING"] = (
            out["AMT_REQ_CREDIT_BUREAU_YEAR"].isna().astype("int8")
        )

    # 5. Structural zero for OWN_CAR_AGE when applicant does not own a car.
    if "OWN_CAR_AGE" in out.columns and "FLAG_OWN_CAR" in out.columns:
        out["OWN_CAR_AGE_MISSING"] = out["OWN_CAR_AGE"].isna().astype("int8")
        no_car_mask = (out["FLAG_OWN_CAR"] == "N") & out["OWN_CAR_AGE"].isna()
        out.loc[no_car_mask, "OWN_CAR_AGE"] = 0.0

    return out


def make_stratified_splits(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform a stratified 70/15/15 split preserving target proportions."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    holdout_ratio = val_ratio + test_ratio
    train_df, holdout_df = train_test_split(
        df,
        test_size=holdout_ratio,
        stratify=df[target_col],
        random_state=random_state,
    )

    test_share_of_holdout = test_ratio / holdout_ratio
    val_df, test_df = train_test_split(
        holdout_df,
        test_size=test_share_of_holdout,
        stratify=holdout_df[target_col],
        random_state=random_state,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


class DataCleaner(BaseEstimator, TransformerMixin):
    """Fit drop rules, outlier caps, and imputations strictly on training data."""

    def __init__(
        self,
        missing_drop_threshold: float = 0.45,
        cap_quantile: float = 0.999,
        protected_cols: frozenset[str] = PROTECTED_HIGH_MISSING_COLS,
        outlier_cols: tuple[str, ...] = OUTLIER_CAP_COLS,
    ) -> None:
        self.missing_drop_threshold = missing_drop_threshold
        self.cap_quantile = cap_quantile
        self.protected_cols = protected_cols
        self.outlier_cols = outlier_cols

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "DataCleaner":
        ignore_cols = {ID_COL, TARGET_COL}
        missing_frac = X.isna().mean()
        self.cols_to_drop_ = sorted(
            col
            for col, frac in missing_frac.items()
            if col not in ignore_cols
            and col not in self.protected_cols
            and frac >= self.missing_drop_threshold
        )

        remaining = X.drop(columns=self.cols_to_drop_)
        self.upper_caps_: dict[str, float] = {}
        for col in self.outlier_cols:
            if col in remaining.columns:
                self.upper_caps_[col] = float(remaining[col].quantile(self.cap_quantile))

        self.numeric_medians_: dict[str, float] = {}
        self.categorical_fills_: dict[str, str] = {}
        self.numeric_indicator_cols_: list[str] = []

        for col in remaining.columns:
            if col in ignore_cols:
                continue
            if pd.api.types.is_numeric_dtype(remaining[col]):
                self.numeric_medians_[col] = float(remaining[col].median())
                if remaining[col].isna().any() and f"{col}_MISSING" not in remaining.columns:
                    self.numeric_indicator_cols_.append(col)
            else:
                if remaining[col].isna().mean() > 0.05:
                    self.categorical_fills_[col] = "Missing"
                else:
                    modes = remaining[col].mode(dropna=True)
                    self.categorical_fills_[col] = str(modes.iloc[0]) if not modes.empty else "Missing"

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=[c for c in self.cols_to_drop_ if c in X.columns]).copy()

        for col in self.numeric_indicator_cols_:
            flag_name = f"{col}_MISSING"
            if col in out.columns and flag_name not in out.columns:
                out[flag_name] = out[col].isna().astype("int8")

        for col, cap in self.upper_caps_.items():
            if col in out.columns:
                out[col] = out[col].clip(upper=cap)

        for col, med in self.numeric_medians_.items():
            if col in out.columns and out[col].isna().any():
                out[col] = out[col].fillna(med)

        for col, fill_val in self.categorical_fills_.items():
            if col in out.columns and out[col].isna().any():
                out[col] = out[col].fillna(fill_val)

        return out


def run_cleaning_and_split(save_outputs: bool = True) -> dict[str, pd.DataFrame]:
    """Execute Days 2-4 pipeline: audit, structural fixes, 70/15/15 split, train-only clean."""
    raw_train, _ = load_application_data(verify_shapes=True)
    audit_df = audit_missingness(raw_train)

    fixed_df = apply_structural_fixes(raw_train)
    train_split, val_split, test_split = make_stratified_splits(fixed_df)

    cleaner = DataCleaner()
    train_cleaned = cleaner.fit_transform(train_split)
    val_cleaned = cleaner.transform(val_split)
    test_cleaned = cleaner.transform(test_split)

    if save_outputs:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        audit_df.to_csv(REPORTS_DIR / "missing_value_audit.csv", index=False)
        train_split.to_csv(TRAIN_SPLIT_PATH, index=False)
        val_split.to_csv(VAL_SPLIT_PATH, index=False)
        test_split.to_csv(TEST_SPLIT_PATH, index=False)

        train_cleaned.to_csv(TRAIN_CLEANED_PATH, index=False)
        val_cleaned.to_csv(VAL_CLEANED_PATH, index=False)
        test_cleaned.to_csv(TEST_CLEANED_PATH, index=False)

    return {
        "audit": audit_df,
        "train_split": train_split,
        "val_split": val_split,
        "test_split": test_split,
        "train_cleaned": train_cleaned,
        "val_cleaned": val_cleaned,
        "test_cleaned": test_cleaned,
    }


if __name__ == "__main__":
    results = run_cleaning_and_split(save_outputs=True)
    print(f"Missingness audit rows: {len(results['audit'])}")
    for name in ("train_split", "val_split", "test_split"):
        part = results[name]
        rate = part[TARGET_COL].mean() * 100
        print(f"{name:12s}: {part.shape[0]:,} x {part.shape[1]} | TARGET=1 rate = {rate:.3f}%")
    for name in ("train_cleaned", "val_cleaned", "test_cleaned"):
        part = results[name]
        remaining_nulls = int(part.isna().sum().sum())
        print(f"{name:14s}: {part.shape[0]:,} x {part.shape[1]} | remaining nulls = {remaining_nulls}")
