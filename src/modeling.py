"""Week 2 modeling suite: OLS diagnostic, Logistic Regression suite, Tree & LightGBM CV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from src.cleaning import DataCleaner
from src.config import (
    ID_COL,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)
from src.features import DomainFeatureEngineer, build_preprocessing_pipeline


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    estimator: Any
    use_rus: bool = False


def load_splits() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load train, validation, and test splits, excluding SK_ID_CURR and TARGET from features."""
    train_df = pd.read_csv(TRAIN_SPLIT_PATH)
    val_df = pd.read_csv(VAL_SPLIT_PATH)
    test_df = pd.read_csv(TEST_SPLIT_PATH)

    drop_cols = [ID_COL, TARGET_COL]
    return (
        train_df.drop(columns=drop_cols),
        train_df[TARGET_COL],
        val_df.drop(columns=drop_cols),
        val_df[TARGET_COL],
        test_df.drop(columns=drop_cols),
        test_df[TARGET_COL],
    )


def run_ols_diagnostic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict[str, Any]:
    """Run Day 8 OLS Linear Regression experiment demonstrating 3 fundamental failures."""
    # Build a pipeline WITHOUT outlier capping for the raw-outlier vs filtered comparison
    raw_pipe = build_preprocessing_pipeline(X_train, random_state=RANDOM_STATE)
    raw_pipe.set_params(cleaner__cap_quantile=1.0)
    X_tr_raw = raw_pipe.fit_transform(X_train, y_train)
    X_val_raw = raw_pipe.transform(X_val)

    ols_raw = LinearRegression()
    ols_raw.fit(X_tr_raw, y_train)
    val_pred_raw = ols_raw.predict(X_val_raw)
    residuals_raw = y_val.to_numpy() - val_pred_raw

    # Refit without extreme incomes (<= 99th percentile on train)
    income_p99 = float(X_train["AMT_INCOME_TOTAL"].quantile(0.99))
    keep_mask = X_train["AMT_INCOME_TOTAL"] <= income_p99
    X_tr_trimmed = X_train.loc[keep_mask].copy()
    y_tr_trimmed = y_train.loc[keep_mask].copy()

    trim_pipe = build_preprocessing_pipeline(X_tr_trimmed, random_state=RANDOM_STATE)
    trim_pipe.set_params(cleaner__cap_quantile=1.0)
    X_tr_trim_t = trim_pipe.fit_transform(X_tr_trimmed, y_tr_trimmed)
    X_val_trim_t = trim_pipe.transform(X_val)

    ols_trim = LinearRegression()
    ols_trim.fit(X_tr_trim_t, y_tr_trimmed)
    val_pred_trim = ols_trim.predict(X_val_trim_t)

    feat_names = list(raw_pipe.named_steps["preprocessor"].get_feature_names_out())
    income_idx = next(i for i, n in enumerate(feat_names) if n == "num__AMT_INCOME_TOTAL")

    below_zero = int((val_pred_raw < 0.0).sum())
    above_one = int((val_pred_raw > 1.0).sum())
    n_val = len(val_pred_raw)

    # Residual spread across predicted quartiles (heteroscedasticity check)
    q_bins = pd.qcut(val_pred_raw, q=4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    resid_by_q = (
        pd.DataFrame({"quartile": q_bins, "abs_residual": np.abs(residuals_raw), "pred": val_pred_raw})
        .groupby("quartile", observed=False)
        .agg(mean_pred=("pred", "mean"), residual_std=("abs_residual", "std"), mean_abs_resid=("abs_residual", "mean"))
        .reset_index()
    )

    summary = {
        "n_val": n_val,
        "pred_min": float(val_pred_raw.min()),
        "pred_max": float(val_pred_raw.max()),
        "below_zero_count": below_zero,
        "below_zero_pct": round(below_zero / n_val * 100.0, 2),
        "above_one_count": above_one,
        "above_one_pct": round(above_one / n_val * 100.0, 2),
        "out_of_range_pct": round((below_zero + above_one) / n_val * 100.0, 2),
        "val_roc_auc": float(roc_auc_score(y_val, val_pred_raw)),
        "income_p99_cutoff": income_p99,
        "train_max_income_raw": float(X_train["AMT_INCOME_TOTAL"].max()),
        "coef_income_with_outliers": float(ols_raw.coef_[income_idx]),
        "coef_income_without_outliers": float(ols_trim.coef_[income_idx]),
        "max_abs_pred_shift_val": float(np.max(np.abs(val_pred_raw - val_pred_trim))),
        "val_pred_raw": val_pred_raw,
        "residuals_raw": residuals_raw,
        "resid_by_quartile": resid_by_q,
    }
    return summary


def tune_l2_regularization(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    c_values: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0),
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Tune L2 Logistic Regression strength C using 5-fold StratifiedKFold CV."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_records: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_f_tr, y_f_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_f_va, y_f_va = X_train.iloc[va_idx], y_train.iloc[va_idx]

        pipe = build_preprocessing_pipeline(X_f_tr, random_state=random_state)
        X_f_tr_t = pipe.fit_transform(X_f_tr, y_f_tr)
        X_f_va_t = pipe.transform(X_f_va)

        for c_val in c_values:
            clf = LogisticRegression(
                C=c_val,
                l1_ratio=0.0,
                solver="lbfgs",
                max_iter=1000,
                random_state=random_state,
            )
            clf.fit(X_f_tr_t, y_f_tr)
            proba = clf.predict_proba(X_f_va_t)[:, 1]
            fold_records.append(
                {
                    "C": c_val,
                    "fold": fold_idx,
                    "roc_auc": roc_auc_score(y_f_va, proba),
                    "log_loss": log_loss(y_f_va, proba),
                    "brier_score": brier_score_loss(y_f_va, proba),
                    "coef_l2_norm": float(np.linalg.norm(clf.coef_[0])),
                }
            )

    df = pd.DataFrame(fold_records)
    summary = (
        df.groupby("C", as_index=False)
        .agg(
            cv_roc_auc_mean=("roc_auc", "mean"),
            cv_roc_auc_std=("roc_auc", "std"),
            cv_log_loss_mean=("log_loss", "mean"),
            cv_brier_mean=("brier_score", "mean"),
            coef_l2_norm_mean=("coef_l2_norm", "mean"),
        )
        .sort_values("C")
        .reset_index(drop=True)
    )
    return summary


def get_model_specs(best_l2_c: float = 0.01, random_state: int = RANDOM_STATE) -> list[ModelSpec]:
    """Return the full Week 2 model comparison suite (Day 9 + Day 10)."""
    return [
        ModelSpec(
            name="LogReg (Vanilla MLE, C=1e6)",
            family="Linear / Logistic",
            estimator=LogisticRegression(
                C=1e6, l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=random_state
            ),
        ),
        ModelSpec(
            name=f"LogReg (L2 Ridge, C={best_l2_c})",
            family="Linear / Logistic",
            estimator=LogisticRegression(
                C=best_l2_c, l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=random_state
            ),
        ),
        ModelSpec(
            name="LogReg (L1 Lasso, C=0.05)",
            family="Linear / Logistic",
            estimator=LogisticRegression(
                C=0.05, l1_ratio=1.0, solver="liblinear", max_iter=1000, random_state=random_state
            ),
        ),
        ModelSpec(
            name=f"LogReg (L2 C={best_l2_c}, Class Weight Balanced)",
            family="Linear / Logistic",
            estimator=LogisticRegression(
                C=best_l2_c,
                l1_ratio=0.0,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=1000,
                random_state=random_state,
            ),
        ),
        ModelSpec(
            name=f"LogReg (L2 C={best_l2_c}, RandomUnderSampler)",
            family="Linear / Logistic",
            estimator=LogisticRegression(
                C=best_l2_c, l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=random_state
            ),
            use_rus=True,
        ),
        ModelSpec(
            name="Decision Tree (max_depth=6)",
            family="Tree / Ensemble",
            estimator=DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=50, random_state=random_state
            ),
        ),
        ModelSpec(
            name="Random Forest (120 trees, depth=12)",
            family="Tree / Ensemble",
            estimator=RandomForestClassifier(
                n_estimators=120,
                max_depth=12,
                min_samples_leaf=50,
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
        ModelSpec(
            name="LightGBM (300 trees, lr=0.05)",
            family="Tree / Ensemble",
            estimator=LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                min_child_samples=50,
                n_jobs=-1,
                random_state=random_state,
                verbose=-1,
            ),
        ),
    ]


def cross_validate_suite(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    specs: list[ModelSpec],
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run leak-free 5-fold StratifiedKFold CV across all models on identical folds."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_rows: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_f_tr, y_f_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_f_va, y_f_va = X_train.iloc[va_idx], y_train.iloc[va_idx]

        pipe = build_preprocessing_pipeline(X_f_tr, random_state=random_state)
        X_f_tr_t = pipe.fit_transform(X_f_tr, y_f_tr)
        X_f_va_t = pipe.transform(X_f_va)

        rus = RandomUnderSampler(random_state=random_state)
        X_f_tr_rus, y_f_tr_rus = rus.fit_resample(X_f_tr_t, y_f_tr)

        for spec in specs:
            clf = clone(spec.estimator)
            if spec.use_rus:
                clf.fit(X_f_tr_rus, y_f_tr_rus)
            else:
                clf.fit(X_f_tr_t, y_f_tr)

            proba = clf.predict_proba(X_f_va_t)[:, 1]
            zero_coefs = (
                int((clf.coef_[0] == 0).sum()) if hasattr(clf, "coef_") else np.nan
            )
            fold_rows.append(
                {
                    "model_name": spec.name,
                    "family": spec.family,
                    "fold": fold_idx,
                    "roc_auc": float(roc_auc_score(y_f_va, proba)),
                    "log_loss": float(log_loss(y_f_va, proba)),
                    "brier_score": float(brier_score_loss(y_f_va, proba)),
                    "zero_coefs": zero_coefs,
                }
            )

    raw_cv_df = pd.DataFrame(fold_rows)
    summary_df = (
        raw_cv_df.groupby(["model_name", "family"], as_index=False, sort=False)
        .agg(
            cv_roc_auc_mean=("roc_auc", "mean"),
            cv_roc_auc_std=("roc_auc", "std"),
            cv_log_loss_mean=("log_loss", "mean"),
            cv_brier_mean=("brier_score", "mean"),
            zero_coefs_mean=("zero_coefs", "mean"),
        )
        .sort_values("cv_roc_auc_mean", ascending=False)
        .reset_index(drop=True)
    )
    return summary_df, raw_cv_df
