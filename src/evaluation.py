"""Phase 5: threshold tuning on validation, single-pass test evaluation, odds ratios & error analysis."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import RANDOM_STATE, REPORTS_DIR
from src.features import DomainFeatureEngineer, build_preprocessing_pipeline
from src.modeling import (
    ModelSpec,
    cross_validate_suite,
    get_model_specs,
    load_splits,
    run_ols_diagnostic,
    tune_l2_regularization,
)


def find_best_f1_threshold(y_val: pd.Series, val_proba: np.ndarray) -> float:
    """Find the probability threshold maximizing Class-1 F1 strictly on validation data."""
    precision, recall, thresholds = precision_recall_curve(y_val, val_proba)
    # precision/recall have length len(thresholds) + 1
    p = precision[:-1]
    r = recall[:-1]
    denom = p + r
    f1_scores = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def compute_threshold_metrics(
    y_true: pd.Series,
    proba: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute Class-1 precision, recall, and F1 at a given probability threshold."""
    preds = (proba >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
    }


def extract_odds_ratios(
    logreg_estimator: Any,
    feature_names: list[str] | np.ndarray,
) -> pd.DataFrame:
    """Extract coefficients and Odds Ratios (exp(beta)) from a fitted LogisticRegression."""
    coefs = logreg_estimator.coef_[0]
    clean_names = [
        str(n).split("__", 1)[-1] for n in feature_names
    ]
    df = pd.DataFrame(
        {
            "feature": clean_names,
            "raw_feature_name": [str(n) for n in feature_names],
            "coefficient": coefs,
            "odds_ratio": np.exp(coefs),
            "abs_coef": np.abs(coefs),
        }
    )
    df["direction"] = np.where(
        df["odds_ratio"] > 1.0, "Raises default odds", "Lowers default odds"
    )
    return df.sort_values("abs_coef", ascending=False).reset_index(drop=True)


def run_error_analysis(
    X_test_raw: pd.DataFrame,
    y_test: pd.Series,
    test_proba: np.ndarray,
    threshold: float,
) -> tuple[dict[str, int], pd.DataFrame]:
    """Profile TP, FP, FN, TN errors on held-out test set for the winning model."""
    y_true = y_test.to_numpy()
    y_pred = (test_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    df_fe = DomainFeatureEngineer().transform(X_test_raw.copy())
    df_fe["y_true"] = y_true
    df_fe["y_pred"] = y_pred
    df_fe["pred_proba"] = test_proba

    conditions = [
        (df_fe["y_true"] == 1) & (df_fe["y_pred"] == 1),
        (df_fe["y_true"] == 0) & (df_fe["y_pred"] == 1),
        (df_fe["y_true"] == 1) & (df_fe["y_pred"] == 0),
        (df_fe["y_true"] == 0) & (df_fe["y_pred"] == 0),
    ]
    labels = ["TP (Caught Default)", "FP (False Alarm)", "FN (Missed Default)", "TN (Cleared Safe)"]
    df_fe["outcome_group"] = np.select(conditions, labels, default="Other")

    profile_cols = [
        c
        for c in (
            "pred_proba",
            "EXT_SOURCE_MEAN",
            "AGE_YEARS",
            "YEARS_EMPLOYED",
            "AMT_INCOME_TOTAL",
            "AMT_CREDIT",
            "CREDIT_INCOME_RATIO",
            "ANNUITY_CREDIT_RATIO",
        )
        if c in df_fe.columns
    ]
    profile_df = (
        df_fe.groupby("outcome_group")[profile_cols]
        .agg(["count", "median"])
    )
    # Flatten cleanly to count + medians
    counts = df_fe["outcome_group"].value_counts().rename("count")
    medians = df_fe.groupby("outcome_group")[profile_cols].median().round(4)
    summary_profile = medians.join(counts).loc[labels].reset_index()

    cm_dict = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
    return cm_dict, summary_profile


def fit_tune_and_evaluate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    specs: list[ModelSpec],
    cv_summary_df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Fit models on full train_split, tune thresholds on val_split, score test_split once."""
    pipe = build_preprocessing_pipeline(X_train, random_state=random_state)
    X_tr_t = pipe.fit_transform(X_train, y_train)
    X_val_t = pipe.transform(X_val)
    X_te_t = pipe.transform(X_test)
    feature_names = pipe.named_steps["preprocessor"].get_feature_names_out()

    rus = RandomUnderSampler(random_state=random_state)
    X_tr_rus, y_tr_rus = rus.fit_resample(X_tr_t, y_train)

    cv_lookup = cv_summary_df.set_index("model_name")
    rows = []
    fitted_models: dict[str, Any] = {}
    test_probas: dict[str, np.ndarray] = {}
    val_probas: dict[str, np.ndarray] = {}

    for spec in specs:
        clf = clone(spec.estimator)
        if spec.use_rus:
            clf.fit(X_tr_rus, y_tr_rus)
        else:
            clf.fit(X_tr_t, y_train)

        val_p = clf.predict_proba(X_val_t)[:, 1]
        test_p = clf.predict_proba(X_te_t)[:, 1]

        tuned_t = find_best_f1_threshold(y_val, val_p)
        m_def = compute_threshold_metrics(y_test, test_p, threshold=0.50)
        m_tuned = compute_threshold_metrics(y_test, test_p, threshold=tuned_t)

        cv_row = cv_lookup.loc[spec.name]
        rows.append(
            {
                "Model Name": spec.name,
                "Family": spec.family,
                "CV ROC-AUC Mean": round(float(cv_row["cv_roc_auc_mean"]), 4),
                "CV ROC-AUC Std": round(float(cv_row["cv_roc_auc_std"]), 4),
                "Test ROC-AUC": round(float(roc_auc_score(y_test, test_p)), 4),
                "Test PR-AUC": round(float(average_precision_score(y_test, test_p)), 4),
                "Precision @0.50": round(m_def["precision"], 4),
                "Recall @0.50": round(m_def["recall"], 4),
                "F1 @0.50": round(m_def["f1"], 4),
                "Tuned Threshold": round(tuned_t, 4),
                "Precision @Tuned": round(m_tuned["precision"], 4),
                "Recall @Tuned": round(m_tuned["recall"], 4),
                "F1 @Tuned": round(m_tuned["f1"], 4),
                "Log-Loss": round(float(log_loss(y_test, test_p)), 4),
                "Brier Score": round(float(brier_score_loss(y_test, test_p)), 4),
            }
        )
        fitted_models[spec.name] = clf
        val_probas[spec.name] = val_p
        test_probas[spec.name] = test_p

    leaderboard_df = (
        pd.DataFrame(rows)
        .sort_values("Test ROC-AUC", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "leaderboard": leaderboard_df,
        "fitted_models": fitted_models,
        "feature_names": feature_names,
        "val_probas": val_probas,
        "test_probas": test_probas,
        "pipeline": pipe,
    }


def run_full_evaluation_pipeline() -> dict[str, Any]:
    """Run Phase 4-5 modeling and evaluation experiments and save report tables."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train, X_val, y_val, X_test, y_test = load_splits()

    ols_summary = run_ols_diagnostic(X_train, y_train, X_val, y_val)
    l2_tuning_df = tune_l2_regularization(X_train, y_train)
    best_l2_c = float(
        l2_tuning_df.sort_values("cv_roc_auc_mean", ascending=False).iloc[0]["C"]
    )

    specs = get_model_specs(best_l2_c=best_l2_c, random_state=RANDOM_STATE)
    cv_summary_df, cv_raw_df = cross_validate_suite(X_train, y_train, specs=specs)

    eval_out = fit_tune_and_evaluate(
        X_train, y_train, X_val, y_val, X_test, y_test, specs=specs, cv_summary_df=cv_summary_df
    )

    # Winning Logistic Regression Odds Ratios (best unweighted L2 Ridge model)
    ridge_name = f"LogReg (L2 Ridge, C={best_l2_c})"
    odds_df = extract_odds_ratios(
        eval_out["fitted_models"][ridge_name], eval_out["feature_names"]
    )

    # Error analysis on top-ranked model on test set
    best_model_name = str(eval_out["leaderboard"].iloc[0]["Model Name"])
    best_threshold = float(eval_out["leaderboard"].iloc[0]["Tuned Threshold"])
    cm_dict, error_profile_df = run_error_analysis(
        X_test, y_test, eval_out["test_probas"][best_model_name], threshold=best_threshold
    )

    l2_tuning_df.to_csv(REPORTS_DIR / "phase4_l2_tuning.csv", index=False)
    cv_summary_df.to_csv(REPORTS_DIR / "phase4_cv_summary.csv", index=False)
    eval_out["leaderboard"].to_csv(REPORTS_DIR / "phase5_leaderboard.csv", index=False)
    odds_df.to_csv(REPORTS_DIR / "phase5_odds_ratios.csv", index=False)
    error_profile_df.to_csv(REPORTS_DIR / "phase5_error_analysis.csv", index=False)

    return {
        "ols_summary": ols_summary,
        "l2_tuning_df": l2_tuning_df,
        "best_l2_c": best_l2_c,
        "cv_summary_df": cv_summary_df,
        "cv_raw_df": cv_raw_df,
        "eval_out": eval_out,
        "odds_df": odds_df,
        "best_model_name": best_model_name,
        "cm_dict": cm_dict,
        "error_profile_df": error_profile_df,
    }


if __name__ == "__main__":
    out = run_full_evaluation_pipeline()
    print("Best L2 C:", out["best_l2_c"])
    print("\n=== Final Model Leaderboard ===")
    print(out["eval_out"]["leaderboard"].to_string(index=False))
    print("\nWinning model:", out["best_model_name"], "CM:", out["cm_dict"])
