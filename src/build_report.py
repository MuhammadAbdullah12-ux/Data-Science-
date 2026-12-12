"""Generate consolidated PDF report and Viva presentation slides from verified Phase 1-5 outputs."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SLIDES_DIR = PROJECT_ROOT / "slides"

GITHUB_URL = "https://github.com/MuhammadAbdullah12-ux/Data-Science-"


def _styled_table(data: list[list[str]], col_widths=None, font_size: int = 8) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b365d")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6f9")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _add_figure(story: list, img_path: Path, caption: str, max_width_cm: float = 16.5, max_height_cm: float = 9.5) -> None:
    if not img_path.exists():
        return
    img = Image(str(img_path))
    aspect = img.imageHeight / float(img.imageWidth)
    width = max_width_cm * cm
    height = width * aspect
    if height > max_height_cm * cm:
        height = max_height_cm * cm
        width = height / aspect
    img.drawWidth = width
    img.drawHeight = height
    img.hAlign = "CENTER"
    story.append(img)
    cap_style = ParagraphStyle(
        "Caption", fontName="Helvetica-Oblique", fontSize=8.5, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceBefore=3, spaceAfter=8
    )
    story.append(Paragraph(caption, cap_style))


def build_consolidated_pdf_report() -> Path:
    """Build reports/Home_Credit_Default_Risk_Report.pdf."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "Home_Credit_Default_Risk_Report.pdf"

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=15, textColor=colors.HexColor("#1b365d"), spaceBefore=10, spaceAfter=6)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#2b5c8f"), spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13, spaceAfter=5)
    title_style = ParagraphStyle("TitleCustom", fontName="Helvetica-Bold", fontSize=22, alignment=TA_CENTER, textColor=colors.HexColor("#1b365d"), spaceAfter=8)
    subtitle_style = ParagraphStyle("SubCustom", fontName="Helvetica", fontSize=11, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceAfter=14)

    leaderboard_df = pd.read_csv(REPORTS_DIR / "phase5_leaderboard.csv")
    chi2_df = pd.read_csv(REPORTS_DIR / "phase2_chi_square_results.csv")
    mw_df = pd.read_csv(REPORTS_DIR / "phase2_mann_whitney_results.csv")
    odds_df = pd.read_csv(REPORTS_DIR / "phase5_odds_ratios.csv")
    err_df = pd.read_csv(REPORTS_DIR / "phase5_error_analysis.csv")
    l2_df = pd.read_csv(REPORTS_DIR / "phase4_l2_tuning.csv")

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
    )
    story: list = []

    # --- Cover & Work Distribution Page ---
    story.append(Spacer(1, 0.8 * cm))
    story.append(Paragraph("National University of Computer & Emerging Sciences — Department of Software Engineering", ParagraphStyle("Univ", fontName="Helvetica-Bold", fontSize=11, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceAfter=10)))
    story.append(Paragraph("Home Credit Default Risk", title_style))
    story.append(Paragraph("Leak-Free End-to-End Credit Risk Modeling & Explainability Report", subtitle_style))
    story.append(
        Paragraph(
            f"<b>Team:</b> Muhammad Abdullah (23F-0509) &amp; Nirmal Muskan (23F-0787)<br/>"
            f"<b>Course:</b> Data Science (Fall 2026) &nbsp;|&nbsp; <b>Instructors:</b> Dr. Rabia Maqsood, Mrs. Faryal Saud<br/>"
            f"<b>GitHub Repository:</b> {GITHUB_URL}<br/>"
            f"<b>Reproducibility Seed:</b> RANDOM_STATE = 42",
            ParagraphStyle("Meta", fontSize=9.5, alignment=TA_CENTER, leading=14, spaceAfter=16),
        )
    )

    story.append(Paragraph("Work Distribution", h1))
    story.append(
        Paragraph(
            "Both team members cross-reviewed every script and notebook; the reviewer ran the lead's code end-to-end and verified anti-leakage boundaries.",
            body,
        )
    )
    work_rows = [
        ["Lifecycle Phase / Area", "Lead", "Reviewer", "Primary Deliverables"],
        ["Phase 1: Data Acquisition, Cleaning & 70/15/15 Split", "Muhammad Abdullah\n(23F-0509)", "Nirmal Muskan\n(23F-0787)", "src/data_loader.py, src/cleaning.py, notebook 01"],
        ["Phase 2: EDA & Statistical Hypothesis Testing", "Nirmal Muskan\n(23F-0787)", "Muhammad Abdullah\n(23F-0509)", "src/eda.py, notebook 02, Phase 2 charts & tests"],
        ["Phase 3: Feature Engineering & ColumnTransformer", "Muhammad Abdullah\n(23F-0509)", "Nirmal Muskan\n(23F-0787)", "src/features.py, notebook 03"],
        ["Phase 4: OLS Diagnostic, Logistic Suite & Trees", "Nirmal Muskan / Muhammad Abdullah", "Muhammad Abdullah / Nirmal Muskan", "src/modeling.py, notebook 04"],
        ["Phase 5: Thresholds, Odds Ratios & Error Analysis", "Nirmal Muskan\n(23F-0787)", "Muhammad Abdullah\n(23F-0509)", "src/evaluation.py, notebook 05"],
        ["Phase 6: Final Report, README & Viva Slides", "Both", "Both", "README.md, PDF Report, slides/"],
    ]
    story.append(_styled_table(work_rows, col_widths=[5.0 * cm, 3.0 * cm, 3.0 * cm, 6.3 * cm], font_size=8.0))
    story.append(PageBreak())

    # --- Section 1: Problem & Phase 1 ---
    story.append(Paragraph("1. Project Overview & Phase 1: Data Cleaning", h1))
    story.append(
        Paragraph(
            "We predict whether a loan applicant experiences payment difficulties (<b>TARGET = 1</b>, 8.07% of cases) or repays on time "
            "(<b>TARGET = 0</b>, 91.93%). Because of severe 11.4:1 class imbalance, a naive all-zero model reaches 91.93% accuracy with 0% recall; "
            "therefore, ROC-AUC is our primary discrimination metric alongside precision, recall, F1, Log-Loss, and Brier Score.",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>Dataset Verification:</b> application_train.csv has <b>307,511 x 122</b> rows/columns (0 exact duplicates) and application_test.csv has "
            "<b>48,744 x 121</b> (no TARGET column). Sixty-eight columns exhibit raw or sentinel missingness:",
            body,
        )
    )
    clean_rows = [
        ["Mechanism", "Representative Columns", "Evidence Observed", "Remediation Decision"],
        ["Structural", "OWN_CAR_AGE (65.99%)", "100.0% missing when FLAG_OWN_CAR == 'N'", "Add missing flag; set 0 when no car, train median otherwise"],
        ["Structural", "DAYS_EMPLOYED (365243)", "55,374 rows (18.01%); 100% match ORGANIZATION_TYPE=='XNA'", "Flag DAYS_EMPLOYED_ANOM=1, replace 365243 with NaN"],
        ["MAR", "Housing *_AVG/_MODE/_MEDI", "47 columns (47.4%-69.9% missing)", "Keep HAS_HOUSING_INFO_FLAG, drop >=45% missing housing cols"],
        ["MAR", "EXT_SOURCE_1 (56.38%)", "High credit-risk signal despite >50% missing", "Protected from drop; add EXT_SOURCE_1_MISSING + train median"],
        ["MCAR / Low", "EXT_SOURCE_2, AMT_GOODS_PRICE", "< 0.5% missing", "Train-only median/mode imputation; Winsorize amounts at 99.9th pct"],
    ]
    story.append(_styled_table(clean_rows, col_widths=[2.3 * cm, 4.3 * cm, 5.2 * cm, 5.5 * cm], font_size=8))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "<b>Strict Anti-Leakage Split:</b> After applying only stateless row-level fixes, application_train.csv was stratified (70/15/15, RANDOM_STATE=42) into "
            "<b>train_split (215,257)</b>, <b>val_split (46,127)</b>, and <b>test_split (46,127)</b> — all preserving an exact <b>8.073%</b> default rate. "
            "All drops, 99.9th-percentile outlier caps (taming AMT_INCOME_TOTAL max=117,000,000), medians, modes, scalers, and encoders are fit strictly on training data.",
            body,
        )
    )

    # --- Section 2: Phase 2 EDA & Stats ---
    story.append(Paragraph("2. Phase 2: Exploratory Data Analysis & Statistical Testing", h1))
    _add_figure(
        story,
        FIGURES_DIR / "phase2_continuous_kde_grid.png",
        "Figure 1: KDE risk profiles on training split — lower EXT_SOURCE_2/3, younger age, and shorter employment tenure shift toward default.",
    )
    _add_figure(
        story,
        FIGURES_DIR / "phase2_categorical_default_rates.png",
        "Figure 2: Categorical default rates with sample counts — highlights high-risk occupations/income types while flagging tiny-n noise.",
    )
    story.append(PageBreak())

    story.append(Paragraph("2.1 Correlation & Hypothesis Tests (Effect Sizes Reported)", h2))
    _add_figure(
        story,
        FIGURES_DIR / "phase2_correlation_heatmap.png",
        "Figure 3: Correlation heatmap of TARGET and top associated numeric predictors (AMT_CREDIT and AMT_GOODS_PRICE exhibit high collinearity).",
        max_height_cm=8.0,
    )

    mw_rows = [["Numeric Feature", "Median (Safe=0)", "Median (Default=1)", "p-value", "Rank-Biserial r"]]
    for _, r in mw_df.head(6).iterrows():
        mw_rows.append([str(r["feature"]), f"{r['median_target_0']:.3f}", f"{r['median_target_1']:.3f}", f"{r['p_value']:.2e}", f"{r['rank_biserial_r']:.4f}"])
    story.append(_styled_table(mw_rows, col_widths=[5.2 * cm, 3.0 * cm, 3.3 * cm, 2.8 * cm, 3.0 * cm], font_size=8))
    story.append(Spacer(1, 0.2 * cm))

    chi_rows = [["Categorical Feature", "Categories", "Chi-Square", "p-value", "Cramer's V"]]
    for _, r in chi2_df.head(5).iterrows():
        chi_rows.append([str(r["feature"]), str(int(r["categories"])), f"{r['chi2']:.1f}", f"{r['p_value']:.2e}", f"{r['cramers_v']:.4f}"])
    story.append(_styled_table(chi_rows, col_widths=[5.2 * cm, 2.5 * cm, 3.2 * cm, 3.2 * cm, 3.2 * cm], font_size=8))

    # --- Section 3: Phase 3 & Phase 4 ---
    story.append(PageBreak())
    story.append(Paragraph("3. Phase 3: Feature Engineering & Leak-Free Pipeline", h1))
    story.append(
        Paragraph(
            "We engineered 11 domain features including <b>CREDIT_INCOME_RATIO</b>, <b>ANNUITY_INCOME_RATIO</b>, <b>ANNUITY_CREDIT_RATIO</b>, "
            "<b>CREDIT_GOODS_RATIO</b>, <b>EMPLOYED_TO_AGE_RATIO</b>, <b>INCOME_PER_PERSON</b>, <b>EXT_SOURCE_MEAN / STD / COUNT</b>, and log-amounts. "
            "Our scikit-learn <b>ColumnTransformer</b> applies <b>SimpleImputer(median) + RobustScaler</b> to numerics, <b>OneHotEncoder</b> to low-cardinality "
            "categoricals (<=10 levels), and in-fold <b>TargetEncoder(cv=5, random_state=42) + RobustScaler</b> to ORGANIZATION_TYPE (58 levels) and OCCUPATION_TYPE (19 levels), "
            "producing a leak-free <b>143-feature</b> matrix with <b>0 NaNs</b> and SK_ID_CURR excluded.",
            body,
        )
    )

    story.append(Paragraph("4. Phase 4: OLS Diagnostic, Logistic Suite & Tree Ensembles", h1))
    _add_figure(
        story,
        FIGURES_DIR / "phase4_ols_diagnostics.png",
        "Figure 4: OLS Linear Regression failures — predictions violate [0, 1] bounds, residuals form heteroscedastic bands, and extreme incomes shift slopes.",
        max_height_cm=6.8,
    )
    l2_rows = [["L2 Strength C", "CV ROC-AUC (mean ± std)", "CV Log-Loss", "CV Brier", "Coef L2 Norm ||w||_2"]]
    for _, r in l2_df.iterrows():
        l2_rows.append([str(r["C"]), f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f}", f"{r['cv_log_loss_mean']:.4f}", f"{r['cv_brier_mean']:.4f}", f"{r['coef_l2_norm_mean']:.4f}"])
    story.append(_styled_table(l2_rows, col_widths=[2.6 * cm, 4.5 * cm, 3.2 * cm, 3.2 * cm, 3.8 * cm], font_size=8))
    story.append(Spacer(1, 0.2 * cm))
    _add_figure(
        story,
        FIGURES_DIR / "phase4_l2_shrinkage_and_lasso.png",
        "Figure 5: L2 shrinkage curve (||w||_2 shrinks smoothly as C drops) and calibration impact (class weighting / RUS raise Log-Loss).",
        max_height_cm=6.5,
    )

    # --- Section 4: Phase 5 Leaderboard, ROC/PR, Odds Ratios, Error Analysis ---
    story.append(PageBreak())
    story.append(Paragraph("5. Phase 5: Final Leaderboard, Thresholds & Explainability", h1))
    story.append(
        Paragraph(
            "Thresholds were tuned strictly on <b>val_split</b> to maximize Class-1 F1, and the held-out <b>test_split (n = 46,127)</b> was scored once.",
            body,
        )
    )
    lb_rows = [["Model Name", "CV AUC (mean±std)", "Test AUC", "P/R/F1 @0.50", "Thresh", "P/R/F1 @Tuned", "LogLoss / Brier"]]
    for _, r in leaderboard_df.iterrows():
        lb_rows.append(
            [
                str(r["Model Name"]),
                f"{r['CV ROC-AUC Mean']:.4f}±{r['CV ROC-AUC Std']:.4f}",
                f"{r['Test ROC-AUC']:.4f}",
                f"{r['Precision @0.50']:.2f}/{r['Recall @0.50']:.2f}/{r['F1 @0.50']:.2f}",
                f"{r['Tuned Threshold']:.3f}",
                f"{r['Precision @Tuned']:.2f}/{r['Recall @Tuned']:.2f}/{r['F1 @Tuned']:.2f}",
                f"{r['Log-Loss']:.4f}/{r['Brier Score']:.4f}",
            ]
        )
    story.append(_styled_table(lb_rows, col_widths=[4.6 * cm, 2.7 * cm, 1.5 * cm, 2.5 * cm, 1.3 * cm, 2.5 * cm, 2.2 * cm], font_size=7))
    story.append(Spacer(1, 0.25 * cm))
    _add_figure(
        story,
        FIGURES_DIR / "phase5_roc_pr_curves.png",
        "Figure 6: Combined held-out test ROC and Precision-Recall curves across Logistic Regression and Tree ensembles.",
        max_height_cm=7.0,
    )

    story.append(PageBreak())
    story.append(Paragraph("5.1 Odds Ratios (Winning L2 Logistic Regression) & Error Analysis", h2))
    _add_figure(
        story,
        FIGURES_DIR / "phase5_odds_ratios.png",
        "Figure 7: Top Odds Ratios (exp(beta)) from L2 Logistic Regression — values >1 increase default odds, values <1 protect against default.",
        max_height_cm=7.2,
    )
    err_cols = list(err_df.columns)
    err_rows = [[str(c) for c in err_cols[:7]]]
    for _, r in err_df.iterrows():
        err_rows.append([str(r[c]) if isinstance(r[c], (str, int)) else f"{float(r[c]):.3f}" for c in err_cols[:7]])
    story.append(_styled_table(err_rows, font_size=7.5))
    story.append(Spacer(1, 0.2 * cm))
    _add_figure(
        story,
        FIGURES_DIR / "phase5_error_analysis_cm.png",
        "Figure 8: Test confusion matrix of the winning model (LightGBM) at its validation-tuned threshold.",
        max_height_cm=5.8,
    )

    doc.build(story)
    return out_path


def build_viva_slides_pdf() -> Path:
    """Build slides/Home_Credit_Viva_Slides.pdf (16:9 presentation deck)."""
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SLIDES_DIR / "Home_Credit_Viva_Slides.pdf"

    page_size = (29.7 * cm, 16.7 * cm)  # 16:9 widescreen
    doc = SimpleDocTemplate(
        str(out_path), pagesize=page_size, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.4 * cm, bottomMargin=1.2 * cm
    )

    leaderboard_df = pd.read_csv(REPORTS_DIR / "phase5_leaderboard.csv")
    best_row = leaderboard_df.iloc[0]

    s_title = ParagraphStyle("SlideTitle", fontName="Helvetica-Bold", fontSize=22, textColor=colors.HexColor("#1b365d"), spaceAfter=10)
    s_sub = ParagraphStyle("SlideSub", fontName="Helvetica", fontSize=13, textColor=colors.HexColor("#475569"), spaceAfter=12)
    s_body = ParagraphStyle("SlideBody", fontName="Helvetica", fontSize=12.5, leading=18, spaceAfter=8)

    story: list = []

    # Slide 1: Title
    story.append(Spacer(1, 2.2 * cm))
    story.append(Paragraph("Home Credit Default Risk: End-to-End Credit Scoring", ParagraphStyle("Hero", fontName="Helvetica-Bold", fontSize=28, alignment=TA_CENTER, textColor=colors.HexColor("#1b365d"), spaceAfter=14)))
    story.append(Paragraph("Muhammad Abdullah (23F-0509) &amp; Nirmal Muskan (23F-0787) | Data Science Fall 2026", ParagraphStyle("HeroSub", fontName="Helvetica", fontSize=13, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceAfter=6)))
    story.append(Paragraph(f"GitHub: {GITHUB_URL}", ParagraphStyle("HeroUrl", fontName="Helvetica", fontSize=11, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceAfter=18)))
    story.append(_styled_table([
        ["Muhammad Abdullah (23F-0509) — Lead", "Nirmal Muskan (23F-0787) — Lead", "Joint"],
        ["Phase 1 (Cleaning & Split); Phase 3 (Feature Pipeline); Phase 4 (Tree Ensembles)", "Phase 2 (EDA & Stats); Phase 4 (OLS & Logistic Suite); Phase 5 (Evaluation & Explainability)", "Phase 6 (Report, README & Viva)"],
    ], col_widths=[8.8 * cm, 9.2 * cm, 7.5 * cm], font_size=10))
    story.append(PageBreak())

    # Slide 2: Problem & Imbalance
    story.append(Paragraph("1. Problem Statement & Severe Class Imbalance", s_title))
    story.append(Paragraph("• Goal: Predict payment difficulties (<b>TARGET = 1</b>: 8.07%) vs. on-time repayment (<b>TARGET = 0</b>: 91.93%).", s_body))
    story.append(Paragraph("• Why Accuracy Fails: Predicting 0 for everyone gets <b>91.93% accuracy</b> but catches <b>0%</b> of defaults (ROC-AUC = 0.50).", s_body))
    story.append(Paragraph("• Evaluation Metrics: ROC-AUC (primary), Precision/Recall/F1 at 0.50 & tuned thresholds, Log-Loss & Brier Score.", s_body))
    _add_figure(story, FIGURES_DIR / "phase2_target_imbalance.png", "Target imbalance across 215,257 training applications.", max_width_cm=14.0, max_height_cm=6.8)
    story.append(PageBreak())

    # Slide 3: Cleaning & Anti-Leakage
    story.append(Paragraph("2. Phase 1: Data Audit, Anomalies & Anti-Leakage Split", s_title))
    story.append(Paragraph("• Verified raw shapes: <b>307,511 x 122</b> (train) and <b>48,744 x 121</b> (test, unlabelled).", s_body))
    story.append(Paragraph("• <b>DAYS_EMPLOYED = 365243</b> (55,374 rows) overlaps 100% with <b>ORGANIZATION_TYPE = XNA</b> (Pensioners/Unemployed) -> flagged via DAYS_EMPLOYED_ANOM and set to NaN.", s_body))
    story.append(Paragraph("• <b>OWN_CAR_AGE</b> is 100% missing when FLAG_OWN_CAR == 'N' (Structural Null) -> imputed 0 for non-owners.", s_body))
    story.append(Paragraph("• Stratified <b>70/15/15 split</b> (RANDOM_STATE=42) performed BEFORE fitting any imputer, 99.9th-pct cap (taming 117M income), scaler, or encoder.", s_body))
    story.append(PageBreak())

    # Slide 4: EDA & Statistical Tests
    story.append(Paragraph("3. Phase 2: Key Risk Drivers (EDA & Effect Sizes)", s_title))
    _add_figure(story, FIGURES_DIR / "phase2_continuous_kde_grid.png", "EXT_SOURCE_2/3, Age, and Years Employed strongly separate defaulters from safe borrowers.", max_width_cm=22.0, max_height_cm=10.5)
    story.append(PageBreak())

    # Slide 5: Feature Engineering & ColumnTransformer
    story.append(Paragraph("4. Phase 3: Feature Engineering & Preprocessing Pipeline", s_title))
    story.append(Paragraph("• Domain ratios: <b>CREDIT_INCOME_RATIO</b>, <b>ANNUITY_INCOME_RATIO</b>, <b>ANNUITY_CREDIT_RATIO</b>, <b>CREDIT_GOODS_RATIO</b>, <b>EMPLOYED_TO_AGE_RATIO</b>, <b>INCOME_PER_PERSON</b>, <b>EXT_SOURCE_MEAN</b>.", s_body))
    story.append(Paragraph("• <b>ColumnTransformer:</b> SimpleImputer + <b>RobustScaler</b> (numerics), <b>OneHotEncoder</b> (low-card categoricals), and in-fold <b>TargetEncoder(cv=5)</b> (ORGANIZATION_TYPE & OCCUPATION_TYPE).", s_body))
    story.append(Paragraph("• Output: <b>143</b> clean features with <b>0 NaNs</b> and <b>SK_ID_CURR</b> excluded.", s_body))
    story.append(PageBreak())

    # Slide 6: Why OLS Fails
    story.append(Paragraph("5. Phase 4: Why OLS Linear Regression Fails", s_title))
    _add_figure(story, FIGURES_DIR / "phase4_ols_diagnostics.png", "Out-of-range predictions (<0 or >1), heteroscedastic two-band residuals, and outlier sensitivity.", max_width_cm=23.0, max_height_cm=10.5)
    story.append(PageBreak())

    # Slide 7: Logistic Suite & Tree Ensembles
    story.append(Paragraph("6. Phase 4: Logistic Regression Suite & Tree Models", s_title))
    _add_figure(story, FIGURES_DIR / "phase4_l2_shrinkage_and_lasso.png", "L2 Ridge shrinks ||w||_2; L1 Lasso zeros redundant features; class_weight/RUS inflate Log-Loss.", max_width_cm=22.5, max_height_cm=10.0)
    story.append(PageBreak())

    # Slide 8: Final Leaderboard & Curves
    story.append(Paragraph("7. Phase 5: Held-Out Test Leaderboard & Curves", s_title))
    story.append(
        Paragraph(
            f"Winning Model: <b>{best_row['Model Name']}</b> | CV ROC-AUC = <b>{best_row['CV ROC-AUC Mean']:.4f} ± {best_row['CV ROC-AUC Std']:.4f}</b> | "
            f"Test ROC-AUC = <b>{best_row['Test ROC-AUC']:.4f}</b> | Log-Loss = <b>{best_row['Log-Loss']:.4f}</b>",
            s_sub,
        )
    )
    _add_figure(story, FIGURES_DIR / "phase5_roc_pr_curves.png", "Test ROC and Precision-Recall curves across all model families.", max_width_cm=22.0, max_height_cm=9.5)
    story.append(PageBreak())

    # Slide 9: Odds Ratios & Error Analysis
    story.append(Paragraph("8. Explainability: Odds Ratios & Error Analysis", s_title))
    _add_figure(story, FIGURES_DIR / "phase5_odds_ratios.png", "Winning L2 Logistic Regression Odds Ratios (exp(beta)) and test error drivers.", max_width_cm=21.0, max_height_cm=9.8)
    story.append(PageBreak())

    # Slide 10: Takeaways & Viva Readiness
    story.append(Paragraph("9. Key Takeaways & Anti-Leakage Checklist", s_title))
    story.append(Paragraph("• All preprocessing, TargetEncoder, and RandomUnderSampler executed strictly inside CV/training folds.", s_body))
    story.append(Paragraph("• LightGBM captured non-linear interactions (EXT_SOURCEs + repayment ratios) best while preserving calibrated probabilities.", s_body))
    story.append(Paragraph("• Threshold tuning on validation trades false alarms (FP) against missed defaults (FN) based on bank cost tolerance.", s_body))
    story.append(Paragraph("• Reproducible end-to-end from raw CSVs using RANDOM_STATE = 42.", s_body))

    doc.build(story)
    return out_path


if __name__ == "__main__":
    rep = build_consolidated_pdf_report()
    sld = build_viva_slides_pdf()
    print("Generated report:", rep)
    print("Generated slides:", sld)
