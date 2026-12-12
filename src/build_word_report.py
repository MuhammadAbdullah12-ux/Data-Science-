"""Generate a clean, professional Microsoft Word (.docx) final project report."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

GITHUB_URL = "https://github.com/MuhammadAbdullah12-ux/Data-Science-"
NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x47, 0x55, 0x69)
DARK = RGBColor(0x1E, 0x29, 0x3B)


def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_table_borders(table, border_color: str = "CBD5E1") -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _repeat_header_row(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))


def _add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("Home Credit Default Risk — Data Science Project (Fall 2026)   |   Page ")
    r1.font.name = "Calibri"
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = SLATE

    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)


def _add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    p_pr = p._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="1B365D"/></w:pBdr>'
    )
    p_pr.append(p_bdr)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(14.5)
    run.font.bold = True
    run.font.color.rgb = NAVY


def _add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(11.5)
    run.font.bold = True
    run.font.color.rgb = NAVY


def _add_body(doc: Document, text: str, space_after: float = 6.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(10.5)
    run.font.color.rgb = DARK


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    if lead:
        r_lead = p.add_run(lead + " ")
        r_lead.font.name = "Calibri"
        r_lead.font.size = Pt(10)
        r_lead.font.bold = True
        r_lead.font.color.rgb = DARK
    r_txt = p.add_run(text)
    r_txt.font.name = "Calibri"
    r_txt.font.size = Pt(10)
    r_txt.font.color.rgb = DARK


def _add_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float] | None = None,
    font_size: float = 8.5,
) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_borders(table)

    hdr_cells = table.rows[0].cells
    _repeat_header_row(table.rows[0])
    for idx, text in enumerate(headers):
        cell = hdr_cells[idx]
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[idx])
        _set_cell_shading(cell, "1B365D")
        _set_cell_margins(cell, top=90, bottom=90, left=90, right=90)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for row_idx, row_data in enumerate(rows):
        row_cells = table.rows[row_idx + 1].cells
        bg = "F8FAFC" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, val in enumerate(row_data):
            cell = row_cells[col_idx]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[col_idx])
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=70, bottom=70, left=90, right=90)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 6.2) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.font.name = "Calibri"
    r.font.size = Pt(9)
    r.font.italic = True
    r.font.color.rgb = SLATE


def build_word_report() -> Path:
    """Create reports/Home_Credit_Default_Risk_Report.docx."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "Home_Credit_Default_Risk_Report.docx"

    leaderboard_df = pd.read_csv(REPORTS_DIR / "phase5_leaderboard.csv")
    chi2_df = pd.read_csv(REPORTS_DIR / "phase2_chi_square_results.csv")
    mw_df = pd.read_csv(REPORTS_DIR / "phase2_mann_whitney_results.csv")
    l2_df = pd.read_csv(REPORTS_DIR / "phase4_l2_tuning.csv")
    odds_df = pd.read_csv(REPORTS_DIR / "phase5_odds_ratios.csv")
    err_df = pd.read_csv(REPORTS_DIR / "phase5_error_analysis.csv")

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    section.different_first_page_header_footer = True
    _add_page_number_footer(section)

    # --- Cover Page ---
    for _ in range(3):
        doc.add_paragraph()

    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_uni.add_run("National University of Computer & Emerging Sciences\nDepartment of Software Engineering")
    r.font.name = "Calibri"
    r.font.size = Pt(12.5)
    r.font.bold = True
    r.font.color.rgb = SLATE

    p_space = doc.add_paragraph()
    p_space.paragraph_format.space_before = Pt(24)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_title.add_run("Home Credit Default Risk")
    r.font.name = "Calibri"
    r.font.size = Pt(26)
    r.font.bold = True
    r.font.color.rgb = NAVY

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(28)
    r = p_sub.add_run("Course Project Report — Credit Risk Modeling, Calibration & Explainability")
    r.font.name = "Calibri"
    r.font.size = Pt(13)
    r.font.color.rgb = SLATE

    cover_rows = [
        ["Submitted By", "Muhammad Abdullah (23F-0509)\nNirmal Muskan (23F-0787)"],
        ["Course", "Data Science (Fall 2026)"],
        ["Instructors", "Dr. Rabia Maqsood, Mrs. Faryal Saud"],
        ["GitHub Repository", GITHUB_URL],
        ["Random Seed", "RANDOM_STATE = 42"],
    ]
    _add_table(doc, ["Project Detail", "Information"], cover_rows, col_widths_cm=[4.8, 12.2], font_size=10)

    doc.add_page_break()

    # --- Work Distribution Page (Required at start of report) ---
    _add_heading_1(doc, "Work Distribution")
    _add_body(
        doc,
        "Both group members contributed across the full project. For each phase, one member wrote the primary implementation "
        "while the other reviewed the code, ran the scripts independently, and checked for data leakage before merging.",
    )
    work_rows = [
        [
            "Phase 1: Data Cleaning & Splitting",
            "Muhammad Abdullah (23F-0509)",
            "Nirmal Muskan (23F-0787)",
            "src/data_loader.py, src/cleaning.py, notebooks/01_phase1_data_cleaning.ipynb",
        ],
        [
            "Phase 2: EDA & Statistical Tests",
            "Nirmal Muskan (23F-0787)",
            "Muhammad Abdullah (23F-0509)",
            "src/eda.py, notebooks/02_phase2_eda_and_statistics.ipynb",
        ],
        [
            "Phase 3: Feature Engineering & Pipeline",
            "Muhammad Abdullah (23F-0509)",
            "Nirmal Muskan (23F-0787)",
            "src/features.py, notebooks/03_phase3_feature_engineering.ipynb",
        ],
        [
            "Phase 4: OLS & Logistic Regression",
            "Nirmal Muskan (23F-0787)",
            "Muhammad Abdullah (23F-0509)",
            "src/modeling.py, notebooks/04_phase4_binary_classification_modeling.ipynb",
        ],
        [
            "Phase 4: Tree & Boosting Models",
            "Muhammad Abdullah (23F-0509)",
            "Nirmal Muskan (23F-0787)",
            "src/modeling.py, notebooks/04_phase4_binary_classification_modeling.ipynb",
        ],
        [
            "Phase 5: Evaluation & Explainability",
            "Nirmal Muskan (23F-0787)",
            "Muhammad Abdullah (23F-0509)",
            "src/evaluation.py, notebooks/05_phase5_evaluation_and_explainability.ipynb",
        ],
        [
            "Phase 6: Documentation & Report",
            "Both Members",
            "Both Members",
            "README.md, requirements.txt, consolidated report",
        ],
    ]
    _add_table(
        doc,
        ["Project Area", "Lead", "Reviewer", "Files Delivered"],
        work_rows,
        col_widths_cm=[4.8, 3.8, 3.8, 4.6],
        font_size=8.5,
    )

    doc.add_page_break()

    # --- Section 1: Problem Statement & Evaluation ---
    _add_heading_1(doc, "1. Problem Statement and Evaluation Setup")
    _add_body(
        doc,
        "Lending institutions regularly receive applications from people who have limited traditional credit histories. "
        "Approving borrowers who later default leads to direct financial losses, while turning away reliable applicants "
        "costs the lender healthy business. In this project, we predict whether an applicant will face payment difficulties "
        "(TARGET = 1) or repay on time (TARGET = 0) using the Home Credit application dataset.",
    )
    _add_body(
        doc,
        "In the training file, only 8.07% of loans belong to TARGET = 1 (24,825 defaults versus 282,686 repaid loans). "
        "Because of this 11.4 to 1 imbalance, standard accuracy is misleading: a model that predicts 0 for every applicant "
        "scores 91.93% accuracy while catching none of the defaulters (ROC-AUC = 0.50). To evaluate models fairly, we use "
        "ROC-AUC as our main ranking metric, alongside Class-1 Precision, Recall, and F1 at both the default 0.50 cutoff and "
        "a validation-tuned cutoff, plus Log-Loss and Brier Score to measure probability calibration.",
    )

    # --- Section 2: Phase 1 ---
    _add_heading_1(doc, "2. Phase 1: Data Cleaning and Anti-Leakage Split")
    _add_heading_2(doc, "2.1 Dataset Verification and Schema Audit")
    _add_body(
        doc,
        "After downloading the dataset from Google Classroom, we verified the exact row and column counts before writing any "
        "modeling code. Each row in the application tables corresponds to a single loan application identified by SK_ID_CURR, "
        "with zero exact duplicate rows in either file.",
    )
    _add_table(
        doc,
        ["File Name", "Rows", "Columns", "Duplicate Rows", "Role in Project"],
        [
            ["application_train.csv", "307,511", "122", "0", "Model training, 5-fold CV, validation, and held-out testing (includes TARGET)"],
            ["application_test.csv", "48,744", "121", "0", "Unlabelled inference file without TARGET (kept separate; not used for scoring)"],
            ["HomeCredit_columns_description.csv", "122 (filtered)", "5", "—", "Official column dictionary defining feature groups"],
        ],
        col_widths_cm=[4.8, 1.8, 1.7, 2.1, 6.6],
        font_size=8.5,
    )

    _add_heading_2(doc, "2.2 Missing Value Taxonomy and Anomalies")
    _add_body(
        doc,
        "Sixty-eight columns in application_train.csv contain either standard null values or placeholder anomalies. Rather than "
        "applying one blanket rule, we grouped missing values into Structural nulls, Missing at Random (MAR), and Missing "
        "Completely at Random (MCAR):",
    )
    _add_table(
        doc,
        ["Mechanism", "Columns / Group", "What We Observed", "Cleaning Decision"],
        [
            [
                "Structural",
                "OWN_CAR_AGE (65.99% missing)",
                "Missing for 100.00% of applicants with FLAG_OWN_CAR == 'N', and only 0.0048% when 'Y'.",
                "Add OWN_CAR_AGE_MISSING flag; set to 0 when applicant owns no car, and train median otherwise.",
            ],
            [
                "Structural",
                "DAYS_EMPLOYED == 365243 (18.01%)",
                "55,374 rows in train (9,274 in test) hold 365243 (~1,000 years); 100% match ORGANIZATION_TYPE == 'XNA' (55,352 Pensioners, 22 Unemployed).",
                "Flag DAYS_EMPLOYED_ANOM = 1, replace 365243 with NaN, rename ORGANIZATION_TYPE 'XNA' to 'Not_Employed_XNA'.",
            ],
            [
                "MAR",
                "47 Building / Housing columns (*_AVG/_MODE/_MEDI)",
                "47.40% to 69.87% missing across redundant average, mode, and median apartment metrics.",
                "Preserve HAS_HOUSING_INFO_FLAG, then drop columns with >=45% missingness.",
            ],
            [
                "MAR (Protected)",
                "EXT_SOURCE_1 (56.38% missing)",
                "Over 50% missing, but one of the strongest default predictors when available.",
                "Protect from dropping; add EXT_SOURCE_1_MISSING flag and impute with training median.",
            ],
            [
                "MAR",
                "OCCUPATION_TYPE (31.35%) & AMT_REQ_CREDIT_BUREAU_* (13.50%)",
                "Missing mainly when applicant is retired/unemployed or no bureau enquiry report exists.",
                "Add missingness flags; fill OCCUPATION_TYPE with 'Missing' and bureau counts with train median.",
            ],
            [
                "MCAR / Rare",
                "EXT_SOURCE_2 (0.21%), AMT_GOODS_PRICE (0.09%), CODE_GENDER ('XNA'=4)",
                "Very small missing counts; CODE_GENDER has only 4 'XNA' entries in train (0 in test).",
                "Convert rare 'XNA' / 'Unknown' to NaN and impute using training mode/median.",
            ],
        ],
        col_widths_cm=[2.4, 4.0, 5.3, 5.3],
        font_size=8.2,
    )

    _add_body(
        doc,
        "All negative relative day counters (DAYS_BIRTH, DAYS_EMPLOYED, DAYS_REGISTRATION, DAYS_ID_PUBLISH, and "
        "DAYS_LAST_PHONE_CHANGE) were converted into positive, readable scales (AGE_YEARS, YEARS_EMPLOYED, "
        "YEARS_REGISTRATION, YEARS_ID_PUBLISH, and DAYS_LAST_PHONE_CHANGE_POS).",
    )

    _add_heading_2(doc, "2.3 Stratified 70/15/15 Split and Train-Only Cleaning")
    _add_body(
        doc,
        "Before computing any median, mode, drop threshold, outlier cap, scaler, or encoder, we split application_train.csv "
        "into stratified training (70%), validation (15%), and test (15%) sets using RANDOM_STATE = 42. All three sets keep "
        "an identical 8.073% default rate. On the training split alone, DataCleaner (in src/cleaning.py) dropped the 47 sparse "
        "housing columns, learned 99.9th-percentile upper caps to tame extreme values (for example capping AMT_INCOME_TOTAL "
        "from 117,000,000 down to 900,000, AMT_CREDIT from 4,050,000 to 2,517,300, AMT_ANNUITY to 112,456.48, and "
        "AMT_GOODS_PRICE to 2,250,000), and filled remaining nulls using training medians/modes. After cleaning, train_cleaned, "
        "val_cleaned, and test_cleaned each contain 98 columns and 0 missing values.",
    )
    _add_table(
        doc,
        ["Split", "Rows", "Raw Columns (After Structural Fixes)", "Cleaned Columns", "TARGET = 1 Count", "Default Rate"],
        [
            ["train_split / train_cleaned", "215,257", "129", "98", "17,377", "8.073%"],
            ["val_split / val_cleaned", "46,127", "129", "98", "3,724", "8.073%"],
            ["test_split / test_cleaned", "46,127", "129", "98", "3,724", "8.073%"],
        ],
        col_widths_cm=[4.5, 2.2, 3.6, 2.3, 2.3, 2.1],
        font_size=8.5,
    )

    # --- Section 3: Phase 2 ---
    _add_heading_1(doc, "3. Phase 2: Exploratory Data Analysis and Statistical Testing")
    _add_body(
        doc,
        "All exploratory charts, correlations, and hypothesis tests were run strictly on the training split (215,257 rows) so "
        "validation and test data remained completely unseen during analysis.",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "phase2_target_imbalance.png",
        "Figure 1: Target distribution on the training split (91.93% repaid vs. 8.07% default).",
        width_inches=4.4,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "phase2_continuous_kde_grid.png",
        "Figure 2: KDE risk profiles showing lower external credit scores, younger age, and shorter employment among defaulters.",
        width_inches=6.2,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "phase2_amount_log_kde.png",
        "Figure 3: Log-transformed income and credit distributions showing strong overlap between safe and defaulting applicants.",
        width_inches=6.0,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "phase2_categorical_default_rates.png",
        "Figure 4: Default rates by category with sample counts. Small groups like Unemployed look extreme only because of tiny sample sizes.",
        width_inches=6.3,
    )

    _add_heading_2(doc, "3.1 Correlation, Multicollinearity, and Effect-Size Hypothesis Tests")
    _add_body(
        doc,
        "With over 215,000 rows in the training set, almost any small difference produces a tiny p-value. To identify which "
        "predictors actually matter, we ranked continuous features by Mann-Whitney U rank-biserial correlation (r) and "
        "categorical features by Chi-Square Cramer's V. We also checked feature pairs with |Pearson r| >= 0.75 (32 pairs found, "
        "led by AMT_CREDIT and AMT_GOODS_PRICE, plus regional rating and social-circle pairs), which motivated L1/L2 "
        "regularization in Phase 4.",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "phase2_correlation_heatmap.png",
        "Figure 5: Pearson correlation heatmap for TARGET and the top 14 numeric predictors.",
        width_inches=5.6,
    )

    mw_rows = [
        [
            str(r["feature"]),
            f"{r['median_target_0']:.3f}",
            f"{r['median_target_1']:.3f}",
            f"{r['p_value']:.2e}",
            f"{r['rank_biserial_r']:.4f}",
        ]
        for _, r in mw_df.head(6).iterrows()
    ]
    _add_table(
        doc,
        ["Numeric Feature", "Median (TARGET=0)", "Median (TARGET=1)", "p-value", "Rank-Biserial r"],
        mw_rows,
        col_widths_cm=[5.2, 3.0, 3.0, 2.8, 3.0],
        font_size=8.5,
    )

    chi_rows = [
        [
            str(r["feature"]),
            str(int(r["categories"])),
            f"{r['chi2']:.1f}",
            f"{r['p_value']:.2e}",
            f"{r['cramers_v']:.4f}",
        ]
        for _, r in chi2_df.head(5).iterrows()
    ]
    _add_table(
        doc,
        ["Categorical Feature", "Categories", "Chi-Square", "p-value", "Cramer's V"],
        chi_rows,
        col_widths_cm=[5.2, 2.3, 3.2, 3.2, 3.1],
        font_size=8.5,
    )

    # --- Section 4: Phase 3 ---
    _add_heading_1(doc, "4. Phase 3: Domain Feature Engineering and Pipeline")
    _add_body(
        doc,
        "Raw loan amounts and day counts miss key financial relationships such as repayment burden relative to income. "
        "In src/features.py, DomainFeatureEngineer creates 11 domain features with zero-division guards:",
    )
    _add_bullet(doc, "Financial burden ratios:", "CREDIT_INCOME_RATIO (credit / income), ANNUITY_INCOME_RATIO (annuity / income), ANNUITY_CREDIT_RATIO (repayment speed), and CREDIT_GOODS_RATIO (credit / goods price, Pearson r = +0.0668 with TARGET — stronger than any raw positive feature).")
    _add_bullet(doc, "Stability and household capacity:", "EMPLOYED_TO_AGE_RATIO (years employed / age, r = -0.0504) and INCOME_PER_PERSON (income / family members).")
    _add_bullet(doc, "External score aggregation:", "EXT_SOURCE_MEAN (average of observed external scores, ignoring imputed placeholders; r = -0.2220 with TARGET, noticeably stronger than any single raw EXT_SOURCE score), EXT_SOURCE_STD, and EXT_SOURCE_COUNT.")
    _add_bullet(doc, "Skewness transforms:", "LOG_AMT_INCOME_TOTAL and LOG_AMT_CREDIT using log1p.")

    _add_body(
        doc,
        "These features pass into a scikit-learn ColumnTransformer that excludes SK_ID_CURR and TARGET and handles each column type differently: "
        "95 numeric features go through median imputation and RobustScaler (using medians and IQRs so residual skewness does not skew distances); "
        "10 low-cardinality categoricals (<= 10 levels) go through mode imputation and OneHotEncoder(handle_unknown='ignore'); "
        "and the 2 high-cardinality categoricals (ORGANIZATION_TYPE with 58 levels and OCCUPATION_TYPE with 19 levels) go through "
        "constant 'Missing' fill and scikit-learn's out-of-fold TargetEncoder(cv=5, random_state=42) followed by RobustScaler. "
        "Fitting strictly on train_split and transforming validation and test produces a 143-feature matrix with 0 NaNs.",
    )

    # --- Section 5: Phase 4 ---
    _add_heading_1(doc, "5. Phase 4: Binary Classification Modeling")
    _add_heading_2(doc, "5.1 Why OLS Linear Regression Fails for Binary Classification")
    _add_body(
        doc,
        "Before training classifiers, we fitted an Ordinary Least Squares (OLS) Linear Regression model on TARGET to verify "
        "why linear regression is unsuitable for predicting default probabilities. On the validation set, OLS failed in three measurable ways:",
    )
    _add_bullet(doc, "1. Out-of-range predictions:", "OLS predicted values down to -0.1431 (max 0.4317), producing 5,392 negative predictions (11.69% of validation rows) that cannot be interpreted as probabilities.")
    _add_bullet(doc, "2. Heteroscedastic residuals:", "Because true targets are only 0 or 1, residuals split into two diagonal bands and their standard deviation nearly doubled across predicted quartiles (0.1357 in Q1, 0.1782 in Q2, 0.2170 in Q3, and 0.2489 in Q4).")
    _add_bullet(doc, "3. Outlier sensitivity:", "When fitted with extreme raw incomes included (up to 117,000,000), the OLS coefficient on AMT_INCOME_TOTAL was +0.000827. After trimming incomes above the 99th percentile (472,500), the coefficient flipped sign to -0.001655 (maximum validation prediction shift of 0.0435).")
    _add_figure(
        doc,
        FIGURES_DIR / "phase4_ols_diagnostics.png",
        "Figure 6: OLS diagnostic plots confirming negative predictions and heteroscedastic residual bands.",
        width_inches=6.2,
    )

    _add_heading_2(doc, "5.2 Logistic Regression Suite and Imbalance Handling")
    _add_body(
        doc,
        "Logistic Regression passes the linear score through the sigmoid function, bounding predictions cleanly between 0 and 1. "
        "Using 5-fold Stratified CV on train_split (refitting DataCleaner, TargetEncoder, and any resampling inside every fold), "
        "we tuned L2 strength C from 0.001 to 10.0. As C decreased, the coefficient L2 norm ||w||_2 shrank smoothly from 2.2948 "
        "(C=10) down to 0.8572 (C=0.001), with C = 1.0 achieving the highest CV ROC-AUC (0.7501). Next, L1 Lasso (C = 0.05) "
        "performed automatic feature selection by driving 64 of the 143 coefficients to exact zero on the full training set "
        "(71.0 zeroed on average across CV folds) while holding Test ROC-AUC at 0.7530.",
    )
    l2_rows = [
        [
            str(r["C"]),
            f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f}",
            f"{r['cv_log_loss_mean']:.4f}",
            f"{r['cv_brier_mean']:.4f}",
            f"{r['coef_l2_norm_mean']:.4f}",
        ]
        for _, r in l2_df.iterrows()
    ]
    _add_table(
        doc,
        ["L2 Strength C", "5-Fold CV ROC-AUC", "CV Log-Loss", "CV Brier Score", "Mean Coef L2 Norm ||w||_2"],
        l2_rows,
        col_widths_cm=[2.6, 4.4, 3.2, 3.2, 3.6],
        font_size=8.5,
    )
    _add_body(
        doc,
        "We also compared no class balancing against class_weight='balanced' and in-fold RandomUnderSampler. Both balancing "
        "methods kept ROC-AUC nearly unchanged (~0.7535 and 0.7529), but shifted predicted probabilities upward toward 0.50, "
        "causing Log-Loss to jump from 0.2479 to 0.5891–0.5917 and Brier Score from 0.0683 to 0.2017–0.2026. Keeping natural "
        "priors and tuning the decision threshold afterward preserves calibrated risk probabilities.",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "phase4_l2_shrinkage_and_lasso.png",
        "Figure 7: L2 coefficient norm shrinkage across C values (left) and Log-Loss calibration penalty under class balancing (right).",
        width_inches=6.2,
    )

    _add_heading_2(doc, "5.3 Tree-Based and Gradient Boosting Models")
    _add_body(
        doc,
        "To capture non-linear feature interactions (such as combinations of EXT_SOURCE scores, age, and repayment ratios), we "
        "evaluated a depth-constrained Decision Tree (max_depth=6, CV ROC-AUC = 0.7238 ± 0.0054), a bagged Random Forest "
        "(120 trees, max_depth=12, CV ROC-AUC = 0.7498 ± 0.0076), and LightGBM (300 trees, learning_rate=0.05, CV ROC-AUC = 0.7651 ± 0.0072).",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "phase4_cv_model_comparison.png",
        "Figure 8: 5-fold Stratified CV ROC-AUC (mean ± std) for Decision Tree, Random Forest, and LightGBM.",
        width_inches=5.6,
    )

    # --- Section 6: Phase 5 ---
    _add_heading_1(doc, "6. Phase 5: Final Evaluation, Threshold Tuning and Explainability")
    _add_heading_2(doc, "6.1 Mandatory Model Comparison Table (Held-Out Test Set)")
    _add_body(
        doc,
        "Each model was trained on the full training split, its Class-1 F1-maximizing threshold was selected strictly on the "
        "validation split, and the held-out test set (46,127 rows) was scored once. At the default 0.50 threshold, calibrated "
        "models rarely output probabilities above 0.50 because defaults are only 8.07% of the data (Random Forest flagged 0 "
        "applicants at 0.50, and LightGBM caught only 2.42%). Validation threshold tuning (around 0.14–0.16 for calibrated "
        "models) raised LightGBM recall from 2.42% to 41.14% (F1 = 0.3166). LightGBM finished first across every primary "
        "metric: Test ROC-AUC = 0.7706, Test PR-AUC = 0.2541, Log-Loss = 0.2427, and Brier Score = 0.0672.",
    )
    lb_rows = [
        [
            str(r["Model Name"]),
            f"{r['CV ROC-AUC Mean']:.4f} ± {r['CV ROC-AUC Std']:.4f}",
            f"{r['Test ROC-AUC']:.4f}",
            f"{r['Precision @0.50']:.2f} / {r['Recall @0.50']:.2f} / {r['F1 @0.50']:.2f}",
            f"{r['Tuned Threshold']:.3f}",
            f"{r['Precision @Tuned']:.2f} / {r['Recall @Tuned']:.2f} / {r['F1 @Tuned']:.2f}",
            f"{r['Log-Loss']:.4f} / {r['Brier Score']:.4f}",
        ]
        for _, r in leaderboard_df.iterrows()
    ]
    _add_table(
        doc,
        ["Model Name", "CV AUC (mean ± std)", "Test AUC", "P / R / F1 (@0.50)", "Thresh", "P / R / F1 (@Tuned)", "LogLoss / Brier"],
        lb_rows,
        col_widths_cm=[4.5, 2.7, 1.5, 2.5, 1.2, 2.5, 2.1],
        font_size=7.5,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "phase5_roc_pr_curves.png",
        "Figure 9: Combined held-out test ROC curves (left) and Precision-Recall curves (right).",
        width_inches=6.2,
    )

    _add_heading_2(doc, "6.2 Logistic Regression Odds Ratios")
    _add_body(
        doc,
        "From the winning unweighted L2 Logistic Regression model (C=1.0), we exponentiated each coefficient (Odds Ratio = exp(beta)). "
        "Holding other inputs fixed, an Odds Ratio above 1 raises default odds while a value below 1 reduces default odds. "
        "Strong external credit scores (EXT_SOURCE_1 OR = 0.3658, EXT_SOURCE_3 OR = 0.6093, EXT_SOURCE_2 OR = 0.6950), higher "
        "goods price relative to loan amount (AMT_GOODS_PRICE OR = 0.6007), and female applicants (CODE_GENDER_F OR = 0.6364) "
        "lower default odds, while submitting document type 3 (FLAG_DOCUMENT_3 OR = 1.4989), lacking car-age records "
        "(OWN_CAR_AGE_MISSING OR = 1.3392), and higher annuity-to-income burden (ANNUITY_INCOME_RATIO OR = 1.3349) raise default odds.",
    )
    top_odds = pd.concat([odds_df[odds_df["odds_ratio"] > 1].head(5), odds_df[odds_df["odds_ratio"] < 1].head(5)])
    odds_rows = [
        [str(r["feature"]), f"{r['coefficient']:.4f}", f"{r['odds_ratio']:.4f}", str(r["direction"])]
        for _, r in top_odds.iterrows()
    ]
    _add_table(
        doc,
        ["Feature", "Coefficient (beta)", "Odds Ratio (exp(beta))", "Effect on Default Odds"],
        odds_rows,
        col_widths_cm=[5.2, 3.2, 3.6, 5.0],
        font_size=8.5,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "phase5_odds_ratios.png",
        "Figure 10: Top risk-increasing (orange) and risk-reducing (blue) Odds Ratios from L2 Logistic Regression.",
        width_inches=6.0,
    )

    _add_heading_2(doc, "6.3 Error Analysis on the Winning Model (LightGBM)")
    _add_body(
        doc,
        "At its validation-tuned threshold of 0.1613 on the 46,127 test applications, LightGBM produced 37,982 True Negatives, "
        "1,531 True Positives, 4,421 False Positives, and 2,193 False Negatives. Grouping test applicants by outcome explains "
        "who the model still gets wrong:",
    )
    err_rows = [
        [
            str(r["outcome_group"]),
            f"{int(r['count']):,}",
            f"{r['pred_proba']:.4f}",
            f"{r['EXT_SOURCE_MEAN']:.4f}",
            f"{r['AGE_YEARS']:.1f}",
            f"{r['YEARS_EMPLOYED']:.2f}",
            f"{r['AMT_INCOME_TOTAL']:,.0f}",
        ]
        for _, r in err_df.iterrows()
    ]
    _add_table(
        doc,
        ["Test Outcome Group", "Count", "Median Prob", "EXT_SOURCE_MEAN", "Age (Yrs)", "Employed (Yrs)", "Income"],
        err_rows,
        col_widths_cm=[3.8, 1.8, 2.2, 2.8, 2.0, 2.3, 2.1],
        font_size=8.2,
    )
    _add_body(
        doc,
        "False Positives (4,421 safe borrowers flagged as risky) look almost identical on paper to caught defaulters: they have "
        "low external scores (median EXT_SOURCE_MEAN = 0.3031 vs 0.2754 for True Positives), younger age (36.0 vs 35.9 years), "
        "and shorter employment (2.80 vs 2.73 years). Conversely, False Negatives (2,193 missed defaults) resemble safe borrowers "
        "at application time (median EXT_SOURCE_MEAN = 0.4796, age = 41.9 years, income = 144,000), suggesting defaults caused by "
        "post-loan life events or credit history details outside the single application table.",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "phase5_error_analysis_cm.png",
        "Figure 11: Held-out test confusion matrix for LightGBM at the 0.1613 threshold.",
        width_inches=4.2,
    )

    # --- Section 7: Phase 6 ---
    _add_heading_1(doc, "7. Phase 6: Reproducibility and Conclusion")
    _add_body(
        doc,
        "The full workflow is organized into modular scripts under src/ and five reproducible phase notebooks under notebooks/, "
        "with pinned dependencies in requirements.txt and raw data excluded via .gitignore. Every split, encoder, sampler, and "
        "model uses RANDOM_STATE = 42, and running the scripts or notebooks in order reproduces all metrics and figures. "
        "Overall, LightGBM delivered the strongest ranking (0.7706 Test ROC-AUC) and best probability calibration (0.2427 Log-Loss), "
        "falling squarely within the expected 0.70–0.77 range for the application table alone. Adding auxiliary tables such as "
        "bureau and previous_application histories in future work would likely recover many of the prime-looking False Negatives.",
    )

    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    path = build_word_report()
    print("Generated Word report:", path)
