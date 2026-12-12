# Home Credit Default Risk

Binary classification project estimating the probability that a loan applicant will experience payment difficulties (`TARGET = 1`) versus repaying on time (`TARGET = 0`).

## Project Structure

```text
├── data/          # Raw and split CSV/parquet files (ignored by Git)
├── notebooks/     # Exploratory and modelling notebooks
├── src/           # Reusable configuration, loading, cleaning, and pipeline code
├── reports/       # Generated figures, tables, and final PDF report
├── slides/        # Presentation assets
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup Instructions

1. **Create and activate a virtual environment** (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install pinned dependencies**:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Download the dataset from Google Classroom**:
   Place the downloaded files directly in `data/`:
   - `data/application_train.csv` (expected shape: `307,511 x 122`)
   - `data/application_test.csv` (expected shape: `48,744 x 121`)
   - `data/HomeCredit_columns_description.csv` (column dictionary, if provided)

4. **Verify dataset schemas (`Phase 1`)**:
   ```powershell
   python -m src.data_loader
   ```

5. **Run cleaning, stratified 70/15/15 split, and pipeline verification (`Phases 1 & 3`)**:
   ```powershell
   python -m src.cleaning
   python -m src.features
   ```

6. **Run full 5-fold CV, validation threshold tuning, test evaluation & report generation (`Phases 4–6`)**:
   ```powershell
   python -m src.evaluation
   python src/build_report.py
   python src/build_word_report.py
   ```

7. **Notebooks (Organized by Project Lifecycle Phase)**:
   - `notebooks/01_phase1_data_cleaning.ipynb` — Dataset loading, shape verification, column dictionary, missingness taxonomy (MCAR/MAR/Structural), anomaly fixes, 70/15/15 stratified split, and train-only cleaning
   - `notebooks/02_phase2_eda_and_statistics.ipynb` — Target imbalance analysis, KDEs, categorical default rates with counts, correlation heatmap, Chi-Square (Cramér's $V$), and Mann-Whitney U (rank-biserial $r$)
   - `notebooks/03_phase3_feature_engineering.ipynb` — Domain feature engineering and leak-free `ColumnTransformer` (`RobustScaler`, `OneHotEncoder`, in-fold `TargetEncoder`)
   - `notebooks/04_phase4_binary_classification_modeling.ipynb` — OLS failure diagnostic, Vanilla/L2/L1 Logistic Regression, class weights vs. `RandomUnderSampler`, Decision Tree, Random Forest & LightGBM 5-fold Stratified CV
   - `notebooks/05_phase5_evaluation_and_explainability.ipynb` — Validation threshold tuning, single-pass test evaluation, ROC/PR curves, Odds Ratios & Error Analysis

## Deliverables

- Consolidated PDF Report: `reports/Home_Credit_Default_Risk_Report.pdf`
- Word Report (`.docx`): `reports/Home_Credit_Default_Risk_Report.docx`

## Team & Work Distribution

- **Muhammad Abdullah (`23F-0509`)**
- **Nirmal Muskan (`23F-0787`)**

| Area | Lead | Reviewer |
| --- | --- | --- |
| Cleaning and split | Muhammad Abdullah (`23F-0509`) | Nirmal Muskan (`23F-0787`) |
| EDA and statistical tests | Nirmal Muskan (`23F-0787`) | Muhammad Abdullah (`23F-0509`) |
| Features and pipeline | Muhammad Abdullah (`23F-0509`) | Nirmal Muskan (`23F-0787`) |
| Linear and logistic models | Nirmal Muskan (`23F-0787`) | Muhammad Abdullah (`23F-0509`) |
| Tree models | Muhammad Abdullah (`23F-0509`) | Nirmal Muskan (`23F-0787`) |
| Evaluation and explainability | Nirmal Muskan (`23F-0787`) | Muhammad Abdullah (`23F-0509`) |
| Consolidated PDF report & README | Both | Both |

## Reproducibility

- Global seed: `RANDOM_STATE = 42` defined in `src/config.py` and used across all splits, samplers, and models.

## Model Leaderboard

Evaluated on the held-out `test_split` (`n = 46,127`, default rate = `8.073%`) with thresholds tuned strictly on `val_split` (`n = 46,127`):

| Model | CV ROC-AUC (mean ± std) | Test ROC-AUC | P / R / F1 (@0.50) | Tuned Thresh | P / R / F1 (@Tuned) | Log-Loss | Brier Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **LightGBM (300 trees, lr=0.05)** | **0.7651 ± 0.0072** | **0.7706** | 0.5488 / 0.0242 / 0.0463 | 0.1613 | **0.2573 / 0.4114 / 0.3166** | **0.2427** | **0.0672** |
| Random Forest (120 trees, depth=12) | 0.7498 ± 0.0076 | 0.7543 | 0.0000 / 0.0000 / 0.0000 | 0.1404 | 0.2394 / 0.4138 / 0.3033 | 0.2496 | 0.0686 |
| LogReg (L2 Ridge, C=1.0) | 0.7501 ± 0.0073 | 0.7536 | 0.4861 / 0.0094 / 0.0184 | 0.1601 | 0.2407 / 0.3773 / 0.2939 | 0.2479 | 0.0683 |
| LogReg (Vanilla MLE, C=1e6) | 0.7501 ± 0.0073 | 0.7535 | 0.4583 / 0.0089 / 0.0174 | 0.1590 | 0.2415 / 0.3832 / 0.2963 | 0.2479 | 0.0683 |
| LogReg (L2 C=1.0, Class Weight Balanced) | 0.7504 ± 0.0073 | 0.7535 | 0.1623 / 0.6872 / 0.2626 | 0.6812 | 0.2384 / 0.3859 / 0.2947 | 0.5891 | 0.2017 |
| LogReg (L1 Lasso, C=0.05) | 0.7499 ± 0.0073 | 0.7530 | 0.4211 / 0.0064 / 0.0127 | 0.1642 | 0.2458 / 0.3639 / 0.2934 | 0.2480 | 0.0683 |
| LogReg (L2 C=1.0, RandomUnderSampler) | 0.7499 ± 0.0074 | 0.7529 | 0.1626 / 0.6893 / 0.2632 | 0.6774 | 0.2342 / 0.3937 / 0.2937 | 0.5917 | 0.2026 |
| Decision Tree (max_depth=6) | 0.7238 ± 0.0054 | 0.7251 | 0.4474 / 0.0091 / 0.0179 | 0.1464 | 0.2114 / 0.4345 / 0.2845 | 0.2549 | 0.0696 |
