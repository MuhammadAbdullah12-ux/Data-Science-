# Home Credit Default Risk

Binary classification project estimating the probability that a loan applicant will experience payment difficulties (`TARGET = 1`) versus repaying on time (`TARGET = 0`).

## Project Structure

```text
├── data/          # Raw and split CSV/parquet files (ignored by Git)
├── notebooks/     # Exploratory and modelling notebooks
├── src/           # Reusable configuration, loading, cleaning, and pipeline code
├── reports/       # Generated figures, tables, and final PDF report
├── slides/        # Viva presentation slides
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

4. **Verify Day 1 setup and data shapes**:
   ```powershell
   python -m src.data_loader
   ```

5. **Run Week 1 cleaning, stratified 70/15/15 split, and pipeline verification**:
   ```powershell
   python -m src.cleaning
   python -m src.features
   ```

6. **Run Week 2 modeling, 5-fold CV, validation threshold tuning & test evaluation**:
   ```powershell
   python -m src.evaluation
   python src/build_report.py
   ```

7. **Notebooks (Run in Order)**:
   - `notebooks/01_day1_setup_and_load.ipynb` — Dataset loading, shape verification, and column dictionary
   - `notebooks/02_day2_3_4_audit_split_clean.ipynb` — Missingness taxonomy (MCAR/MAR/Structural), anomaly fixes, 70/15/15 stratified split, and train-only cleaning
   - `notebooks/03_day5_6_eda_and_stats.ipynb` — Imbalance analysis, KDEs, categorical default rates, correlations, Chi-Square (Cramér's V), and Mann-Whitney U (rank-biserial $r$)
   - `notebooks/04_day7_features_and_pipeline.ipynb` — Domain feature engineering and leak-free `ColumnTransformer` (`RobustScaler`, `OneHotEncoder`, in-fold `TargetEncoder`)
   - `notebooks/05_day8_linear_regression_failure.ipynb` — OLS Linear Regression diagnostic (out-of-range predictions, heteroscedastic residuals, outlier sensitivity)
   - `notebooks/06_day9_logistic_regression_suite.ipynb` — Vanilla, L2 Ridge tuning (`C=1.0`), L1 Lasso sparsity (`71` zeroed features), class weights & `RandomUnderSampler`
   - `notebooks/07_day10_tree_and_boosting_models.ipynb` — Decision Tree, Random Forest, and LightGBM 5-fold Stratified CV
   - `notebooks/08_day11_evaluation_explainability.ipynb` — Validation threshold tuning, single-pass test evaluation, ROC/PR curves, Odds Ratios & Error Analysis

## Deliverables

- Consolidated PDF Report: `reports/Home_Credit_Default_Risk_Report.pdf`
- Viva Presentation Slides: `slides/Home_Credit_Viva_Slides.pdf`

## Work Distribution

| Area | Lead | Reviewer |
| --- | --- | --- |
| Cleaning and split | Member A | Member B |
| EDA and statistical tests | Member B | Member A |
| Features and pipeline | Member A | Member B |
| Linear and logistic models | Member B | Member A |
| Tree models | Member A | Member B |
| Evaluation and explainability | Member B | Member A |
| Report, README and slides | Both | Both |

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
