# Viva Preparation Guide (Verified Project Numbers)

1. **Why is accuracy misleading here?**
   - In `application_train.csv` (`307,511` rows), only `8.07%` (`24,825`) are `TARGET = 1`. A trivial classifier predicting `0` for everyone achieves **`91.93%` accuracy** while catching **`0%`** of risky applicants (`ROC-AUC = 0.50`). We therefore evaluate using `ROC-AUC`, `Precision/Recall/F1` at tuned thresholds, `Log-Loss`, and `Brier Score`.

2. **What is data leakage, and how does your pipeline prevent it?**
   - Data leakage occurs when information from validation/test rows (or future targets) influences training transformations (medians, outlier caps, scalers, encoders, or resamplers).
   - In `src/cleaning.py` and `src/features.py`, we only apply stateless row-level fixes before the stratified `70/15/15` split (`RANDOM_STATE = 42`). All dataset statistics — drop rules, `99.9th`-percentile caps, medians, modes, `RobustScaler`, `OneHotEncoder`, in-fold `TargetEncoder(cv=5)`, and `RandomUnderSampler` — are fitted strictly inside each training fold or on `train_split` only. Thresholds are tuned strictly on `val_split`, and `test_split` is scored once.

3. **Why did you drop some columns and impute others?**
   - We dropped the `47` sparse housing/building columns (`*_AVG/_MODE/_MEDI`, `47.4%–69.9%` missing, largely redundant triads) after preserving `HAS_HOUSING_INFO_FLAG`.
   - We protected `EXT_SOURCE_1` (`56.38%` missing) and `OWN_CAR_AGE` (`65.99%` missing) because `EXT_SOURCE_1` is one of the strongest predictors (rank-biserial $r = -0.334$) and `OWN_CAR_AGE` is structurally null (`100.0%` missing when `FLAG_OWN_CAR == 'N'`). We added explicit `*_MISSING` indicator flags and imputed with `0` (no car) or training medians/modes/`'Missing'`.

4. **What does `DAYS_EMPLOYED = 365243` mean?**
   - `365243` days (~1,000 years) is a placeholder sentinel occurring in **`55,374` training rows (`18.01%`)** and **`9,274` test rows (`19.03%`)**. It overlaps **100% (`55,374 / 55,374`)** with `ORGANIZATION_TYPE == 'XNA'` and corresponds to `55,352` `Pensioner` + `22` `Unemployed` applicants. Leaving it numeric would severely distort distances/means, so we flagged `DAYS_EMPLOYED_ANOM = 1`, replaced `365243` with `NaN`, converted to positive `YEARS_EMPLOYED`, and imputed inside training folds.

5. **Why does linear regression fail for this task?**
   - **Out-of-range predictions:** On `val_split`, OLS predicted down to **`-0.1431`**, with **`5,392` (`11.69%`) predictions `< 0`**, violating probability bounds `[0, 1]`.
   - **Heteroscedastic residuals:** Residual std nearly doubled from **`0.1357` (Q1)** to **`0.2489` (Q4)** across predicted quartiles.
   - **Outlier sensitivity:** Including extreme raw incomes (up to `117,000,000`) flipped the `AMT_INCOME_TOTAL` OLS coefficient from **`-0.001655`** (when trimmed `<= P99 = 472,500`) to **`+0.000827`**.

6. **Why can L1 remove features while L2 usually cannot?**
   - L2 adds a smooth squared penalty $\lambda \sum \beta_j^2$ (circular constraint) whose gradient shrinks coefficients smoothly toward zero without hitting exact zero (`||w||_2` shrank from `2.2948` at `C=10` to `0.8572` at `C=0.001`).
   - L1 adds a sharp absolute penalty $\lambda \sum |\beta_j|$ (diamond constraint whose corners lie on the axes), driving weak/redundant features to **exact zero**: L1 Lasso (`C=0.05`) zeroed out **`64 / 143` features** (`71.0` mean across 5 CV folds) while maintaining `0.7530` test ROC-AUC.

7. **Which threshold did you choose, and what does it cost the bank?**
   - At the default `0.50` threshold, `LightGBM` achieves only **`2.42%` recall** (`F1 = 0.0463`), missing almost every defaulter.
   - Using `val_split` to maximize Class-1 F1 gave threshold **`0.1613`**, raising test recall to **`41.14%`** (`Precision = 25.73%`, `F1 = 0.3166`). At this threshold (`TP = 1,531`, `FP = 4,421`, `FN = 2,193`, `TN = 37,982`), the bank catches `1,531` defaults (avoiding principal loss) at the trade-off of `4,421` false alarms (manual review or lost safe-loan interest).

8. **Why did your best model win, and who does it still get wrong?**
   - **Winner (`LightGBM`, Test ROC-AUC `0.7706`, Log-Loss `0.2427`, Brier `0.0672`):** Gradient boosting sequentially fits residual errors and captures non-linear interactions between external credit scores (`EXT_SOURCE_1/2/3`), age, employment tenure, and debt-to-income ratios without needing class-weighting that distorts probabilities (`Log-Loss` stayed `0.2427` vs `0.5891` for balanced Logistic Regression).
   - **Who it gets wrong:** False Positives (`n = 4,421`) resemble true defaulters on paper (median `EXT_SOURCE_MEAN = 0.303`, `AGE_YEARS = 36.0`, `YEARS_EMPLOYED = 2.80`) who still repaid. False Negatives (`n = 2,193`) look closer to prime borrowers (`EXT_SOURCE_MEAN = 0.480`, `AGE_YEARS = 41.9`, `YEARS_EMPLOYED = 4.36`), representing defaults driven by post-application shocks or unobserved credit bureau/installment history outside `application_train.csv`.
