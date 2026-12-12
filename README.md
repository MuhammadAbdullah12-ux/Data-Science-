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

5. **Open the Day 1 notebook**:
   ```powershell
   jupyter notebook notebooks/01_day1_setup_and_load.ipynb
   ```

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

*To be populated during Week 2 (Days 8–11).*

| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 | Log-Loss | Brier Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pending | — | — | — | — | — | — | — |
