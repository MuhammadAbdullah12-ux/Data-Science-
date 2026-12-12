"""Project-wide paths, constants, and reproducibility settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SLIDES_DIR = PROJECT_ROOT / "slides"

TRAIN_PATH = DATA_DIR / "application_train.csv"
TEST_PATH = DATA_DIR / "application_test.csv"
COLUMNS_DESC_PATH = DATA_DIR / "HomeCredit_columns_description.csv"

TRAIN_SPLIT_PATH = PROCESSED_DATA_DIR / "train_split.csv"
VAL_SPLIT_PATH = PROCESSED_DATA_DIR / "val_split.csv"
TEST_SPLIT_PATH = PROCESSED_DATA_DIR / "test_split.csv"

TRAIN_CLEANED_PATH = PROCESSED_DATA_DIR / "train_cleaned.csv"
VAL_CLEANED_PATH = PROCESSED_DATA_DIR / "val_cleaned.csv"
TEST_CLEANED_PATH = PROCESSED_DATA_DIR / "test_cleaned.csv"

RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"

EXPECTED_TRAIN_SHAPE = (307_511, 122)
EXPECTED_TEST_SHAPE = (48_744, 121)
