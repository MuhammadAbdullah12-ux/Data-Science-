"""Project-wide paths, constants, and reproducibility settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
REPORTS_DIR = PROJECT_ROOT / "reports"
SLIDES_DIR = PROJECT_ROOT / "slides"

TRAIN_PATH = DATA_DIR / "application_train.csv"
TEST_PATH = DATA_DIR / "application_test.csv"
COLUMNS_DESC_PATH = DATA_DIR / "HomeCredit_columns_description.csv"

RANDOM_STATE = 42
ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"

EXPECTED_TRAIN_SHAPE = (307_511, 122)
EXPECTED_TEST_SHAPE = (48_744, 121)
