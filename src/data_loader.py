"""Dataset loading, schema verification, and column dictionary helpers (Phase 1)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.config import (
    COLUMNS_DESC_PATH,
    EXPECTED_TEST_SHAPE,
    EXPECTED_TRAIN_SHAPE,
    ID_COL,
    TARGET_COL,
    TEST_PATH,
    TRAIN_PATH,
)


def _ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {path}\n"
            "Download the dataset from Google Classroom and place the CSV files inside the data/ folder."
        )


def load_application_data(
    train_path: Path = TRAIN_PATH,
    test_path: Path = TEST_PATH,
    verify_shapes: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load application_train.csv and application_test.csv and verify expected shapes."""
    _ensure_exists(train_path)
    _ensure_exists(test_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if verify_shapes:
        if train_df.shape != EXPECTED_TRAIN_SHAPE:
            raise ValueError(
                f"Expected train shape {EXPECTED_TRAIN_SHAPE}, got {train_df.shape}."
            )
        if test_df.shape != EXPECTED_TEST_SHAPE:
            raise ValueError(
                f"Expected test shape {EXPECTED_TEST_SHAPE}, got {test_df.shape}."
            )

    if TARGET_COL not in train_df.columns:
        raise ValueError(f"Expected '{TARGET_COL}' column in training dataset.")
    if TARGET_COL in test_df.columns:
        raise ValueError(f"Unexpected '{TARGET_COL}' column in application_test.csv.")

    if not train_df[ID_COL].is_unique or not test_df[ID_COL].is_unique:
        raise ValueError(f"'{ID_COL}' must uniquely identify one loan application per row.")

    return train_df, test_df


def load_column_dictionary(
    desc_path: Path = COLUMNS_DESC_PATH,
    table_filter: str | None = "application_{train|test}.csv",
) -> pd.DataFrame | None:
    """Load the Home Credit column dictionary CSV if present in data/."""
    if not desc_path.exists():
        return None

    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            desc_df = pd.read_csv(desc_path, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Unable to decode {desc_path}")

    if table_filter and "Table" in desc_df.columns:
        filtered = desc_df[desc_df["Table"] == table_filter].copy()
        if not filtered.empty:
            return filtered.reset_index(drop=True)

    return desc_df


def _classify_column(col: str) -> str:
    if col in {ID_COL, TARGET_COL}:
        return "Identifier & Target"
    if col.startswith("FLAG_DOCUMENT_"):
        return "Document Flags (FLAG_DOCUMENT_*)"
    if col.startswith("AMT_REQ_CREDIT_BUREAU_"):
        return "Credit Bureau Enquiries (AMT_REQ_CREDIT_BUREAU_*)"
    if col.startswith(("OBS_", "DEF_")) and "SOCIAL_CIRCLE" in col:
        return "Social Circle Defaults (OBS_*/DEF_*)"
    if col.startswith("EXT_SOURCE_"):
        return "External Credit Scores (EXT_SOURCE_*)"
    if col.startswith("DAYS_"):
        return "Relative Day Counters (DAYS_*)"
    if col.startswith("AMT_"):
        return "Loan & Income Amounts (AMT_*)"
    if col.endswith(("_AVG", "_MODE", "_MEDI")):
        return "Applicant Building & Housing Specs (*_AVG/_MODE/_MEDI)"
    if col.startswith(("FLAG_", "REG_", "LIVE_")):
        return "Contact, Address & Region Flags"
    return "Applicant Demographics, Contract & Bureau Info"


def summarize_column_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize columns by semantic group and data type."""
    records = [
        {"column": col, "group": _classify_column(col), "dtype": str(dtype)}
        for col, dtype in df.dtypes.items()
    ]
    grouped = (
        pd.DataFrame(records)
        .groupby("group", as_index=False)
        .agg(
            column_count=("column", "count"),
            sample_columns=("column", lambda s: ", ".join(list(s)[:4])),
        )
        .sort_values("column_count", ascending=False)
        .reset_index(drop=True)
    )
    return grouped


def main() -> None:
    """Run dataset schema checks from the command line."""
    train_df, test_df = load_application_data(verify_shapes=True)

    print(f"application_train shape: {train_df.shape[0]:,} x {train_df.shape[1]}")
    print(f"application_test  shape: {test_df.shape[0]:,} x {test_df.shape[1]}")
    print(f"Unique {ID_COL} in train: {train_df[ID_COL].nunique():,}")
    print(f"Unique {ID_COL} in test:  {test_df[ID_COL].nunique():,}")

    target_counts = train_df[TARGET_COL].value_counts().sort_index()
    target_pct = train_df[TARGET_COL].value_counts(normalize=True).sort_index() * 100
    print("\nTARGET distribution in application_train:")
    for cls in target_counts.index:
        print(f"  TARGET = {cls}: {target_counts[cls]:,} ({target_pct[cls]:.2f}%)")

    print("\nColumn group breakdown (application_train):")
    print(summarize_column_groups(train_df).to_string(index=False))

    desc_df = load_column_dictionary()
    if desc_df is not None:
        print(f"\nLoaded column dictionary entries: {len(desc_df)}")
        cols = [c for c in ("Row", "Description", "Special") if c in desc_df.columns]
        print(desc_df[cols].head(10).to_string(index=False))
    else:
        print(
            f"\nOptional column dictionary not found at {COLUMNS_DESC_PATH}. "
            "Add it to data/ if included in your Google Classroom download."
        )


if __name__ == "__main__":
    main()
