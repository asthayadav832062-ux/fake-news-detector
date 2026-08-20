"""
data_loader.py
----------------
Loads a fake news dataset into a standard DataFrame with columns:
    'content' (combined text) and 'label' (1 = FAKE, 0 = REAL)

Supports two common dataset shapes:

1. TWO-FILE (e.g. the classic ISOT "Fake.csv" + "True.csv"):
       load_data_split("Fake.csv", "True.csv")

2. SINGLE-FILE with a label column already included (common in newer
   Kaggle datasets, e.g. a "news.csv" with columns like
   title/text/label, or text/label, or headline/body/is_fake):
       load_data_single("news.csv")

If your dataset's columns aren't auto-detected, pass them explicitly:
       load_data_single("news.csv", text_cols=["headline", "body"],
                         label_col="is_fake", fake_value=1)
"""

import pandas as pd

RANDOM_STATE = 42

# Column names this loader will look for automatically, in priority order.
TEXT_COLUMN_CANDIDATES = ["text", "content", "body", "article", "news"]
TITLE_COLUMN_CANDIDATES = ["title", "headline"]
LABEL_COLUMN_CANDIDATES = ["label", "class", "is_fake", "fake", "type"]


def _find_column(df, candidates):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in cols_lower:
            return cols_lower[cand]
    return None


def load_data_split(fake_path="Fake.csv", true_path="True.csv"):
    """Load a two-file dataset (separate fake/real CSVs), e.g. the ISOT dataset."""
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_df["label"] = 1   # FAKE
    true_df["label"] = 0   # REAL

    df = pd.concat([fake_df, true_df], axis=0)
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    title_col = _find_column(df, TITLE_COLUMN_CANDIDATES)
    text_col = _find_column(df, TEXT_COLUMN_CANDIDATES)

    title_part = df[title_col].fillna("") if title_col else ""
    text_part = df[text_col].fillna("") if text_col else ""
    df["content"] = (title_part + " " + text_part).astype(str).str.strip()

    return df[["content", "label"]]


def load_data_single(path, text_cols=None, label_col=None, fake_value=None):
    """Load a single-file dataset that already contains a label column.

    Args:
        path: CSV file path.
        text_cols: explicit list of columns to combine into 'content'.
                   If None, auto-detects from TITLE/TEXT candidates.
        label_col: explicit label column name. If None, auto-detects.
        fake_value: the value in label_col that means "fake"
                     (e.g. 1, "FAKE", "fake"). If None, tries to infer:
                     numeric labels are assumed 1=fake/0=real; string
                     labels are matched case-insensitively against "fake".
    """
    df = pd.read_csv(path)

    # --- resolve text columns ---
    if text_cols is None:
        title_col = _find_column(df, TITLE_COLUMN_CANDIDATES)
        text_col = _find_column(df, TEXT_COLUMN_CANDIDATES)
        text_cols = [c for c in [title_col, text_col] if c is not None]
        if not text_cols:
            raise ValueError(
                f"Could not auto-detect text columns. Available columns: {list(df.columns)}. "
                f"Pass text_cols=[...] explicitly."
            )
    df["content"] = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).str.strip()

    # --- resolve label column ---
    if label_col is None:
        label_col = _find_column(df, LABEL_COLUMN_CANDIDATES)
        if label_col is None:
            raise ValueError(
                f"Could not auto-detect a label column. Available columns: {list(df.columns)}. "
                f"Pass label_col=... explicitly."
            )

    # --- normalize label to 1 = FAKE, 0 = REAL ---
    if df[label_col].dtype == object:
        if fake_value is None:
            df["label"] = df[label_col].astype(str).str.strip().str.upper().map(
                lambda v: 1 if v in ("FAKE", "1", "TRUE_FAKE") else 0
            )
        else:
            df["label"] = (df[label_col] == fake_value).astype(int)
    else:
        if fake_value is None:
            # assume already 1=fake, 0=real
            df["label"] = df[label_col].astype(int)
        else:
            df["label"] = (df[label_col] == fake_value).astype(int)

    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    df = df[df["content"].str.strip() != ""]
    return df[["content", "label"]]


# Backwards-compatible alias used by train.py
def load_data(fake_path="Fake.csv", true_path="True.csv"):
    return load_data_split(fake_path, true_path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2:
        # Single file mode: python data_loader.py news.csv
        df = load_data_single(sys.argv[1])
    else:
        # Two file mode (default): python data_loader.py
        df = load_data_split()

    print(df.head())
    print(f"\nTotal articles: {len(df)}")
    print(df["label"].value_counts())
