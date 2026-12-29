from pathlib import Path
import pandas as pd


def summarize_dataset(name: str, df: pd.DataFrame, raw_columns: list[str]) -> None:
    print(f"\n{'=' * 60}")
    print(f"DATASET: {name}")
    print(f"{'=' * 60}")

    print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")
    print(f"Raw column names: {raw_columns}")

    print("\nMissing values (NaN):")
    print(df.isna().sum())

    # Check empty or whitespace-only title/text rows
    title_series = df["title"].fillna("").astype(str).str.strip()
    text_series = df["text"].fillna("").astype(str).str.strip()
    print(f"\nBlank/whitespace-only titles: {(title_series == '').sum():,}")
    print(f"Blank/whitespace-only article texts: {(text_series == '').sum():,}")

    # Check exact duplicate rows and duplicate article bodies
    exact_row_dups = df.duplicated().sum()
    dup_text_count = text_series[text_series != ""].duplicated().sum()
    print(f"Exact duplicate rows: {exact_row_dups:,}")
    print(f"Duplicate non-empty article texts: {dup_text_count:,}")

    # Check subject distribution (important for spotting metadata leakage)
    if "subject" in df.columns:
        print("\nSubject breakdown:")
        print(df["subject"].value_counts(dropna=False))

    # Check date range and corrupted/unparseable date entries
    if "date" in df.columns:
        parsed_dates = pd.to_datetime(
            df["date"].astype(str).str.strip(),
            format="mixed",
            errors="coerce",
        )
        invalid_dates = parsed_dates.isna().sum()
        print(f"\nDate range: {parsed_dates.min()} to {parsed_dates.max()}")
        print(f"Unparseable/invalid date entries: {invalid_dates:,}")

    # Check Reuters source-leakage markers
    reuters_start = (
        text_series.str.slice(0, 60)
        .str.contains(r"reuters", case=False, regex=True)
        .sum()
    )
    reuters_any = (
        text_series.str.contains(r"\breuters\b", case=False, regex=True)
        .sum()
    )
    print(f"\nArticles mentioning 'Reuters' in first 60 chars: {reuters_start:,}")
    print(f"Articles mentioning 'Reuters' anywhere in text: {reuters_any:,}")

    # Article length stats (in words)
    word_counts = text_series.str.split().str.len()
    print("\nArticle length (word count):")
    print(
        f"  Min: {word_counts.min():,} | Median: {int(word_counts.median()):,} "
        f"| Mean: {word_counts.mean():.1f} | Max: {word_counts.max():,}"
    )
    print(f"  Very short (under 20 words): {(word_counts < 20).sum():,}")
    print(f"  Very long (over 1,500 words): {(word_counts > 1500).sum():,}")

    # Print 2 sample articles so you can see the raw text style
    print("\nFirst 2 sample records:")
    for idx, row in df.head(2).iterrows():
        sample_title = str(row.get("title", "")).strip()
        sample_text = str(row.get("text", "")).strip().replace("\n", " ")[:180]
        sample_subject = str(row.get("subject", "")).strip()
        sample_date = str(row.get("date", "")).strip()
        print(f"  [{idx}] ({sample_subject} | {sample_date}) {sample_title}")
        print(f"      Text preview: {sample_text}...")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    fake_path = data_dir / "Fake.csv"
    true_path = data_dir / "True.csv"

    missing_files = [p for p in (fake_path, true_path) if not p.exists()]
    if missing_files:
        print("ERROR: Missing dataset file(s):")
        for path in missing_files:
            print(f"  - {path}")
        print("\nPlease download Fake.csv and True.csv from Kaggle and place them in data/.")
        return

    print("Loading CSV files...")
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_raw_cols = fake_df.columns.tolist()
    true_raw_cols = true_df.columns.tolist()

    # Standardize column names to lowercase without extra spaces
    fake_df.columns = [col.strip().lower() for col in fake_raw_cols]
    true_df.columns = [col.strip().lower() for col in true_raw_cols]

    summarize_dataset("FAKE NEWS (Fake.csv)", fake_df, fake_raw_cols)
    summarize_dataset("REAL NEWS (True.csv)", true_df, true_raw_cols)

    # Check if any identical article body appears in BOTH files
    fake_texts = set(fake_df["text"].fillna("").astype(str).str.strip()) - {""}
    true_texts = set(true_df["text"].fillna("").astype(str).str.strip()) - {""}
    cross_overlap = len(fake_texts & true_texts)

    total = len(fake_df) + len(true_df)
    print(f"\n{'=' * 60}")
    print("COMBINED DATASET SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total rows: {total:,}")
    print(f"Fake share: {len(fake_df) / total * 100:.1f}% | Real share: {len(true_df) / total * 100:.1f}%")
    print(f"Identical texts appearing in BOTH Fake.csv and True.csv: {cross_overlap:,}")


if __name__ == "__main__":
    main()
