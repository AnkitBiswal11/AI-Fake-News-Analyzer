import html
from pathlib import Path
import re
import pandas as pd

# Shared label convention used across training, prediction, and the web app
LABEL_MAP = {0: "Fake", 1: "Real"}
MIN_BODY_WORDS = 10

# Compiled regex patterns for clean, fast preprocessing
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
TWITTER_PIC_PATTERN = re.compile(r"\bpic\.twitter\.com/\S+", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\S+@\S+")
MENTION_PATTERN = re.compile(r"@\w+")

# Matches leading wire datelines like "WASHINGTON (Reuters) - " or "LONDON, Oct 12 (Reuters) — "
REUTERS_DATELINE_PATTERN = re.compile(
    r"^[ \t]*[A-Z][A-Za-z0-9 \t,./'\-]{0,55}\([ \t]*(?i:reuters)[ \t]*\)[ \t]*[-–—:][ \t]*"
)
REUTERS_WORD_PATTERN = re.compile(r"\breuters\b", flags=re.IGNORECASE)

NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize raw news text while removing source tags and web noise."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    cleaned = html.unescape(str(text))
    cleaned = HTML_TAG_PATTERN.sub(" ", cleaned)
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = TWITTER_PIC_PATTERN.sub(" ", cleaned)
    cleaned = EMAIL_PATTERN.sub(" ", cleaned)
    cleaned = MENTION_PATTERN.sub(" ", cleaned)

    # Remove Reuters dateline before punctuation is stripped
    cleaned = REUTERS_DATELINE_PATTERN.sub(" ", cleaned)

    cleaned = cleaned.lower()
    cleaned = NON_ALPHA_PATTERN.sub(" ", cleaned)
    # Remove any remaining "reuters" mentions after digits/underscores become spaces
    cleaned = REUTERS_WORD_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def combine_and_clean(text: str, title: str = "") -> str:
    """Clean optional headline and article body using the exact training pipeline."""
    cleaned_title = clean_text(title)
    cleaned_body = clean_text(text)
    if cleaned_title and cleaned_body:
        return f"{cleaned_title} {cleaned_body}"
    return cleaned_title or cleaned_body


def build_clean_dataset(
    fake_path: Path,
    true_path: Path,
    output_path: Path,
    min_body_words: int = MIN_BODY_WORDS,
) -> pd.DataFrame:
    """Load, audit, clean, deduplicate, and save the combined ISOT dataset."""
    print("Loading raw CSV files...")
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    # Standardize column names and assign numeric labels
    fake_df.columns = [col.strip().lower() for col in fake_df.columns]
    true_df.columns = [col.strip().lower() for col in true_df.columns]
    fake_df["label"] = 0  # Fake
    true_df["label"] = 1  # Real

    # Explicitly drop 'subject' and 'date' to prevent metadata leakage
    df = pd.concat(
        [fake_df[["title", "text", "label"]], true_df[["title", "text", "label"]]],
        ignore_index=True,
    )
    print(f"Starting rows (subject & date dropped): {len(df):,}")

    # Normalize raw strings
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["text"] = df["text"].fillna("").astype(str).str.strip()

    # Step 1: Drop blank/whitespace-only article bodies
    before = len(df)
    df = df[df["text"] != ""].copy()
    print(f"Removed blank article texts: {before - len(df):,}")

    # Step 2: Drop exact duplicate raw article bodies
    before = len(df)
    df = df.drop_duplicates(subset=["text"], keep="first").copy()
    print(f"Removed exact duplicate raw texts: {before - len(df):,}")

    # Step 3: Clean headline and body text
    print("Cleaning titles and article bodies (this takes ~10-20 seconds)...")
    df["cleaned_title"] = df["title"].map(clean_text)
    df["cleaned_body"] = df["text"].map(clean_text)

    # Step 4: Drop any cleaned body that appears with conflicting labels (Fake & Real)
    label_nunique = df.groupby("cleaned_body")["label"].transform("nunique")
    before = len(df)
    df = df[label_nunique == 1].copy()
    print(f"Removed cross-label conflicts after cleaning: {before - len(df):,}")

    # Step 5: Drop near-empty stubs left after removing URLs/noise
    body_word_counts = df["cleaned_body"].str.split().str.len()
    before = len(df)
    df = df[body_word_counts >= min_body_words].copy()
    print(f"Removed short stubs (< {min_body_words} cleaned words): {before - len(df):,}")

    # Step 6: Drop near-duplicates that became identical after cleaning
    before = len(df)
    df = df.drop_duplicates(subset=["cleaned_body"], keep="first").copy()
    print(f"Removed post-cleaning duplicate texts: {before - len(df):,}")

    # Step 7: Combine cleaned headline + body for modeling
    df["cleaned_text"] = (df["cleaned_title"] + " " + df["cleaned_body"]).str.strip()

    # Shuffle reproducibly and keep only the columns we need
    cleaned_df = (
        df[["title", "text", "cleaned_text", "label"]]
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)

    print(f"\n{'=' * 60}")
    print("CLEANED DATASET SUMMARY")
    print(f"{'=' * 60}")
    print(f"Saved cleaned dataset to: {output_path}")
    print(f"Final rows: {len(cleaned_df):,}")

    counts = cleaned_df["label"].value_counts().sort_index()
    for label_id, count in counts.items():
        pct = count / len(cleaned_df) * 100
        print(f"  Label {label_id} ({LABEL_MAP[label_id]}): {count:,} ({pct:.1f}%)")

    # Quick sanity check: verify 'reuters' is gone from cleaned_text
    reuters_left = cleaned_df["cleaned_text"].str.contains(r"\breuters\b", regex=True).sum()
    print(f"Remaining 'reuters' mentions in cleaned_text: {reuters_left}")

    # Show 1 Fake and 1 Real preview so you can visually verify cleaning quality
    print("\nSample cleaned previews:")
    for label_id in (0, 1):
        row = cleaned_df[cleaned_df["label"] == label_id].iloc[0]
        preview = row["cleaned_text"][:200]
        print(f"  [{LABEL_MAP[label_id]}] {preview}...")

    return cleaned_df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    fake_path = data_dir / "Fake.csv"
    true_path = data_dir / "True.csv"
    output_path = data_dir / "cleaned_news.csv"

    if not fake_path.exists() or not true_path.exists():
        print("ERROR: Fake.csv or True.csv not found in data/.")
        return

    build_clean_dataset(fake_path, true_path, output_path)


if __name__ == "__main__":
    main()
