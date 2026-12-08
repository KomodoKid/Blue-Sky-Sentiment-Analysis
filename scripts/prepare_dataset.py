"""Load, inspect, clean, and export the cardiffnlp/tweet_eval sentiment dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bluesky_sentiment.preprocessing import normalize_post_text

DATASET_NAME = "cardiffnlp/tweet_eval"
DATASET_CONFIG = "sentiment"

LABEL_TO_SENTIMENT: dict[int, str] = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed"


def load_tweet_eval_sentiment() -> dict[str, pd.DataFrame]:
    """Download/load train, validation, and test splits as pandas DataFrames."""
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
    return {split: dataset[split].to_pandas() for split in ("train", "validation", "test")}


def clean_text(text: str) -> str:
    """Apply starter text normalization (shared with model inference)."""
    return normalize_post_text(text)


def manipulate_split(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and transform a dataset split (add your custom dataset manipulation here)."""
    cleaned = df.copy()
    cleaned["text"] = cleaned["text"].astype(str).map(clean_text)
    cleaned = cleaned[cleaned["text"].str.len() > 0]
    cleaned = cleaned.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    cleaned["sentiment"] = cleaned["label"].map(LABEL_TO_SENTIMENT)
    return cleaned[["text", "label", "sentiment"]]


def summarize_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Print row counts and label distribution for each split."""
    for name, df in splits.items():
        counts = df["sentiment"].value_counts().to_dict()
        print(f"{name}: {len(df)} rows | {counts}")


def save_splits(
    splits: dict[str, pd.DataFrame],
    output_dir: Path,
    file_format: str = "csv",
) -> None:
    """Save processed splits to disk as CSV or Parquet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        if file_format == "parquet":
            out_path = output_dir / f"{name}.parquet"
            df.to_parquet(out_path, index=False)
        else:
            out_path = output_dir / f"{name}.csv"
            df.to_csv(out_path, index=False)
        print(f"Saved {name} -> {out_path}")


def main(output_dir: Path, file_format: str, dry_run: bool) -> None:
    print(f"Loading {DATASET_NAME} ({DATASET_CONFIG})...")
    raw_splits = load_tweet_eval_sentiment()
    processed_splits = {
        split: manipulate_split(df) for split, df in raw_splits.items()
    }

    summarize_splits(processed_splits)
    if not dry_run:
        save_splits(processed_splits, output_dir=output_dir, file_format=file_format)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load and manipulate the cardiffnlp/tweet_eval sentiment dataset."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write processed splits (default: data/processed).",
    )
    parser.add_argument(
        "--format",
        choices=("csv", "parquet"),
        default="csv",
        help="Output file format (default: csv).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect dataset stats without writing files to disk.",
    )
    args = parser.parse_args()
    main(output_dir=args.output_dir, file_format=args.format, dry_run=args.dry_run)
