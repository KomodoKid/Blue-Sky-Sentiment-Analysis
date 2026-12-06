"""Unit tests for dataset manipulation helpers in scripts/prepare_dataset.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "prepare_dataset.py"
_SPEC = importlib.util.spec_from_file_location("prepare_dataset", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
prepare_dataset = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prepare_dataset)


def test_clean_text_normalizes_whitespace() -> None:
    assert prepare_dataset.clean_text("  hello   world \n\t ! ") == "hello world !"


def test_manipulate_split_cleans_dedups_and_maps_labels() -> None:
    raw = pd.DataFrame(
        [
            {"text": "  Great   post! ", "label": 2},
            {"text": "Great post!", "label": 2},
            {"text": "   ", "label": 1},
            {"text": "Just okay", "label": 1},
            {"text": "Bad day", "label": 0},
        ]
    )

    processed = prepare_dataset.manipulate_split(raw)

    assert list(processed.columns) == ["text", "label", "sentiment"]
    assert processed["text"].tolist() == ["Great post!", "Just okay", "Bad day"]
    assert processed["sentiment"].tolist() == ["positive", "neutral", "negative"]


def test_save_splits_writes_csv_and_parquet(tmp_path: Path) -> None:
    df = pd.DataFrame([{"text": "Nice", "label": 2, "sentiment": "positive"}])

    csv_dir = tmp_path / "csv"
    prepare_dataset.save_splits({"train": df}, output_dir=csv_dir, file_format="csv")
    assert (csv_dir / "train.csv").exists()

    pq_dir = tmp_path / "parquet"
    prepare_dataset.save_splits({"train": df}, output_dir=pq_dir, file_format="parquet")
    assert (pq_dir / "train.parquet").exists()
