"""Train, tune on validation, evaluate on test, and save the 3-class sentiment model."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bluesky_sentiment.preprocessing import normalize_post_text
from bluesky_sentiment.sentiment_model import (
    ORDERED_NAMES,
    EvaluationMetrics,
    ModelType,
    SentimentClassifier,
    build_classifier_estimator,
    build_sentiment_pipeline,
    compute_evaluation_metrics,
)

SelectionMetric = Literal["macro_precision", "macro_f1"]

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "sentiment_model.joblib"
DEFAULT_METRICS_PATH = REPO_ROOT / "models" / "metrics.json"


@dataclass(frozen=True, slots=True)
class CandidateConfig:
    """Hyperparameter configuration evaluated on the validation split."""

    model_type: ModelType
    c_value: float
    class_weight: str | None


DEFAULT_CANDIDATES: tuple[CandidateConfig, ...] = (
    CandidateConfig("logreg", 0.25, None),
    CandidateConfig("logreg", 0.5, None),
    CandidateConfig("logreg", 1.0, None),
    CandidateConfig("logreg", 2.0, None),
    CandidateConfig("logreg", 0.5, "balanced"),
    CandidateConfig("logreg", 1.0, "balanced"),
    CandidateConfig("linear_svc", 0.1, None),
    CandidateConfig("linear_svc", 0.25, None),
    CandidateConfig("linear_svc", 0.5, None),
    CandidateConfig("linear_svc", 1.0, None),
    CandidateConfig("linear_svc", 0.25, "balanced"),
    CandidateConfig("linear_svc", 0.5, "balanced"),
)


def load_processed_splits(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load processed train/validation/test CSV splits, auto-downloading if missing."""
    required_paths = [data_dir / f"{name}.csv" for name in ("train", "validation", "test")]
    if not all(path.exists() for path in required_paths):
        from datasets import load_dataset

        print(
            f"Processed CSVs not found in {data_dir}. "
            "Downloading and preparing cardiffnlp/tweet_eval (sentiment)..."
        )
        dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")
        data_dir.mkdir(parents=True, exist_ok=True)
        for name in ("train", "validation", "test"):
            df = dataset[name].to_pandas()
            df["text"] = df["text"].astype(str).map(normalize_post_text)
            df = df[df["text"].str.len() > 0]
            df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
            df[["text", "label"]].to_csv(data_dir / f"{name}.csv", index=False)

    splits: dict[str, pd.DataFrame] = {}
    for name in ("train", "validation", "test"):
        csv_path = data_dir / f"{name}.csv"
        df = pd.read_csv(csv_path)
        df["text"] = df["text"].fillna("").astype(str)
        df["label"] = df["label"].astype(int)
        splits[name] = df
    return splits


def select_best_model(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    candidates: tuple[CandidateConfig, ...] = DEFAULT_CANDIDATES,
    *,
    selection_metric: SelectionMetric = "macro_f1",
    min_class_recall: float = 0.25,
    word_min_df: int = 2,
    char_min_df: int = 5,
) -> tuple[SentimentClassifier, CandidateConfig, list[dict[str, Any]]]:
    """Vectorize once on train and select the best classifier by validation metric."""
    t0 = time.perf_counter()
    base_pipeline = build_sentiment_pipeline(
        word_min_df=word_min_df,
        char_min_df=char_min_df,
    )
    features = base_pipeline.named_steps["features"]

    clean_train = [normalize_post_text(text) for text in train_texts]
    clean_val = [normalize_post_text(text) for text in val_texts]
    X_train = features.fit_transform(clean_train)
    X_val = features.transform(clean_val)
    print(
        f"Vectorized {len(clean_train)} train and {len(clean_val)} val rows "
        f"into {X_train.shape[1]} features in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )

    leaderboard: list[dict[str, Any]] = []
    evaluated: list[tuple[CandidateConfig, Any, EvaluationMetrics, bool]] = []

    for cfg in candidates:
        t_fit = time.perf_counter()
        estimator = build_classifier_estimator(
            model_type=cfg.model_type,
            c_value=cfg.c_value,
            class_weight=cfg.class_weight,
        )
        estimator.fit(X_train, train_labels)
        val_pred = estimator.predict(X_val)
        metrics = compute_evaluation_metrics(val_labels, val_pred)
        min_recall = min(metrics.per_class[name]["recall"] for name in ORDERED_NAMES)
        eligible = min_recall >= min_class_recall
        elapsed = time.perf_counter() - t_fit
        print(
            f"  tested {cfg.model_type:10s} C={cfg.c_value:<4} "
            f"class_weight={str(cfg.class_weight):8s} -> "
            f"macro_prec={metrics.macro_precision:.4f}, "
            f"macro_rec={metrics.macro_recall:.4f}, "
            f"macro_f1={metrics.macro_f1:.4f} ({elapsed:.1f}s)",
            flush=True,
        )
        leaderboard.append(
            {
                "model_type": cfg.model_type,
                "c_value": cfg.c_value,
                "class_weight": cfg.class_weight,
                "val_accuracy": round(metrics.accuracy, 4),
                "val_macro_precision": round(metrics.macro_precision, 4),
                "val_macro_recall": round(metrics.macro_recall, 4),
                "val_macro_f1": round(metrics.macro_f1, 4),
                "eligible_min_recall": eligible,
                "val_per_class": {
                    name: {
                        "precision": round(metrics.per_class[name]["precision"], 4),
                        "recall": round(metrics.per_class[name]["recall"], 4),
                        "f1": round(metrics.per_class[name]["f1"], 4),
                    }
                    for name in ORDERED_NAMES
                },
            }
        )
        evaluated.append((cfg, estimator, metrics, eligible))

    eligible_pool = [item for item in evaluated if item[3]]
    pool = eligible_pool or evaluated
    best_cfg, best_estimator, _best_metrics, _ = max(
        pool,
        key=lambda item: getattr(item[2], selection_metric),
    )

    full_pipeline = Pipeline([("features", features), ("classifier", best_estimator)])
    best_model = SentimentClassifier(
        pipeline=full_pipeline,
        metadata={
            "model_type": best_cfg.model_type,
            "c_value": best_cfg.c_value,
            "class_weight": best_cfg.class_weight,
            "optimized_for": selection_metric,
        },
    )
    return best_model, best_cfg, leaderboard


def format_metrics_report(title: str, metrics: EvaluationMetrics) -> str:
    """Format accuracy, macro precision/recall/F1, per-class stats, and confusion matrix."""
    lines = [
        f"\n=== {title} ===",
        f"Accuracy        : {metrics.accuracy:.4f}",
        f"Macro-Precision : {metrics.macro_precision:.4f}",
        f"Macro-Recall    : {metrics.macro_recall:.4f}",
        f"Macro-F1        : {metrics.macro_f1:.4f}",
        "Per-class:",
    ]
    for name in ORDERED_NAMES:
        cls_stats = metrics.per_class[name]
        lines.append(
            f"  {name:8s} -> precision: {cls_stats['precision']:.4f}, "
            f"recall: {cls_stats['recall']:.4f}, "
            f"f1: {cls_stats['f1']:.4f} (n={cls_stats['support']})"
        )
    lines.append("Confusion matrix (rows=true [neg, neu, pos], cols=pred [neg, neu, pos]):")
    for name, row in zip(ORDERED_NAMES, metrics.confusion_matrix):
        lines.append(f"  {name:8s}: {row}")
    return "\n".join(lines)


def main(
    data_dir: Path,
    model_path: Path,
    metrics_path: Path,
    selection_metric: SelectionMetric = "macro_f1",
    min_class_recall: float = 0.25,
) -> None:
    splits = load_processed_splits(data_dir)
    train_df = splits["train"]
    val_df = splits["validation"]
    test_df = splits["test"]

    print(
        f"Training candidate models on {len(train_df)} train rows "
        f"and selecting by validation {selection_metric} "
        f"(min_class_recall>={min_class_recall:.2f}, {len(val_df)} val rows)..."
    )
    best_model, best_cfg, leaderboard = select_best_model(
        train_df["text"].tolist(),
        train_df["label"].tolist(),
        val_df["text"].tolist(),
        val_df["label"].tolist(),
        selection_metric=selection_metric,
        min_class_recall=min_class_recall,
    )

    sort_key = f"val_{selection_metric}"
    print("\nValidation Leaderboard:")
    for entry in sorted(leaderboard, key=lambda r: r[sort_key], reverse=True):
        pc = entry["val_per_class"]
        print(
            f"  {entry['model_type']:10s} | C={entry['c_value']:<4} "
            f"| weight={str(entry['class_weight']):8s} "
            f"| macro_P={entry['val_macro_precision']:.4f} "
            f"| macro_R={entry['val_macro_recall']:.4f} "
            f"| macro_F1={entry['val_macro_f1']:.4f} "
            f"| P(neg/neu/pos)={pc['negative']['precision']:.2f}/"
            f"{pc['neutral']['precision']:.2f}/{pc['positive']['precision']:.2f}"
        )

    val_metrics = best_model.evaluate(val_df["text"].tolist(), val_df["label"].tolist())
    test_metrics = best_model.evaluate(test_df["text"].tolist(), test_df["label"].tolist())

    print(
        f"\nSelected model: {best_cfg.model_type} "
        f"(C={best_cfg.c_value}, class_weight={best_cfg.class_weight}, "
        f"optimized_for={selection_metric})"
    )
    print(format_metrics_report("Validation Results", val_metrics))
    print(format_metrics_report("Test Results (Held-Out)", test_metrics))

    best_model.metadata.update(
        {
            "validation_macro_precision": round(val_metrics.macro_precision, 4),
            "validation_macro_recall": round(val_metrics.macro_recall, 4),
            "validation_macro_f1": round(val_metrics.macro_f1, 4),
            "test_macro_precision": round(test_metrics.macro_precision, 4),
            "test_macro_recall": round(test_metrics.macro_recall, 4),
            "test_macro_f1": round(test_metrics.macro_f1, 4),
            "test_accuracy": round(test_metrics.accuracy, 4),
        }
    )
    saved_model = best_model.save(model_path)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "selection_metric": selection_metric,
        "min_class_recall": min_class_recall,
        "selected_config": {
            "model_type": best_cfg.model_type,
            "c_value": best_cfg.c_value,
            "class_weight": best_cfg.class_weight,
        },
        "validation": val_metrics.to_dict(),
        "test": test_metrics.to_dict(),
        "leaderboard": leaderboard,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved model -> {saved_model}")
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate the sentiment model.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument(
        "--metric",
        choices=("macro_precision", "macro_f1"),
        default="macro_f1",
        help="Validation metric to optimize when selecting the model (default: macro_f1).",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.25,
        help="Minimum per-class validation recall required to avoid degenerate predictions.",
    )
    args = parser.parse_args()
    main(
        data_dir=args.data_dir,
        model_path=args.model_path,
        metrics_path=args.metrics_path,
        selection_metric=args.metric,
        min_class_recall=args.min_recall,
    )
