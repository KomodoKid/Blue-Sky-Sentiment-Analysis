"""Train, tune on validation, evaluate on test, and save the 3-class sentiment model."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from bluesky_sentiment.preprocessing import normalize_post_text
from bluesky_sentiment.sentiment_model import (
    ORDERED_NAMES,
    EvaluationMetrics,
    ModelType,
    SentimentClassifier,
    build_classifier_estimator,
    build_sentiment_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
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
    CandidateConfig("logreg", 0.5, "balanced"),
    CandidateConfig("logreg", 1.0, "balanced"),
    CandidateConfig("logreg", 2.0, "balanced"),
    CandidateConfig("logreg", 1.0, None),
    CandidateConfig("linear_svc", 0.25, "balanced"),
    CandidateConfig("linear_svc", 0.5, "balanced"),
    CandidateConfig("linear_svc", 1.0, "balanced"),
    CandidateConfig("linear_svc", 0.5, None),
)


def load_processed_splits(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load processed train, validation, and test CSV splits."""
    splits: dict[str, pd.DataFrame] = {}
    for name in ("train", "validation", "test"):
        csv_path = data_dir / f"{name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing {csv_path}. Run `python scripts/prepare_dataset.py` first."
            )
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
    word_min_df: int = 2,
    char_min_df: int = 5,
) -> tuple[SentimentClassifier, CandidateConfig, list[dict[str, Any]]]:
    """Vectorize once on train and select the best classifier by validation macro-F1."""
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
    best_estimator: Any = None
    best_cfg: CandidateConfig | None = None
    best_macro_f1 = -1.0

    for cfg in candidates:
        t_fit = time.perf_counter()
        estimator = build_classifier_estimator(
            model_type=cfg.model_type,
            c_value=cfg.c_value,
            class_weight=cfg.class_weight,
        )
        estimator.fit(X_train, train_labels)
        val_pred = estimator.predict(X_val)
        val_acc = float(accuracy_score(val_labels, val_pred))
        val_macro_f1 = float(f1_score(val_labels, val_pred, average="macro", zero_division=0))
        elapsed = time.perf_counter() - t_fit
        print(
            f"  tested {cfg.model_type:10s} C={cfg.c_value:<4} "
            f"class_weight={str(cfg.class_weight):8s} -> "
            f"val_macro_f1={val_macro_f1:.4f} ({elapsed:.1f}s)",
            flush=True,
        )
        leaderboard.append(
            {
                "model_type": cfg.model_type,
                "c_value": cfg.c_value,
                "class_weight": cfg.class_weight,
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_macro_f1, 4),
            }
        )
        if best_estimator is None or val_macro_f1 > best_macro_f1:
            best_estimator = estimator
            best_cfg = cfg
            best_macro_f1 = val_macro_f1

    assert best_estimator is not None and best_cfg is not None
    full_pipeline = Pipeline([("features", features), ("classifier", best_estimator)])
    best_model = SentimentClassifier(
        pipeline=full_pipeline,
        metadata={
            "model_type": best_cfg.model_type,
            "c_value": best_cfg.c_value,
            "class_weight": best_cfg.class_weight,
        },
    )
    return best_model, best_cfg, leaderboard


def format_metrics_report(title: str, metrics: EvaluationMetrics) -> str:
    """Format accuracy, macro-F1, per-class precision/recall/F1, and confusion matrix."""
    lines = [
        f"\n=== {title} ===",
        f"Accuracy : {metrics.accuracy:.4f}",
        f"Macro-F1 : {metrics.macro_f1:.4f}",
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


def main(data_dir: Path, model_path: Path, metrics_path: Path) -> None:
    splits = load_processed_splits(data_dir)
    train_df = splits["train"]
    val_df = splits["validation"]
    test_df = splits["test"]

    print(
        f"Training candidate models on {len(train_df)} train rows "
        f"and selecting by validation macro-F1 ({len(val_df)} rows)..."
    )
    best_model, best_cfg, leaderboard = select_best_model(
        train_df["text"].tolist(),
        train_df["label"].tolist(),
        val_df["text"].tolist(),
        val_df["label"].tolist(),
    )

    print("\nValidation Leaderboard:")
    for entry in sorted(leaderboard, key=lambda r: r["val_macro_f1"], reverse=True):
        print(
            f"  {entry['model_type']:10s} | C={entry['c_value']:<4} "
            f"| class_weight={str(entry['class_weight']):8s} "
            f"| val_acc={entry['val_accuracy']:.4f} | val_macro_f1={entry['val_macro_f1']:.4f}"
        )

    val_metrics = best_model.evaluate(val_df["text"].tolist(), val_df["label"].tolist())
    test_metrics = best_model.evaluate(test_df["text"].tolist(), test_df["label"].tolist())

    print(
        f"\nSelected model: {best_cfg.model_type} "
        f"(C={best_cfg.c_value}, class_weight={best_cfg.class_weight})"
    )
    print(format_metrics_report("Validation Results", val_metrics))
    print(format_metrics_report("Test Results (Held-Out)", test_metrics))

    best_model.metadata.update(
        {
            "validation_macro_f1": round(val_metrics.macro_f1, 4),
            "test_macro_f1": round(test_metrics.macro_f1, 4),
            "test_accuracy": round(test_metrics.accuracy, 4),
        }
    )
    saved_model = best_model.save(model_path)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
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
    args = parser.parse_args()
    main(data_dir=args.data_dir, model_path=args.model_path, metrics_path=args.metrics_path)
