"""3-class sentiment classifier (negative, neutral, positive) built with scikit-learn."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from bluesky_sentiment.preprocessing import normalize_post_text

SentimentLabel = Literal["negative", "neutral", "positive"]
ModelType = Literal["logreg", "linear_svc"]

LABEL_TO_SENTIMENT: dict[int, SentimentLabel] = {
    0: "negative",
    1: "neutral",
    2: "positive",
}
SENTIMENT_TO_LABEL: dict[SentimentLabel, int] = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}
ORDERED_LABELS: tuple[int, ...] = (0, 1, 2)
ORDERED_NAMES: tuple[SentimentLabel, ...] = ("negative", "neutral", "positive")


@dataclass(frozen=True, slots=True)
class SentimentPrediction:
    """Predicted sentiment class and per-class confidence scores for one post."""

    label: int
    sentiment: SentimentLabel
    confidence: float
    scores: dict[str, float]


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    """Evaluation summary across all three sentiment classes."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_evaluation_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> EvaluationMetrics:
    """Compute accuracy, macro precision/recall/F1, per-class metrics, and confusion matrix."""
    y_true_list = [int(label) for label in y_true]
    y_pred_list = [int(label) for label in y_pred]

    report = classification_report(
        y_true_list,
        y_pred_list,
        labels=list(ORDERED_LABELS),
        target_names=list(ORDERED_NAMES),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in ORDERED_NAMES
    }
    cm = confusion_matrix(y_true_list, y_pred_list, labels=list(ORDERED_LABELS)).tolist()

    return EvaluationMetrics(
        accuracy=float(accuracy_score(y_true_list, y_pred_list)),
        macro_precision=float(
            precision_score(y_true_list, y_pred_list, average="macro", zero_division=0)
        ),
        macro_recall=float(
            recall_score(y_true_list, y_pred_list, average="macro", zero_division=0)
        ),
        macro_f1=float(f1_score(y_true_list, y_pred_list, average="macro", zero_division=0)),
        per_class=per_class,
        confusion_matrix=cm,
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def build_classifier_estimator(
    *,
    model_type: ModelType = "logreg",
    c_value: float = 1.0,
    class_weight: str | None = "balanced",
) -> Any:
    """Create the linear classifier estimator for the sentiment pipeline."""
    if model_type == "logreg":
        return LogisticRegression(
            C=c_value,
            class_weight=class_weight,
            max_iter=1000,
            random_state=42,
        )
    if model_type == "linear_svc":
        return LinearSVC(
            C=c_value,
            class_weight=class_weight,
            random_state=42,
        )
    raise ValueError(f"Unsupported model_type: {model_type!r}")


def build_sentiment_pipeline(
    *,
    model_type: ModelType = "logreg",
    c_value: float = 1.0,
    class_weight: str | None = "balanced",
    word_max_features: int = 80_000,
    char_max_features: int = 80_000,
    word_min_df: int = 2,
    char_min_df: int = 5,
) -> Pipeline:
    """Create a TF-IDF (word + character n-gram) + linear classifier pipeline."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=word_min_df,
                    max_features=word_max_features,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=char_min_df,
                    max_features=char_max_features,
                ),
            ),
        ]
    )

    estimator = build_classifier_estimator(
        model_type=model_type,
        c_value=c_value,
        class_weight=class_weight,
    )
    return Pipeline([("features", features), ("classifier", estimator)])


class SentimentClassifier:
    """Wrapper around a fitted scikit-learn pipeline with consistent normalization."""

    def __init__(
        self,
        pipeline: Pipeline,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.metadata: dict[str, Any] = metadata or {}

    @classmethod
    def fit_new(
        cls,
        texts: Sequence[str],
        labels: Sequence[int],
        *,
        model_type: ModelType = "logreg",
        c_value: float = 1.0,
        class_weight: str | None = "balanced",
        word_max_features: int = 80_000,
        char_max_features: int = 80_000,
        word_min_df: int = 2,
        char_min_df: int = 5,
    ) -> SentimentClassifier:
        """Build and fit a new SentimentClassifier on training texts and integer labels."""
        pipeline = build_sentiment_pipeline(
            model_type=model_type,
            c_value=c_value,
            class_weight=class_weight,
            word_max_features=word_max_features,
            char_max_features=char_max_features,
            word_min_df=word_min_df,
            char_min_df=char_min_df,
        )
        cleaned = [normalize_post_text(text) for text in texts]
        pipeline.fit(cleaned, list(labels))
        return cls(
            pipeline=pipeline,
            metadata={
                "model_type": model_type,
                "c_value": c_value,
                "class_weight": class_weight,
            },
        )

    def predict_labels(self, texts: Sequence[str]) -> list[int]:
        """Predict integer class labels (0=negative, 1=neutral, 2=positive)."""
        if not texts:
            return []
        cleaned = [normalize_post_text(text) for text in texts]
        preds = self.pipeline.predict(cleaned)
        return [int(label) for label in preds]

    def predict_scores(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (N, 3) array of per-class probabilities/softmax scores."""
        if not texts:
            return np.empty((0, len(ORDERED_LABELS)), dtype=float)

        cleaned = [normalize_post_text(text) for text in texts]
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba(cleaned)
            return np.asarray(probs, dtype=float)

        decision = self.pipeline.decision_function(cleaned)
        decision_arr = np.asarray(decision, dtype=float)
        if decision_arr.ndim == 1:
            decision_arr = np.column_stack([-decision_arr, decision_arr])
        return _softmax(decision_arr)

    def predict(self, texts: Sequence[str]) -> list[SentimentPrediction]:
        """Predict sentiment label and per-class scores for each text."""
        if not texts:
            return []

        probs = self.predict_scores(texts)
        classes = [int(c) for c in self.pipeline.classes_]
        results: list[SentimentPrediction] = []
        for row in probs:
            score_map = {
                LABEL_TO_SENTIMENT[cls_id]: round(float(score), 4)
                for cls_id, score in zip(classes, row)
            }
            best_idx = int(np.argmax(row))
            best_label = classes[best_idx]
            results.append(
                SentimentPrediction(
                    label=best_label,
                    sentiment=LABEL_TO_SENTIMENT[best_label],
                    confidence=round(float(row[best_idx]), 4),
                    scores=score_map,
                )
            )
        return results

    def predict_one(self, text: str) -> SentimentPrediction:
        """Predict sentiment for a single post."""
        return self.predict([text])[0]

    def evaluate(self, texts: Sequence[str], y_true: Sequence[int]) -> EvaluationMetrics:
        """Evaluate accuracy, macro precision/recall/F1, per-class metrics, and confusion matrix."""
        y_pred = self.predict_labels(texts)
        return compute_evaluation_metrics(y_true, y_pred)

    def save(self, path: str | Path, *, compress: int = 3) -> Path:
        """Serialize the fitted model and metadata to disk with joblib."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"pipeline": self.pipeline, "metadata": self.metadata},
            out_path,
            compress=compress,
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> SentimentClassifier:
        """Load a serialized SentimentClassifier from disk."""
        payload = joblib.load(Path(path))
        return cls(pipeline=payload["pipeline"], metadata=payload.get("metadata", {}))

    @classmethod
    def load_or_train(
        cls,
        path: str | Path,
        *,
        model_type: ModelType = "logreg",
        c_value: float = 1.0,
        class_weight: str | None = "balanced",
        word_min_df: int = 2,
        char_min_df: int = 5,
    ) -> SentimentClassifier:
        """Load a saved model, or auto-download tweet_eval and train if the file is missing."""
        model_path = Path(path)
        if model_path.exists():
            return cls.load(model_path)

        from datasets import load_dataset

        print(
            f"No saved model found at {model_path}. "
            "Downloading cardiffnlp/tweet_eval (sentiment) and training model..."
        )
        dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")
        seen: set[tuple[str, int]] = set()
        texts: list[str] = []
        labels: list[int] = []
        for row in dataset["train"]:
            cleaned = normalize_post_text(str(row["text"]))
            label = int(row["label"])
            if cleaned and (cleaned, label) not in seen:
                seen.add((cleaned, label))
                texts.append(cleaned)
                labels.append(label)

        classifier = cls.fit_new(
            texts,
            labels,
            model_type=model_type,
            c_value=c_value,
            class_weight=class_weight,
            word_min_df=word_min_df,
            char_min_df=char_min_df,
        )
        classifier.save(model_path)
        print(f"Saved newly trained model -> {model_path}")
        return classifier
