"""Classify live incoming Bluesky posts as positive, neutral, or negative."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from pathlib import Path

from bluesky_sentiment import BlueskyStreamClient, SentimentClassifier, load_settings

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "sentiment_model.joblib"


async def main(model_path: Path, limit: int | None, languages: list[str] | None) -> None:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python scripts/train_model.py` first."
        )

    classifier = SentimentClassifier.load(model_path)
    settings = load_settings()
    stream = BlueskyStreamClient(settings=settings, languages=languages)

    lang_label = ",".join(languages) if languages else (",".join(settings.languages) or "all")
    print(
        f"Loaded model from {model_path} ({classifier.metadata.get('model_type', 'unknown')}).\n"
        f"Connecting to {settings.jetstream_base_uri} (languages={lang_label})...",
        flush=True,
    )

    counts: Counter[str] = Counter()
    total = 0
    try:
        async for post in stream.stream_posts(max_posts=limit):
            pred = classifier.predict_one(post.text)
            counts[pred.sentiment] += 1
            total += 1
            preview = post.text.replace("\n", " ")
            print(
                f"[{total}] [{pred.sentiment.upper():8s} {pred.confidence:.2f}] "
                f"{post.did} | {preview}"
            )
    except asyncio.CancelledError:
        pass
    finally:
        await stream.stop()
        print(
            f"\nStopped after {total} post(s). Summary: "
            f"positive={counts['positive']}, "
            f"neutral={counts['neutral']}, "
            f"negative={counts['negative']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run real-time sentiment analysis on live Bluesky posts."
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of posts to classify before exiting (use 0 for unlimited).",
    )
    parser.add_argument(
        "--lang",
        nargs="*",
        default=None,
        help="Optional language filter(s), e.g. --lang en. Defaults to JETSTREAM_LANGUAGES.",
    )
    args = parser.parse_args()
    post_limit = None if args.limit == 0 else args.limit

    try:
        asyncio.run(main(model_path=args.model_path, limit=post_limit, languages=args.lang))
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
