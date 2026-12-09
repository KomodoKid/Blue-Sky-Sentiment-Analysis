"""CLI entry point for running the Bluesky sentiment model directly or on live streams."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from pathlib import Path

from bluesky_sentiment.config import load_settings
from bluesky_sentiment.sentiment_model import SentimentClassifier
from bluesky_sentiment.stream import BlueskyStreamClient

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "sentiment_model.joblib"


async def stream_and_classify(
    classifier: SentimentClassifier,
    *,
    limit: int | None,
    languages: list[str] | None,
    keywords: list[str] | None = None,
) -> None:
    """Connect to Jetstream and classify live incoming Bluesky posts."""
    settings = load_settings()
    effective_langs = languages if languages is not None else (list(settings.languages) or ["en"])
    stream = BlueskyStreamClient(
        settings=settings,
        languages=effective_langs,
        keywords=keywords,
    )

    lang_label = ",".join(effective_langs) or "all"
    keyword_label = f", keywords={','.join(keywords)}" if keywords else ""
    print(
        f"Loaded model ({classifier.metadata.get('model_type', 'logreg')}).\n"
        f"Connecting to {settings.jetstream_base_uri} (languages={lang_label}{keyword_label})...",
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
        scanned_info = f" (scanned {stream.posts_scanned} posts)" if keywords else ""
        print(
            f"\nStopped after {total} post(s){scanned_info}. Summary: "
            f"positive={counts['positive']}, "
            f"neutral={counts['neutral']}, "
            f"negative={counts['negative']}"
        )


def main(argv: list[str] | None = None) -> None:
    """Run the sentiment model on a single `--text` or on the live Bluesky stream."""
    parser = argparse.ArgumentParser(
        description="Run real-time sentiment analysis on Bluesky posts or standalone text."
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Classify a single text string offline without connecting to Bluesky.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of live posts to classify before exiting (use 0 for unlimited).",
    )
    parser.add_argument(
        "--lang",
        nargs="*",
        default=None,
        help="Language filter(s) for live stream (defaults to JETSTREAM_LANGUAGES or 'en').",
    )
    parser.add_argument(
        "-k",
        "--keyword",
        nargs="+",
        default=None,
        help="Filter incoming posts to those containing any of these words (e.g. --keyword McDonalds).",
    )
    args = parser.parse_args(argv)

    classifier = SentimentClassifier.load_or_train(args.model_path)

    if args.text is not None:
        pred = classifier.predict_one(args.text)
        print(
            f"Sentiment: {pred.sentiment} (confidence={pred.confidence:.4f}) | "
            f"scores={pred.scores}"
        )
        return

    post_limit = None if args.limit == 0 else args.limit
    try:
        asyncio.run(
            stream_and_classify(
                classifier,
                limit=post_limit,
                languages=args.lang,
                keywords=args.keyword,
            )
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")


if __name__ == "__main__":
    main()
