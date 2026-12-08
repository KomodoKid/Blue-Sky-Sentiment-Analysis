"""Stream live Bluesky posts over Jetstream WebSockets."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bluesky_sentiment import BlueskyStreamClient, load_settings


async def main(limit: int | None, languages: list[str] | None) -> None:
    settings = load_settings()
    stream = BlueskyStreamClient(settings=settings, languages=languages)
    lang_label = ",".join(languages) if languages else (",".join(settings.languages) or "all")
    print(f"Connecting to {settings.jetstream_base_uri} (languages={lang_label})...")

    count = 0
    try:
        async for post in stream.stream_posts(max_posts=limit):
            count += 1
            langs = ",".join(post.langs) or "unknown"
            preview = post.text.replace("\n", " ")
            print(f"[{count}] ({langs}) {post.did} | seq={post.seq} | {preview}")
    except asyncio.CancelledError:
        pass
    finally:
        await stream.stop()
        print(f"Stream stopped. Total posts received: {count} (last cursor={stream.cursor})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stream live Bluesky posts via Jetstream.")
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of posts to print before exiting (use 0 for unlimited).",
    )
    parser.add_argument(
        "--lang",
        nargs="*",
        default=None,
        help="Optional language filter(s), e.g. --lang en es. Defaults to JETSTREAM_LANGUAGES.",
    )
    args = parser.parse_args()
    post_limit = None if args.limit == 0 else args.limit

    try:
        asyncio.run(main(limit=post_limit, languages=args.lang))
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
