"""Fetch and print the next live English post from Bluesky Jetstream."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bluesky_sentiment import find_next_english_post, load_settings


async def main(timeout: float, verbose: bool) -> None:
    if verbose:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    else:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    settings = load_settings()
    print(f"Connecting to {settings.jetstream_base_uri}...", flush=True)
    await find_next_english_post(settings=settings, timeout=timeout, print_post=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch the next live English Bluesky post.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Seconds to wait before timing out.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print debug logs (useful if the connection appears to hang).",
    )
    args = parser.parse_args()
    asyncio.run(main(timeout=args.timeout, verbose=args.verbose))
