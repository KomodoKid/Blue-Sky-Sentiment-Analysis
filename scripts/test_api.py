"""Verify Bluesky API access (profile lookup, author feed, post hydration, and authenticated search/timeline)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bluesky_sentiment import BlueskyAPIClient, load_settings


async def main(actor: str, query: str, limit: int) -> None:
    settings = load_settings()
    async with BlueskyAPIClient(settings=settings) as api:
        mode = "authenticated" if api.is_authenticated else "public"
        print(f"Connected to Bluesky API ({mode} mode)")

        profile = await api.get_profile(actor)
        print(
            f"Profile: @{profile.handle} ({profile.display_name or 'No display name'}) "
            f"- {profile.followers_count} followers"
        )

        feed_page = await api.get_author_feed(actor, limit=limit)
        print(f"\nLatest {len(feed_page.posts)} posts from @{actor}:")
        for idx, post in enumerate(feed_page.posts, start=1):
            print(f"  {idx}. {post.text.replace(chr(10), ' ')[:120]}")

        if feed_page.posts:
            hydrated = await api.get_posts([post.uri for post in feed_page.posts[:2]])
            print(f"\nHydrated {len(hydrated)} post(s) via get_posts:")
            for post in hydrated:
                print(f"  - {post.uri} (@{post.author_handle}): {post.text.replace(chr(10), ' ')[:80]}")

        if api.is_authenticated:
            search_page = await api.search_posts(query=query, limit=limit)
            print(f"\nSearch results for {query!r} ({len(search_page.posts)} posts):")
            for idx, post in enumerate(search_page.posts, start=1):
                author = f"@{post.author_handle}" if post.author_handle else post.did
                print(f"  {idx}. {author}: {post.text.replace(chr(10), ' ')[:120]}")

            timeline = await api.get_timeline(limit=limit)
            print(f"\nHome timeline ({len(timeline.posts)} posts):")
            for idx, post in enumerate(timeline.posts, start=1):
                author = f"@{post.author_handle}" if post.author_handle else post.did
                print(f"  {idx}. {author}: {post.text.replace(chr(10), ' ')[:120]}")
        else:
            print(
                "\nNote: search_posts and get_timeline require BSKY_HANDLE and BSKY_APP_PASSWORD in .env."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Bluesky API connectivity.")
    parser.add_argument("--actor", default="bsky.app", help="Bluesky handle or DID to inspect.")
    parser.add_argument("--query", default="bluesky", help="Search query string (authenticated mode).")
    parser.add_argument("--limit", type=int, default=3, help="Number of posts per query.")
    args = parser.parse_args()

    asyncio.run(main(actor=args.actor, query=args.query, limit=args.limit))
