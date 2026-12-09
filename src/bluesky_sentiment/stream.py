"""Real-time Bluesky post streaming over Jetstream WebSockets."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import os
import re
import ssl
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any

import certifi
from atproto import AsyncJetstreamClient, models

from bluesky_sentiment.config import (
    DEFAULT_POST_COLLECTION,
    BlueskySettings,
    load_settings,
)
from bluesky_sentiment.models import BlueskyPost, post_from_jetstream_commit

logger = logging.getLogger(__name__)

PostCallback = Callable[[BlueskyPost], Awaitable[None] | None]
ErrorCallback = Callable[[BaseException], Awaitable[None] | None]


def _matches_languages(post: BlueskyPost, allowed_languages: frozenset[str]) -> bool:
    if not allowed_languages:
        return True
    return any(lang in allowed_languages for lang in post.langs)


def compile_keyword_patterns(keywords: Sequence[str] | None) -> tuple[re.Pattern[str], ...]:
    """Compile case-insensitive whole-word/phrase patterns for stream filtering."""
    if not keywords:
        return ()
    cleaned = [kw.strip() for kw in keywords if kw and kw.strip()]
    return tuple(
        re.compile(rf"(?<!\w){re.escape(kw)}(?!\w)", re.IGNORECASE)
        for kw in cleaned
    )


def _matches_keywords(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    if not patterns:
        return True
    return any(pattern.search(text) is not None for pattern in patterns)


async def _invoke_callback(callback: Callable[[Any], Any], arg: Any) -> None:
    result = callback(arg)
    if inspect.isawaitable(result):
        await result


def _build_ssl_context() -> ssl.SSLContext | None:
    """Fall back to certifi CA bundle when Python's default OpenSSL CA file is missing (common on macOS)."""
    cafile = ssl.get_default_verify_paths().cafile
    if cafile and os.path.exists(cafile):
        return None
    return ssl.create_default_context(cafile=certifi.where())


class _LoggingJetstreamClient(AsyncJetstreamClient):
    """AsyncJetstreamClient with certifi SSL fallback and visible retry warnings."""

    def _get_connect_kwargs(self) -> dict[str, Any]:
        kwargs = super()._get_connect_kwargs()
        if "ssl" not in kwargs:
            ssl_ctx = _build_ssl_context()
            if ssl_ctx is not None:
                kwargs["ssl"] = ssl_ctx
        return kwargs

    def _handle_websocket_error_or_stop(self, exception: Exception) -> bool:
        should_stop = super()._handle_websocket_error_or_stop(exception)
        if not should_stop:
            logger.warning("Jetstream connection error (retrying): %s", exception)
        return should_stop


class BlueskyStreamClient:
    """Async WebSocket client that streams live Bluesky posts via Jetstream v2."""

    def __init__(
        self,
        settings: BlueskySettings | None = None,
        *,
        cursor: int | None = None,
        languages: tuple[str, ...] | list[str] | None = None,
        keywords: Sequence[str] | None = None,
        recv_timeout: float | None = 60.0,
        compress: bool = True,
    ) -> None:
        self._settings = settings or load_settings()
        raw_langs = languages if languages is not None else self._settings.languages
        self._allowed_languages = frozenset(lang.strip().lower() for lang in raw_langs if lang.strip())
        self._keyword_patterns = compile_keyword_patterns(keywords)
        self._posts_scanned = 0

        params: models.NetworkBskyJetstreamSubscribeEvents.ParamsDict = {
            "collections": [DEFAULT_POST_COLLECTION],
            "kinds": ["commit"],
        }
        if cursor is not None:
            params["cursor"] = cursor

        self._client = _LoggingJetstreamClient(
            params=params,
            base_uri=self._settings.jetstream_base_uri,
            recv_timeout=recv_timeout,
            compress=compress,
        )
        self._last_seq: int | None = cursor

    @property
    def cursor(self) -> int | None:
        """Return the latest Jetstream sequence cursor observed."""
        return self._client.cursor if self._client.cursor is not None else self._last_seq

    @property
    def posts_scanned(self) -> int:
        """Return the count of language-matching posts examined (before keyword filtering)."""
        return self._posts_scanned

    def extract_post(
        self,
        event: models.NetworkBskyJetstreamSubscribeEvents.Commit
        | models.NetworkBskyJetstreamSubscribeEvents.Identity
        | models.NetworkBskyJetstreamSubscribeEvents.Account
        | models.NetworkBskyJetstreamSubscribeEvents.Sync
        | models.NetworkBskyJetstreamSubscribeEvents.Info,
    ) -> BlueskyPost | None:
        """Convert a Jetstream event to a BlueskyPost if it matches our filters."""
        if not isinstance(event, models.NetworkBskyJetstreamSubscribeEvents.Commit):
            return None

        self._last_seq = event.seq
        post = post_from_jetstream_commit(event)
        if post is None:
            return None

        if not _matches_languages(post, self._allowed_languages):
            return None

        self._posts_scanned += 1
        if not _matches_keywords(post.text, self._keyword_patterns):
            return None

        return post

    async def start(
        self,
        on_post: PostCallback,
        on_error: ErrorCallback | None = None,
        max_posts: int | None = None,
    ) -> None:
        """Start streaming live posts and pass each normalized post to `on_post`."""
        delivered = 0
        stop_requested = False

        async def handle_event(event: Any) -> None:
            nonlocal delivered, stop_requested
            if stop_requested:
                return

            post = self.extract_post(event)
            if post is None:
                return

            await _invoke_callback(on_post, post)
            delivered += 1
            if max_posts is not None and delivered >= max_posts:
                stop_requested = True
                await self.stop()

        async def handle_error(error: BaseException) -> None:
            if on_error is not None:
                await _invoke_callback(on_error, error)
            else:
                logger.warning("Jetstream stream error: %s", error)

        await self._client.start(handle_event, handle_error)

    async def stream_posts(
        self,
        max_posts: int | None = None,
        queue_maxsize: int = 1000,
    ) -> AsyncIterator[BlueskyPost]:
        """Async generator yielding live BlueskyPost objects from the WebSocket stream."""
        queue: asyncio.Queue[BlueskyPost | BaseException | None] = asyncio.Queue(
            maxsize=queue_maxsize
        )

        async def enqueue_post(post: BlueskyPost) -> None:
            await queue.put(post)

        async def run_client() -> None:
            try:
                await self.start(on_post=enqueue_post, max_posts=max_posts)
            except BaseException as exc:  # pragma: no cover - surfaced via queue
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(exc)
            finally:
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(None)

        runner = asyncio.create_task(run_client())
        yielded = 0
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item

                yield item
                yielded += 1
                if max_posts is not None and yielded >= max_posts:
                    break
        finally:
            await self.stop()
            if not runner.done():
                runner.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await runner

    async def stop(self) -> None:
        """Stop the underlying Jetstream WebSocket client."""
        await self._client.stop()


async def find_next_english_post(
    settings: BlueskySettings | None = None,
    *,
    timeout: float | None = 30.0,
    print_post: bool = True,
) -> BlueskyPost:
    """Wait for the next live English Bluesky post, optionally print it, and return it."""
    # Disable zstd dictionary download when fetching just a single post to avoid an extra HTTP round-trip.
    stream = BlueskyStreamClient(settings=settings, languages=("en",), compress=False)

    async def _next_post() -> BlueskyPost:
        async for post in stream.stream_posts(max_posts=1):
            return post
        raise RuntimeError("Stream ended before an English post was received.")

    post = await asyncio.wait_for(_next_post(), timeout=timeout)
    if print_post:
        print(f"URI: {post.uri}")
        print(f"Author DID: {post.did}")
        print(f"Created At: {post.created_at}")
        print(f"Text: {post.text}")
    return post
