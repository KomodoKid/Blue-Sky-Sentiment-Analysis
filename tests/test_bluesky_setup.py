"""Unit tests for Bluesky API client, Jetstream stream filtering, and post normalization."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from atproto import models

from bluesky_sentiment.api_client import BlueskyAPIClient
from bluesky_sentiment.config import BlueskySettings, load_settings
from bluesky_sentiment.models import post_from_jetstream_commit, post_from_post_view
from bluesky_sentiment.stream import (
    BlueskyStreamClient,
    _LoggingJetstreamClient,
    find_next_english_post,
)


def _make_commit_event(
    *,
    text: str = "Hello Bluesky!",
    operation: str = "create",
    collection: str = "app.bsky.feed.post",
    langs: list[str] | None = None,
    seq: int = 12345,
) -> models.NetworkBskyJetstreamSubscribeEvents.Commit:
    record = models.AppBskyFeedPost.Record(
        text=text,
        created_at="2026-12-02T20:00:00Z",
        langs=langs,
        reply=models.AppBskyFeedPost.ReplyRef(
            parent=models.ComAtprotoRepoStrongRef.Main(
                cid="bafyreiparent",
                uri="at://did:plc:parent/app.bsky.feed.post/1",
            ),
            root=models.ComAtprotoRepoStrongRef.Main(
                cid="bafyreiroot",
                uri="at://did:plc:root/app.bsky.feed.post/0",
            ),
        ),
    )
    return models.NetworkBskyJetstreamSubscribeEvents.Commit(
        collection=collection,
        did="did:plc:author123",
        operation=operation,
        rev="3kabc123",
        rkey="3lrkey123",
        seq=seq,
        time="2026-12-02T20:00:00.000000Z",
        cid="bafyreipostcid",
        record=record,
    )


def test_load_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("BSKY_HANDLE", "alice.bsky.social")
    monkeypatch.setenv("BSKY_APP_PASSWORD", "abcd-1234-efgh-5678")
    monkeypatch.setenv("JETSTREAM_LANGUAGES", "EN, es , ")

    settings = load_settings(env_file=str(env_file))
    assert settings.has_credentials is True
    assert settings.handle == "alice.bsky.social"
    assert settings.languages == ("en", "es")


def test_post_from_jetstream_commit_extracts_fields() -> None:
    event = _make_commit_event(text="  Great day today!  ", langs=["EN"])
    post = post_from_jetstream_commit(event)

    assert post is not None
    assert post.uri == "at://did:plc:author123/app.bsky.feed.post/3lrkey123"
    assert post.cid == "bafyreipostcid"
    assert post.did == "did:plc:author123"
    assert post.text == "Great day today!"
    assert post.langs == ("en",)
    assert post.reply_parent_uri == "at://did:plc:parent/app.bsky.feed.post/1"
    assert post.reply_root_uri == "at://did:plc:root/app.bsky.feed.post/0"
    assert post.seq == 12345
    assert post.source == "jetstream"


def test_post_from_jetstream_commit_ignores_non_create_and_blank_text() -> None:
    assert post_from_jetstream_commit(_make_commit_event(operation="delete")) is None
    assert post_from_jetstream_commit(_make_commit_event(operation="update")) is None
    assert post_from_jetstream_commit(_make_commit_event(text="   \n  ")) is None


def test_post_from_post_view_extracts_fields() -> None:
    post_view = SimpleNamespace(
        uri="at://did:plc:abc/app.bsky.feed.post/999",
        cid="bafyreicid",
        author=SimpleNamespace(did="did:plc:abc", handle="alice.bsky.social"),
        record=models.AppBskyFeedPost.Record(
            text="Testing the API",
            created_at="2026-12-02T20:05:00Z",
            langs=["en"],
        ),
    )

    post = post_from_post_view(post_view)  # type: ignore[arg-type]
    assert post is not None
    assert post.author_handle == "alice.bsky.social"
    assert post.text == "Testing the API"
    assert post.langs == ("en",)
    assert post.source == "api"


def test_stream_extract_post_filters_by_language_and_tracks_cursor() -> None:
    stream = BlueskyStreamClient(
        settings=BlueskySettings(),
        languages=("en",),
    )

    es_event = _make_commit_event(text="Hola mundo", langs=["es"], seq=100)
    en_event = _make_commit_event(text="Hello world", langs=["en"], seq=101)

    assert stream.extract_post(es_event) is None
    assert stream.cursor == 100

    post = stream.extract_post(en_event)
    assert post is not None
    assert post.text == "Hello world"
    assert stream.cursor == 101


def test_api_client_public_and_authenticated_flows() -> None:
    async def run() -> None:
        mock_client = AsyncMock()
        mock_client.app.bsky.feed.search_posts.return_value = SimpleNamespace(
            cursor="next-cursor",
            posts=[
                SimpleNamespace(
                    uri="at://did:plc:abc/app.bsky.feed.post/1",
                    cid="bafy1",
                    author=SimpleNamespace(did="did:plc:abc", handle="bob.bsky.social"),
                    record={"text": "Loving Bluesky!", "langs": ["en"], "createdAt": "2026-12-02T20:10:00Z"},
                )
            ],
        )

        mock_client.app.bsky.feed.get_author_feed.return_value = SimpleNamespace(
            cursor="feed-cursor",
            feed=[
                SimpleNamespace(
                    post=SimpleNamespace(
                        uri="at://did:plc:abc/app.bsky.feed.post/0",
                        cid="bafy0",
                        author=SimpleNamespace(did="did:plc:abc", handle="bob.bsky.social"),
                        record={"text": "Public feed post", "langs": ["en"], "createdAt": "2026-12-02T20:09:00Z"},
                    )
                )
            ],
        )

        # Public mode
        public_api = BlueskyAPIClient(settings=BlueskySettings(), client=mock_client)
        await public_api.connect()
        assert public_api.is_authenticated is False
        mock_client.login.assert_not_awaited()

        feed_page = await public_api.get_author_feed("bob.bsky.social", limit=5)
        assert feed_page.cursor == "feed-cursor"
        assert len(feed_page.posts) == 1
        assert feed_page.posts[0].text == "Public feed post"

        with pytest.raises(PermissionError):
            await public_api.search_posts("bluesky")

        with pytest.raises(PermissionError):
            await public_api.get_timeline()

        # Authenticated mode
        auth_settings = BlueskySettings(handle="me.bsky.social", app_password="app-pw")
        auth_api = BlueskyAPIClient(settings=auth_settings, client=mock_client)
        await auth_api.connect()
        assert auth_api.is_authenticated is True
        mock_client.login.assert_awaited_once_with(
            login="me.bsky.social",
            password="app-pw",
        )

        page = await auth_api.search_posts("bluesky", limit=5, lang="en")
        assert page.cursor == "next-cursor"
        assert len(page.posts) == 1
        assert page.posts[0].text == "Loving Bluesky!"

    asyncio.run(run())


def test_find_next_english_post_skips_non_english_and_prints(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def run() -> None:
        es_event = _make_commit_event(text="Buenos dias", langs=["es"], seq=200)
        en_event = _make_commit_event(text="Good morning Bluesky!", langs=["en"], seq=201)

        async def fake_start(self, on_post, on_error=None, max_posts=None):
            for event in (es_event, en_event):
                post = self.extract_post(event)
                if post is not None:
                    await on_post(post)
                    if max_posts == 1:
                        break

        monkeypatch.setattr(BlueskyStreamClient, "start", fake_start)
        post = await find_next_english_post(settings=BlueskySettings(), print_post=True)
        assert post.text == "Good morning Bluesky!"
        assert post.langs == ("en",)

    asyncio.run(run())
    captured = capsys.readouterr()
    assert "Good morning Bluesky!" in captured.out
    assert "Buenos dias" not in captured.out


def test_jetstream_ssl_fallback_when_default_cafile_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ssl

    monkeypatch.setattr(
        ssl,
        "get_default_verify_paths",
        lambda: SimpleNamespace(cafile="/nonexistent/cert.pem"),
    )
    client = _LoggingJetstreamClient()
    kwargs = client._get_connect_kwargs()
    assert isinstance(kwargs.get("ssl"), ssl.SSLContext)


def test_stream_extract_post_filters_by_keywords_case_insensitive() -> None:
    stream = BlueskyStreamClient(
        settings=BlueskySettings(),
        languages=("en",),
        keywords=["McDonalds"],
    )

    unrelated = _make_commit_event(text="Grabbing lunch today", langs=["en"], seq=300)
    partial = _make_commit_event(text="Check out McDonaldsFoodBlog!", langs=["en"], seq=301)
    matched = _make_commit_event(text="Just got fries at mcdonalds!", langs=["en"], seq=302)
    hashtag = _make_commit_event(text="Loving #McDonalds coffee", langs=["en"], seq=303)

    assert stream.extract_post(unrelated) is None
    assert stream.extract_post(partial) is None
    assert stream.posts_scanned == 2

    post1 = stream.extract_post(matched)
    assert post1 is not None
    assert "mcdonalds" in post1.text.lower()

    post2 = stream.extract_post(hashtag)
    assert post2 is not None
    assert stream.posts_scanned == 4
