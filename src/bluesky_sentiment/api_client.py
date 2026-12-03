"""Async Bluesky API client supporting both public read access and authenticated sessions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from atproto import AsyncClient, models

from bluesky_sentiment.config import BlueskySettings, load_settings
from bluesky_sentiment.models import BlueskyPost, post_from_post_view


@dataclass(frozen=True, slots=True)
class PostPage:
    """A page of normalized posts returned by a paginated Bluesky API endpoint."""

    posts: list[BlueskyPost]
    cursor: str | None = None


class BlueskyAPIClient:
    """Wrapper around atproto.AsyncClient for fetching and hydrating Bluesky posts."""

    def __init__(
        self,
        settings: BlueskySettings | None = None,
        client: AsyncClient | None = None,
    ) -> None:
        self._settings = settings or load_settings()
        self._client = client
        self._authenticated = False

    @property
    def is_authenticated(self) -> bool:
        """Return True if the client logged in with Bluesky credentials."""
        return self._authenticated

    async def connect(self) -> BlueskyAPIClient:
        """Initialize the underlying ATProto client and log in if credentials are configured."""
        if self._client is None:
            base_url = (
                self._settings.pds_url
                if self._settings.has_credentials
                else self._settings.public_api_url
            )
            self._client = AsyncClient(base_url=base_url)

        if self._settings.has_credentials and not self._authenticated:
            await self._client.login(
                login=self._settings.handle,
                password=self._settings.app_password,
            )
            self._authenticated = True

        return self

    async def __aenter__(self) -> BlueskyAPIClient:
        return await self.connect()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self._client = None
        self._authenticated = False

    def _require_client(self) -> AsyncClient:
        if self._client is None:
            raise RuntimeError("BlueskyAPIClient is not connected. Call `await client.connect()` or use `async with`.")
        return self._client

    async def get_profile(self, actor: str) -> models.AppBskyActorDefs.ProfileViewDetailed:
        """Fetch detailed profile information for a Bluesky handle or DID."""
        client = self._require_client()
        return await client.app.bsky.actor.get_profile({"actor": actor})

    async def get_author_feed(
        self,
        actor: str,
        limit: int = 25,
        cursor: str | None = None,
    ) -> PostPage:
        """Fetch recent posts from a given actor's feed."""
        client = self._require_client()
        params: models.AppBskyFeedGetAuthorFeed.ParamsDict = {
            "actor": actor,
            "limit": limit,
        }
        if cursor is not None:
            params["cursor"] = cursor

        response = await client.app.bsky.feed.get_author_feed(params)
        posts = [
            post
            for item in response.feed
            if (post := post_from_post_view(item.post)) is not None
        ]
        return PostPage(posts=posts, cursor=response.cursor)

    async def search_posts(
        self,
        query: str,
        limit: int = 25,
        lang: str | None = None,
        cursor: str | None = None,
    ) -> PostPage:
        """Search Bluesky posts matching a query string (requires BSKY_HANDLE & BSKY_APP_PASSWORD)."""
        if not self._authenticated:
            raise PermissionError(
                "search_posts requires authentication. Set BSKY_HANDLE and BSKY_APP_PASSWORD in .env."
            )

        client = self._require_client()
        params: models.AppBskyFeedSearchPosts.ParamsDict = {
            "q": query,
            "limit": limit,
        }
        if lang is not None:
            params["lang"] = lang
        if cursor is not None:
            params["cursor"] = cursor

        response = await client.app.bsky.feed.search_posts(params)
        posts = [
            post
            for post_view in response.posts
            if (post := post_from_post_view(post_view)) is not None
        ]
        return PostPage(posts=posts, cursor=response.cursor)

    async def get_posts(self, uris: Sequence[str]) -> list[BlueskyPost]:
        """Hydrate up to 25 AT URIs into normalized BlueskyPost objects."""
        uri_list = list(uris)
        if not uri_list:
            return []
        if len(uri_list) > 25:
            raise ValueError("Bluesky getPosts supports at most 25 URIs per request.")

        client = self._require_client()
        response = await client.app.bsky.feed.get_posts({"uris": uri_list})
        return [
            post
            for post_view in response.posts
            if (post := post_from_post_view(post_view)) is not None
        ]

    async def get_timeline(
        self,
        limit: int = 25,
        cursor: str | None = None,
    ) -> PostPage:
        """Fetch the authenticated user's home timeline (requires BSKY_HANDLE & BSKY_APP_PASSWORD)."""
        if not self._authenticated:
            raise PermissionError(
                "get_timeline requires authentication. Set BSKY_HANDLE and BSKY_APP_PASSWORD in .env."
            )

        client = self._require_client()
        params: models.AppBskyFeedGetTimeline.ParamsDict = {"limit": limit}
        if cursor is not None:
            params["cursor"] = cursor

        response = await client.app.bsky.feed.get_timeline(params)
        posts = [
            post
            for item in response.feed
            if (post := post_from_post_view(item.post)) is not None
        ]
        return PostPage(posts=posts, cursor=response.cursor)
