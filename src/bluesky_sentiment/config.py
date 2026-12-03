"""Configuration loading for Bluesky API and Jetstream WebSocket clients."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_PUBLIC_API_URL = "https://public.api.bsky.app"
DEFAULT_PDS_URL = "https://bsky.social"
DEFAULT_JETSTREAM_BASE_URI = "wss://jetstream.us-east.bsky.network/xrpc"
DEFAULT_POST_COLLECTION = "app.bsky.feed.post"


@dataclass(frozen=True, slots=True)
class BlueskySettings:
    """Runtime settings for Bluesky API and WebSocket stream connections."""

    handle: str | None = None
    app_password: str | None = None
    public_api_url: str = DEFAULT_PUBLIC_API_URL
    pds_url: str = DEFAULT_PDS_URL
    jetstream_base_uri: str = DEFAULT_JETSTREAM_BASE_URI
    languages: tuple[str, ...] = ()

    @property
    def has_credentials(self) -> bool:
        """Return True when both handle and app password are configured."""
        return bool(self.handle and self.app_password)


def _parse_languages(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(lang.strip().lower() for lang in raw.split(",") if lang.strip())


def load_settings(env_file: str | None = None) -> BlueskySettings:
    """Load settings from environment variables (and optional .env file)."""
    load_dotenv(dotenv_path=env_file)

    handle = os.getenv("BSKY_HANDLE") or None
    app_password = os.getenv("BSKY_APP_PASSWORD") or None
    public_api_url = os.getenv("BSKY_PUBLIC_API_URL") or DEFAULT_PUBLIC_API_URL
    pds_url = os.getenv("BSKY_PDS_URL") or DEFAULT_PDS_URL
    jetstream_base_uri = os.getenv("JETSTREAM_BASE_URI") or DEFAULT_JETSTREAM_BASE_URI
    languages = _parse_languages(os.getenv("JETSTREAM_LANGUAGES"))

    return BlueskySettings(
        handle=handle.strip() if handle else None,
        app_password=app_password.strip() if app_password else None,
        public_api_url=public_api_url.rstrip("/"),
        pds_url=pds_url.rstrip("/"),
        jetstream_base_uri=jetstream_base_uri.rstrip("/"),
        languages=languages,
    )
