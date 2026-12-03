"""Normalized post models shared between the WebSocket stream and Bluesky API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from atproto import models


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute or dict key uniformly across SDK models and raw dicts."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass(frozen=True, slots=True)
class BlueskyPost:
    """Normalized Bluesky post ready for downstream ingestion or sentiment inference."""

    uri: str
    cid: str | None
    did: str
    text: str
    created_at: str | None = None
    langs: tuple[str, ...] = ()
    reply_parent_uri: str | None = None
    reply_root_uri: str | None = None
    author_handle: str | None = None
    seq: int | None = None
    source: Literal["jetstream", "api"] = "jetstream"


def _extract_reply_uris(record: Any) -> tuple[str | None, str | None]:
    reply = _get_field(record, "reply")
    if reply is None:
        return None, None
    parent = _get_field(reply, "parent")
    root = _get_field(reply, "root")
    return _get_field(parent, "uri"), _get_field(root, "uri")


def _extract_langs(record: Any) -> tuple[str, ...]:
    raw_langs = _get_field(record, "langs")
    if not raw_langs:
        return ()
    return tuple(str(lang).lower() for lang in raw_langs if lang)


def post_from_jetstream_commit(
    event: models.NetworkBskyJetstreamSubscribeEvents.Commit,
) -> BlueskyPost | None:
    """Convert a Jetstream commit event into a BlueskyPost, or None if not a text post creation."""
    if event.operation != "create" or event.collection != "app.bsky.feed.post":
        return None

    record = event.record
    raw_text = _get_field(record, "text")
    if not isinstance(raw_text, str):
        return None

    text = raw_text.strip()
    if not text:
        return None

    parent_uri, root_uri = _extract_reply_uris(record)
    uri = f"at://{event.did}/{event.collection}/{event.rkey}"

    return BlueskyPost(
        uri=uri,
        cid=event.cid,
        did=event.did,
        text=text,
        created_at=_get_field(record, "created_at") or _get_field(record, "createdAt"),
        langs=_extract_langs(record),
        reply_parent_uri=parent_uri,
        reply_root_uri=root_uri,
        seq=event.seq,
        source="jetstream",
    )


def post_from_post_view(post_view: models.AppBskyFeedDefs.PostView) -> BlueskyPost | None:
    """Convert an ATProto API PostView into a BlueskyPost, or None if it has no text."""
    record = post_view.record
    raw_text = _get_field(record, "text")
    if not isinstance(raw_text, str):
        return None

    text = raw_text.strip()
    if not text:
        return None

    parent_uri, root_uri = _extract_reply_uris(record)
    author = post_view.author

    return BlueskyPost(
        uri=post_view.uri,
        cid=post_view.cid,
        did=author.did,
        text=text,
        created_at=_get_field(record, "created_at") or _get_field(record, "createdAt"),
        langs=_extract_langs(record),
        reply_parent_uri=parent_uri,
        reply_root_uri=root_uri,
        author_handle=getattr(author, "handle", None),
        source="api",
    )
