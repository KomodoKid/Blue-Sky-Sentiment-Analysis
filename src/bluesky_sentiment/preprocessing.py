"""Shared text preprocessing for training and live Bluesky post inference."""

from __future__ import annotations

import re

_URL_RE = re.compile(r"https?://\S+")
_MENTION_RE = re.compile(r"@[\w.-]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_post_text(text: str) -> str:
    """Normalize URLs, user mentions, and whitespace consistently across train and serve."""
    normalized = _URL_RE.sub("<url>", text)
    normalized = _MENTION_RE.sub("@user", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()
