"""Standalone launcher for classifying live Bluesky posts or single texts."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bluesky_sentiment.__main__ import main

if __name__ == "__main__":
    main()
