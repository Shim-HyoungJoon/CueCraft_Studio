"""Standalone deployment entrypoint for the SoundForge Global Preference Hub server.

Usage (Local / LAN / VPS / Docker):
    python deploy/hub_server.py --host 0.0.0.0 --port 8300 --db /data/soundforge_hub.sqlite
    # Or with uvicorn directly:
    uvicorn deploy.hub_server:app --host 0.0.0.0 --port 8300
"""

from __future__ import annotations

import os
from pathlib import Path

from soundforge.hub.server import create_hub_app, main

_DEFAULT_DB = Path(
    os.environ.get("SOUNDFORGE_HUB_DB", str(Path.home() / ".soundforge" / "hub.sqlite"))
)
_MIN_CONTRIBUTORS = int(os.environ.get("SOUNDFORGE_HUB_MIN_CONTRIBUTORS", "5"))

app = create_hub_app(
    _DEFAULT_DB,
    min_unique_contributors=_MIN_CONTRIBUTORS,
    auto_rebuild_on_ingest=True,
)

if __name__ == "__main__":
    main()
