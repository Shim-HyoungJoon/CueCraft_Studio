"""FastAPI Global Preference Hub server (`soundforge-hub`).

Collects privacy-safe anonymized preference signals (tags, QA deltas, embeddings — never raw WAVs
or project secrets) and distributes ETag-cached Global Quality + Style-Bucket Prior snapshots.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from soundforge.hub.aggregator import build_global_priors_snapshot
from soundforge.hub.storage import HubStore

_MAX_EVENTS_PER_BATCH = 100
_MAX_PAYLOAD_BYTES = 16384


class HubEventItem(BaseModel):
    id: str | None = None
    event_type: Literal["preference_pair", "edit_habit", "pair_invalidation", "review_signal"]
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None


class IngestEventsRequest(BaseModel):
    install_hash: str = Field(..., min_length=8, max_length=128)
    events: list[HubEventItem] = Field(default_factory=list)


class HubRecommendRequest(BaseModel):
    style_bucket_key: str = ""
    genre: str = ""
    modality: Literal["sfx", "bgm", "ambience"] = "sfx"


def create_hub_app(
    db_path: Path,
    *,
    min_unique_contributors: int = 5,
    per_user_cap: int = 20,
    auto_rebuild_on_ingest: bool = False,
) -> FastAPI:
    """Create the SoundForge Global Preference Hub FastAPI app."""
    store = HubStore(db_path.resolve())
    store.initialize()

    hub_app = FastAPI(
        title="CueCraft Global Preference Hub",
        version="0.1.0",
        description="Collective game sound quality & style-bucket preference hub.",
    )

    @hub_app.get("/hub/v1/health")
    def health() -> dict[str, Any]:
        stats = store.get_stats()
        snap = store.get_latest_snapshot()
        return {
            "status": "ok",
            "snapshot_version": snap[0] if snap else None,
            "total_contributors": stats["total_contributors"],
            "total_events": stats["total_events"],
        }

    @hub_app.post("/hub/v1/events")
    def ingest_events(req: IngestEventsRequest) -> dict[str, Any]:
        if len(req.events) > _MAX_EVENTS_PER_BATCH:
            raise HTTPException(
                status_code=400,
                detail=f"Batch exceeds limit of {_MAX_EVENTS_PER_BATCH} events.",
            )
        # Reject suspiciously huge payloads (e.g. accidental raw audio uploads)
        cleaned: list[dict[str, Any]] = []
        for item in req.events:
            raw_len = len(str(item.payload))
            if raw_len > _MAX_PAYLOAD_BYTES:
                raise HTTPException(
                    status_code=400,
                    detail="Event payload exceeds 16KB limit; raw audio is not accepted here.",
                )
            cleaned.append(item.model_dump(mode="json"))

        res = store.ingest_events(install_hash=req.install_hash, events=cleaned)
        rebuilt_version: str | None = None
        if auto_rebuild_on_ingest and (res["accepted"] > 0 or res["invalidations"] > 0):
            rebuilt_version, _, _ = build_global_priors_snapshot(
                store,
                min_unique_contributors=min_unique_contributors,
                per_user_cap=per_user_cap,
            )
        return {**res, "rebuilt_snapshot_version": rebuilt_version}

    @hub_app.post("/hub/v1/rebuild")
    def rebuild_priors() -> dict[str, Any]:
        version, etag, snapshot = build_global_priors_snapshot(
            store,
            min_unique_contributors=min_unique_contributors,
            per_user_cap=per_user_cap,
        )
        return {
            "snapshot_version": version,
            "etag": etag,
            "rules_count": len(snapshot["rules"]),
            "quality_models": sorted(snapshot["quality_weights"].keys()),
            "style_buckets_count": len(snapshot["style_buckets"]),
            "total_contributors": snapshot["total_contributors"],
            "total_events": snapshot["total_events"],
        }

    @hub_app.get("/hub/v1/priors")
    def get_priors(
        response: Response,
        if_none_match: str | None = Header(default=None),
    ) -> Any:
        snap = store.get_latest_snapshot()
        if snap is None:
            version, etag, payload = build_global_priors_snapshot(
                store,
                min_unique_contributors=min_unique_contributors,
                per_user_cap=per_user_cap,
            )
        else:
            version, etag, payload = snap

        if if_none_match and if_none_match.strip() == etag:
            return Response(status_code=304, headers={"ETag": etag})

        response.headers["ETag"] = etag
        response.headers["X-SoundForge-Snapshot"] = version
        return payload

    @hub_app.post("/hub/v1/recommend")
    def hub_recommend(req: HubRecommendRequest) -> dict[str, Any]:
        snap = store.get_latest_snapshot()
        if snap is None:
            return {"snapshot_version": None, "rules": [], "style_bucket": {}}
        version, _, payload = snap
        genre_low = req.genre.strip().lower()
        matching_rules = [
            r
            for r in payload.get("rules", [])
            if (r.get("scope") == ("bgm" if req.modality == "bgm" else "sfx"))
            and (
                not r.get("genre")
                or not genre_low
                or r["genre"] in genre_low
                or genre_low in r["genre"]
            )
        ]
        bucket_data = (payload.get("style_buckets") or {}).get(
            req.style_bucket_key.strip().lower(), {}
        )
        return {
            "snapshot_version": version,
            "rules": matching_rules,
            "style_bucket": bucket_data,
        }

    return hub_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SoundForge Global Preference Hub server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (0.0.0.0 for LAN/Cloud).")
    parser.add_argument("--port", type=int, default=8300, help="HTTP port (default 8300).")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path.home() / ".soundforge" / "hub.sqlite",
        help="SQLite ledger path for Hub telemetry.",
    )
    parser.add_argument(
        "--min-contributors",
        type=int,
        default=5,
        help="Minimum distinct anonymous contributors before promoting rules to Global Priors.",
    )
    args = parser.parse_args()
    app = create_hub_app(
        args.db,
        min_unique_contributors=args.min_contributors,
        auto_rebuild_on_ingest=True,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
