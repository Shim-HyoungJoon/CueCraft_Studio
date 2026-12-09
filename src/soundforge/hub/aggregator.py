"""Collective intelligence aggregator with anti-poisoning caps & style-bucket separation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

import numpy as np

from soundforge.core.embeddings import b64_to_vector, vector_to_b64
from soundforge.core.models import utc_now_iso
from soundforge.core.preferences import FEEDBACK_TAGS
from soundforge.core.ranker import fit_bradley_terry_weights
from soundforge.hub.storage import HubStore


def build_global_priors_snapshot(
    store: HubStore,
    *,
    min_unique_contributors: int = 5,
    per_user_cap: int = 20,
    min_holdout_accuracy: float = 0.55,
) -> tuple[str, str, dict[str, Any]]:
    """Aggregate anonymized hub telemetry into Universal Quality + Style-Bucket Global Priors.

    Anti-poisoning safeguards:
    - Caps per-contributor event count per bucket (`per_user_cap`).
    - Requires at least `min_unique_contributors` distinct install hashes before promoting a rule
      or style vector to the global snapshot.
    - Gates learned Bradley-Terry embedding vectors on cross-validation accuracy.
    """
    all_events = store.list_events(limit=25000)
    invalidated_pairs = store.list_invalidated_pair_ids()
    stats = store.get_stats()

    # 1. Track tag consensus per (modality, genre_key, tag_id) with per-user caps
    tag_contributors: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    tag_counts: dict[tuple[str, str, str], int] = defaultdict(int)
    user_tag_bucket_cnt: dict[tuple[str, str, str, str], int] = defaultdict(int)

    # 2. Track engine approval/rejection counts per (style_bucket, modality, provider)
    eng_counts: dict[tuple[str, str, str], dict[str, float]] = defaultdict(
        lambda: {"approved": 0.0, "rejected": 0.0}
    )
    eng_contributors: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    # 3. Collect embedding difference pairs for:
    #    (a) Universal Quality Scorer (all modalities/styles, higher weight on artifact/explicit)
    #    (b) Style-Bucket Taste Scorers (conditioned on style_bucket_key)
    quality_diffs: dict[str, list[tuple[np.ndarray, float, str]]] = defaultdict(list)
    style_diffs: dict[tuple[str, str], list[tuple[np.ndarray, float, str]]] = defaultdict(list)
    user_pair_cap_tracker: dict[tuple[str, str], int] = defaultdict(int)

    for ev in all_events:
        install = ev["install_hash"]
        ev_type = ev["event_type"]
        payload = ev["payload"]
        modality = ev["modality"] or "sfx"
        genre = (ev["genre"] or "").strip().lower()
        bucket = (ev["style_bucket_key"] or "").strip().lower()

        if ev_type == "review_signal":
            status = str(payload.get("status") or "")
            prov = str(payload.get("provider_id") or "")
            if prov and status in ("approved", "rejected"):
                eb_key = (bucket or "global", modality, prov)
                if len(eng_contributors[eb_key]) < 10000:
                    eng_counts[eb_key][status] += 1.0
                    eng_contributors[eb_key].add(install)

            for tid in payload.get("tags") or []:
                if tid not in FEEDBACK_TAGS:
                    continue
                # Track both genre-scoped and global modality tag signals
                for g_scope in {genre, ""} if genre else {""}:
                    u_key = (install, modality, g_scope, tid)
                    if user_tag_bucket_cnt[u_key] >= per_user_cap:
                        continue
                    user_tag_bucket_cnt[u_key] += 1
                    t_key = (modality, g_scope, tid)
                    tag_contributors[t_key].add(install)
                    tag_counts[t_key] += 1

        elif ev_type == "preference_pair":
            pair_id = str(payload.get("pair_id") or "")
            if pair_id and pair_id in invalidated_pairs:
                continue

            u_pair_key = (install, bucket or "global")
            if user_pair_cap_tracker[u_pair_key] >= per_user_cap:
                continue
            user_pair_cap_tracker[u_pair_key] += 1

            # Also count explicit loser tags from pairs
            for tid in payload.get("loser_tags") or []:
                if tid in FEEDBACK_TAGS:
                    for g_scope in {genre, ""} if genre else {""}:
                        t_key = (modality, g_scope, tid)
                        tag_contributors[t_key].add(install)
                        tag_counts[t_key] += 1

            emb_model = payload.get("embedding_model")
            emb_dim = payload.get("embedding_dim")
            w_b64 = payload.get("winner_embedding_b64")
            l_b64 = payload.get("loser_embedding_b64")
            if emb_model and emb_dim and w_b64 and l_b64:
                try:
                    w_vec = b64_to_vector(str(w_b64), dim=int(emb_dim))
                    l_vec = b64_to_vector(str(l_b64), dim=int(emb_dim))
                    diff = w_vec - l_vec
                except Exception:
                    continue
                base_w = float(payload.get("weight", 1.0))
                loser_tags = set(payload.get("loser_tags") or [])
                # Boost universal quality pairs when explicit quality failure occurred
                q_w = base_w * (1.5 if "artifact_noisy" in loser_tags else 1.0)
                quality_diffs[str(emb_model)].append((diff, q_w, install))
                if bucket:
                    style_diffs[(bucket, str(emb_model))].append((diff, base_w, install))

    # 4. Promote consensus prompt/recipe rules meeting unique-contributor threshold
    promoted_rules: list[dict[str, Any]] = []
    for (modality, g_scope, tid), contributors in sorted(
        tag_contributors.items(), key=lambda kv: -len(kv[1])
    ):
        n_users = len(contributors)
        if n_users < min_unique_contributors:
            continue
        spec = FEEDBACK_TAGS[tid]
        count = tag_counts[(modality, g_scope, tid)]
        conf = round(min(0.95, 0.55 + (n_users / (n_users + 6.0)) * 0.40), 3)
        scope = "bgm" if modality == "bgm" else "sfx"
        genre_label = f" [{g_scope}]" if g_scope else ""

        if spec.positive_cue:
            promoted_rules.append(
                {
                    "rule_id": f"{modality}_{g_scope or 'all'}_pos_{tid}",
                    "scope": scope,
                    "genre": g_scope,
                    "kind": "positive_cue",
                    "value": spec.positive_cue,
                    "evidence_count": count,
                    "unique_contributors": n_users,
                    "confidence": conf,
                    "source_summary": (
                        f"글로벌{genre_label} {n_users}명({count}건) 합의: '{spec.label_ko}' 개선"
                    ),
                }
            )
        if spec.negative_cue:
            promoted_rules.append(
                {
                    "rule_id": f"{modality}_{g_scope or 'all'}_neg_{tid}",
                    "scope": scope,
                    "genre": g_scope,
                    "kind": "negative_cue",
                    "value": spec.negative_cue,
                    "evidence_count": count,
                    "unique_contributors": n_users,
                    "confidence": conf,
                    "source_summary": (
                        f"글로벌{genre_label} {n_users}명({count}건) 배제 합의: '{spec.label_ko}'"
                    ),
                }
            )

    # 5. Fit Universal Quality embedding scorers (gated by contributor count & CV accuracy)
    quality_weights: dict[str, str] = {}
    quality_meta: dict[str, dict[str, Any]] = {}
    for emb_model, items in quality_diffs.items():
        uniq_users = {it[2] for it in items}
        if len(uniq_users) < min_unique_contributors:
            continue
        diffs_mat = np.stack([it[0] for it in items], axis=0)
        w_arr = np.asarray([it[1] for it in items], dtype=np.float64)
        weights, cv_acc = fit_bradley_terry_weights(diffs_mat, w_arr)
        if cv_acc is not None and cv_acc < min_holdout_accuracy:
            continue
        quality_weights[emb_model] = vector_to_b64(weights)
        quality_meta[emb_model] = {
            "pair_count": len(items),
            "unique_contributors": len(uniq_users),
            "cv_accuracy": cv_acc,
        }

    # 6. Fit Style-Bucket Taste embedding scorers & engine win-rate summaries
    style_buckets: dict[str, dict[str, Any]] = {}
    for (bucket, emb_model), items in style_diffs.items():
        uniq_users = {it[2] for it in items}
        if len(uniq_users) < min_unique_contributors:
            continue
        diffs_mat = np.stack([it[0] for it in items], axis=0)
        w_arr = np.asarray([it[1] for it in items], dtype=np.float64)
        weights, cv_acc = fit_bradley_terry_weights(diffs_mat, w_arr)
        if cv_acc is not None and cv_acc < min_holdout_accuracy:
            continue
        b_entry = style_buckets.setdefault(
            bucket, {"taste_weights": {}, "engine_stats": {}, "instrument_weights": {}}
        )
        b_entry["taste_weights"][emb_model] = vector_to_b64(weights)

    for (bucket, modality, prov), counts in eng_counts.items():
        if len(eng_contributors[(bucket, modality, prov)]) < min_unique_contributors:
            continue
        b_entry = style_buckets.setdefault(
            bucket, {"taste_weights": {}, "engine_stats": {}, "instrument_weights": {}}
        )
        app_c = counts["approved"]
        rej_c = counts["rejected"]
        win_rate = round((app_c + 2.0) / (app_c + rej_c + 4.0), 4)
        b_entry["engine_stats"].setdefault(modality, {})[prov] = {
            "approved": int(app_c),
            "rejected": int(rej_c),
            "win_rate": win_rate,
            "unique_contributors": len(eng_contributors[(bucket, modality, prov)]),
        }

    now = utc_now_iso()
    body_for_hash = {
        "rules": promoted_rules,
        "quality_weights": quality_weights,
        "style_buckets": style_buckets,
    }
    digest = hashlib.sha256(
        json.dumps(body_for_hash, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]
    version = f"snap_{digest}"
    etag = f'"{digest}"'

    snapshot = {
        "schema_version": 1,
        "snapshot_version": version,
        "generated_at": now,
        "total_contributors": stats["total_contributors"],
        "total_events": stats["total_events"],
        "rules": promoted_rules,
        "quality_weights": quality_weights,
        "quality_meta": quality_meta,
        "style_buckets": style_buckets,
    }
    store.save_snapshot(
        version=version,
        etag=etag,
        payload=snapshot,
        total_contributors=stats["total_contributors"],
        total_events=stats["total_events"],
    )
    return version, etag, snapshot
