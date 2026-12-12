"""Pairwise Bradley-Terry preference learner, reference anchor scorer, MMR reranker & DPO export."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from soundforge.core.embeddings import (
    ACOUSTIC_MODEL_KEY,
    CLAP_MODEL_KEY,
    EmbeddingResult,
    b64_to_vector,
    blob_to_vector,
    l2_normalize,
    vector_to_blob,
)
from soundforge.core.models import CandidateRankingBreakdown, PreferenceModelRecord, QAReport
from soundforge.core.storage import StateStore
from soundforge.core.sync import load_cached_global_priors


def _sigmoid(x: float) -> float:
    x_clamped = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def fit_bradley_terry_weights(
    diffs: np.ndarray,
    sample_weights: np.ndarray,
    *,
    l2_reg: float | None = None,
) -> tuple[np.ndarray, float | None]:
    """Fit L2-regularized Bradley-Terry logistic preference weights using SciPy L-BFGS-B.

    Args:
        diffs: shape (N, D) array of (x_winner - x_loser) embedding differences.
        sample_weights: shape (N,) positive pair confidence weights.
        l2_reg: optional explicit L2 penalty (defaults higher for small N to avoid overfitting).

    Returns:
        (weights float32[D], leave-one-out / K-fold CV accuracy or None for very small N)
    """
    n, d = diffs.shape
    if n == 0 or d == 0:
        return np.zeros(d, dtype=np.float32), None

    w_arr = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
    x_mat = np.asarray(diffs, dtype=np.float64)

    # Small-sample safety: use weighted prototype direction for N < 4
    if n < 4:
        proto = np.sum(x_mat * w_arr[:, None], axis=0)
        return l2_normalize(proto) * 1.5, None

    eff_reg = float(l2_reg) if l2_reg is not None else (5.0 if n < 20 else 1.5)

    def _fit_subset(sub_x: np.ndarray, sub_w: np.ndarray) -> np.ndarray:
        def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            margins = sub_x @ theta
            # Numerically stable log(1 + exp(-m))
            losses = np.logaddexp(0.0, -margins)
            total_loss = float(np.sum(sub_w * losses)) + 0.5 * eff_reg * float(np.dot(theta, theta))
            probs_neg = 1.0 / (1.0 + np.exp(np.clip(margins, -30.0, 30.0)))
            grad = -(sub_x.T @ (sub_w * probs_neg)) + eff_reg * theta
            return total_loss, grad

        res = minimize(
            _loss_and_grad,
            x0=np.zeros(d, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 120},
        )
        return res.x

    weights = _fit_subset(x_mat, w_arr)

    # Compute fast K-fold (up to 5-fold) cross-validation accuracy
    cv_acc: float | None = None
    if n >= 5:
        k_folds = min(5, n)
        correct = 0
        total = 0
        indices = np.arange(n)
        for fold in range(k_folds):
            val_mask = (indices % k_folds) == fold
            train_mask = ~val_mask
            if not np.any(val_mask) or not np.any(train_mask):
                continue
            fold_w = _fit_subset(x_mat[train_mask], w_arr[train_mask])
            preds = x_mat[val_mask] @ fold_w
            correct += int(np.sum(preds > 0.0))
            total += int(preds.size)
        if total > 0:
            cv_acc = round(correct / float(total), 4)

    return weights.astype(np.float32), cv_acc


def train_and_store_preference_models(
    store: StateStore,
    *,
    modality: str = "sfx",
    sound_category: str | None = None,
) -> list[PreferenceModelRecord]:
    """Train and persist Bradley-Terry models for each available embedding space in SQLite."""
    pairs = store.list_preference_pairs(active_only=True, modality=modality, limit=500)
    if not pairs:
        return []

    trained_records: list[PreferenceModelRecord] = []
    scopes: list[tuple[str, list[Any]]] = [(f"{modality}:global", pairs)]
    if sound_category and sound_category != "general":
        cat_pairs = [p for p in pairs if p.sound_category == sound_category]
        if len(cat_pairs) >= 4:
            scopes.append((f"{modality}:{sound_category}", cat_pairs))

    for scope_key, scope_pairs in scopes:
        # Prefer CLAP 512D if enough pairs have CLAP embeddings; otherwise use 32D acoustic
        chosen_model: str | None = None
        diffs_list: list[np.ndarray] = []
        weights_list: list[float] = []

        for model_key in (CLAP_MODEL_KEY, ACOUSTIC_MODEL_KEY):
            cur_diffs: list[np.ndarray] = []
            cur_w: list[float] = []
            for idx, pair in enumerate(scope_pairs):
                w_emb = store.get_audio_embedding(pair.winner_version_id, model_key)
                l_emb = store.get_audio_embedding(pair.loser_version_id, model_key)
                if w_emb is None or l_emb is None:
                    continue
                w_vec = blob_to_vector(w_emb[1], w_emb[0].dim)
                l_vec = blob_to_vector(l_emb[1], l_emb[0].dim)
                if w_vec.shape != l_vec.shape:
                    continue
                recency = 1.0 if idx < 30 else (0.5 ** ((idx - 30) / 30.0))
                cur_diffs.append(w_vec - l_vec)
                cur_w.append(float(pair.weight) * recency)
            if cur_diffs:
                chosen_model = model_key
                diffs_list = cur_diffs
                weights_list = cur_w
                break

        if chosen_model is None or not diffs_list:
            continue

        diff_mat = np.stack(diffs_list, axis=0)
        w_vec_out, cv_acc = fit_bradley_terry_weights(
            diff_mat, np.asarray(weights_list, dtype=np.float64)
        )
        rec = store.upsert_preference_model(
            scope_key=scope_key,
            embedding_model=chosen_model,
            dim=int(w_vec_out.size),
            weights_blob=vector_to_blob(w_vec_out),
            pair_count=len(diffs_list),
            cv_accuracy=cv_acc,
        )
        trained_records.append(rec)

    return trained_records


@dataclass
class RankableCandidate:
    """In-memory candidate with QA report and extracted texture embedding for MMR selection."""

    index: int
    qa: QAReport
    embeddings: dict[str, EmbeddingResult]
    payload: Any = None


def _qa_safety_score(qa: QAReport) -> float:
    if qa.verdict == "blocked" or qa.is_all_silent or not qa.decode_verified:
        return 0.0
    score = 1.0 if qa.verdict == "pass" else 0.72
    if qa.clipping_suspected or qa.inherited_clipping_warning:
        score -= 0.35
    if qa.true_peak_dbtp is not None and qa.true_peak_dbtp > 0.0:
        score -= 0.18
    if qa.crest_factor_db is not None and qa.crest_factor_db < 4.5:
        score -= 0.12
    if qa.leading_silence_candidate_ms is not None and qa.leading_silence_candidate_ms > 50.0:
        score -= 0.08
    return max(0.05, min(1.0, score))


def _load_global_ranker_vectors(
    *,
    embedding_model: str,
    dim: int,
    style_bucket_key: str | None = None,
    home_dir: Path | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load optional global quality vector and style-bucket taste vector from cached Hub priors."""
    priors = load_cached_global_priors(home_dir)
    if not priors:
        return None, None

    quality_vec: np.ndarray | None = None
    q_map = priors.get("quality_weights") or {}
    if isinstance(q_map, dict) and embedding_model in q_map:
        try:
            quality_vec = b64_to_vector(str(q_map[embedding_model]), dim=dim)
        except Exception:
            quality_vec = None

    style_vec: np.ndarray | None = None
    if style_bucket_key:
        bucket = (priors.get("style_buckets") or {}).get(style_bucket_key) or {}
        s_map = bucket.get("taste_weights") or {}
        if isinstance(s_map, dict) and embedding_model in s_map:
            try:
                style_vec = b64_to_vector(str(s_map[embedding_model]), dim=dim)
            except Exception:
                style_vec = None

    return quality_vec, style_vec


def rank_candidates_with_mmr(
    candidates: list[RankableCandidate],
    *,
    top_k: int,
    store: StateStore,
    modality: str = "sfx",
    sound_category: str = "general",
    style_bucket_key: str | None = None,
    mmr_gamma: float = 0.78,
    home_dir: Path | None = None,
) -> tuple[list[RankableCandidate], list[CandidateRankingBreakdown]]:
    """Score candidates with QA + Global Quality + Blended Taste + Anchors and select via MMR."""
    if not candidates:
        return [], []
    eff_k = max(1, min(int(top_k), len(candidates)))

    # Choose common embedding model shared by candidates (prefer CLAP 512D if all have it)
    if all(CLAP_MODEL_KEY in c.embeddings for c in candidates):
        emb_model = CLAP_MODEL_KEY
    else:
        emb_model = ACOUSTIC_MODEL_KEY

    sample_emb = next(
        (c.embeddings[emb_model] for c in candidates if emb_model in c.embeddings), None
    )
    dim = sample_emb.dim if sample_emb is not None else 32

    # 1. Load local trained preference model (category -> global hierarchical backoff)
    local_w: np.ndarray | None = None
    local_n = 0
    for scope_key in (f"{modality}:{sound_category}", f"{modality}:global"):
        row = store.get_preference_model(scope_key)
        if row is not None and row[0].embedding_model == emb_model and row[0].dim == dim:
            # Guard against noisy low-accuracy models when CV was measured
            if row[0].cv_accuracy is None or row[0].cv_accuracy >= 0.52:
                local_w = blob_to_vector(row[1], dim)
                local_n = row[0].pair_count
                break

    # 2. Load cached Global Prior quality & style vectors + hierarchical Bayesian blending
    global_q_w, global_style_w = _load_global_ranker_vectors(
        embedding_model=emb_model,
        dim=dim,
        style_bucket_key=style_bucket_key,
        home_dir=home_dir,
    )

    taste_w: np.ndarray | None = None
    if local_w is not None and global_style_w is not None:
        beta = local_n / float(local_n + 12.0)
        taste_w = ((1.0 - beta) * global_style_w + beta * local_w).astype(np.float32)
    elif local_w is not None:
        taste_w = local_w
    elif global_style_w is not None:
        taste_w = global_style_w

    # 3. Load Reference Anchor centroid for (modality, category) -> fallback (modality)
    anchors = store.list_reference_anchors(modality=modality, sound_category=sound_category)
    if not anchors:
        anchors = store.list_reference_anchors(modality=modality)
    anchor_vecs: list[np.ndarray] = []
    for anc in anchors:
        row = store.get_audio_embedding(anc.version_id, emb_model)
        if row is not None and row[0].dim == dim:
            anchor_vecs.append(blob_to_vector(row[1], dim))
    anchor_centroid = (
        l2_normalize(np.mean(np.stack(anchor_vecs, axis=0), axis=0)) if anchor_vecs else None
    )

    # 4. Score every candidate transparently
    scored_meta: dict[int, dict[str, Any]] = {}
    vectors: dict[int, np.ndarray] = {}

    for cand in candidates:
        emb = cand.embeddings.get(emb_model)
        vec = emb.vector if emb is not None else np.zeros(dim, dtype=np.float32)
        vectors[cand.index] = vec

        qa_s = _qa_safety_score(cand.qa)
        qual_s = _sigmoid(float(np.dot(global_q_w, vec))) if global_q_w is not None else None
        taste_s = _sigmoid(float(np.dot(taste_w, vec))) if taste_w is not None else None
        align_s = (
            max(0.0, min(1.0, (float(emb.text_alignment) + 1.0) * 0.5))
            if (emb is not None and emb.text_alignment is not None)
            else None
        )
        anc_s = (
            max(0.0, min(1.0, (float(np.dot(anchor_centroid, vec)) + 1.0) * 0.5))
            if anchor_centroid is not None
            else None
        )

        # Weighted average across active scoring components (blocked audio always gets 0.0)
        if qa_s <= 0.0:
            total = 0.0
        else:
            weighted_sum = 0.30 * qa_s
            weight_denom = 0.30
            if qual_s is not None:
                weighted_sum += 0.15 * qual_s
                weight_denom += 0.15
            if align_s is not None:
                weighted_sum += 0.15 * align_s
                weight_denom += 0.15
            if taste_s is not None:
                weighted_sum += 0.25 * taste_s
                weight_denom += 0.25
            if anc_s is not None:
                weighted_sum += 0.25 * anc_s
                weight_denom += 0.25
            total = weighted_sum / weight_denom

        reasons: list[str] = [f"QA={qa_s:.2f}"]
        if taste_s is not None:
            reasons.append(f"취향={taste_s:.2f}")
        if anc_s is not None:
            reasons.append(f"앵커={anc_s:.2f}")
        if align_s is not None:
            reasons.append(f"프롬프트일치={align_s:.2f}")
        if qual_s is not None:
            reasons.append(f"글로벌퀄리티={qual_s:.2f}")

        scored_meta[cand.index] = {
            "total": round(total, 4),
            "qa": round(qa_s, 4),
            "quality": round(qual_s, 4) if qual_s is not None else None,
            "taste": round(taste_s, 4) if taste_s is not None else None,
            "anchor": round(anc_s, 4) if anc_s is not None else None,
            "align": round(align_s, 4) if align_s is not None else None,
            "reason": ", ".join(reasons),
        }

    # 5. Maximal Marginal Relevance (MMR) selection for quality + diversity
    remaining = list(candidates)
    selected: list[RankableCandidate] = []
    selected_vecs: list[np.ndarray] = []

    while remaining and len(selected) < eff_k:
        best_cand = None
        best_mmr = -1e9
        for cand in remaining:
            rel = float(scored_meta[cand.index]["total"])
            if not selected_vecs:
                mmr_val = rel
            else:
                v = vectors[cand.index]
                max_sim = max(float(np.dot(v, sv)) for sv in selected_vecs)
                mmr_val = mmr_gamma * rel - (1.0 - mmr_gamma) * max(0.0, max_sim)
            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_cand = cand
        assert best_cand is not None
        selected.append(best_cand)
        selected_vecs.append(vectors[best_cand.index])
        remaining.remove(best_cand)

    selected_rank = {c.index: rank_idx + 1 for rank_idx, c in enumerate(selected)}
    breakdowns: list[CandidateRankingBreakdown] = []
    for cand in sorted(
        candidates,
        key=lambda c: (selected_rank.get(c.index, 9999), -scored_meta[c.index]["total"]),
    ):
        m = scored_meta[cand.index]
        breakdowns.append(
            CandidateRankingBreakdown(
                index=cand.index,
                selected=cand.index in selected_rank,
                rank=selected_rank.get(cand.index),
                total_score=m["total"],
                qa_score=m["qa"],
                quality_score=m["quality"],
                taste_score=m["taste"],
                anchor_score=m["anchor"],
                text_alignment=m["align"],
                embedding_model=emb_model,
                reason=m["reason"],
            )
        )

    return selected, breakdowns


def export_dpo_preference_dataset(
    store: StateStore,
    agent_dir: Path,
    *,
    out_path: Path | None = None,
    modality: str | None = None,
    include_implicit: bool = True,
) -> dict[str, Any]:
    """Export active pairwise preference records into Step 4 DPO/LoRA-ready JSONL format."""
    pairs = store.list_preference_pairs(active_only=True, modality=modality, limit=10000)
    lines: list[str] = []
    exported_count = 0

    for pair in pairs:
        if not include_implicit and pair.source == "implicit_sibling":
            continue
        try:
            w_ver = store.get_version(pair.winner_version_id)
            l_ver = store.get_version(pair.loser_version_id)
        except KeyError:
            continue

        row = {
            "pair_id": pair.id,
            "modality": pair.modality,
            "sound_category": pair.sound_category,
            "prompt": w_ver.prompt or l_ver.prompt or "",
            "chosen_version_id": w_ver.id,
            "rejected_version_id": l_ver.id,
            "chosen_rel_path": f".sound-agent/{w_ver.rel_path}",
            "rejected_rel_path": f".sound-agent/{l_ver.rel_path}",
            "chosen_abs_path": str((agent_dir / w_ver.rel_path).resolve()),
            "rejected_abs_path": str((agent_dir / l_ver.rel_path).resolve()),
            "source": pair.source,
            "weight": pair.weight,
            "chosen_tags": pair.winner_tags,
            "rejected_tags": pair.loser_tags,
            "qa_diff": pair.qa_diff,
            "provider_id": w_ver.provider_id,
            "model_id": w_ver.model_id,
            "created_at": pair.created_at,
        }
        lines.append(json.dumps(row, ensure_ascii=False))
        exported_count += 1

    jsonl_content = "\n".join(lines) + ("\n" if lines else "")
    written_path: str | None = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(jsonl_content, encoding="utf-8")
        written_path = str(out_path.resolve())

    return {
        "format": "dpo_jsonl",
        "exported_pairs": exported_count,
        "out_path": written_path,
        "jsonl_preview": lines[:3],
        "content": jsonl_content if out_path is None else None,
    }
