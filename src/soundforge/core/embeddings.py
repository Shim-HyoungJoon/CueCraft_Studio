"""Dual audio texture embeddings: 32D zero-dependency CPU acoustic vector + worker 512D CLAP."""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from scipy import signal

from soundforge.core.qa import decode_audio_samples, probe_audio_metadata
from soundforge.synth.dsp_ops import measure_band_energies_db, measure_crest_factor_db

ACOUSTIC_MODEL_KEY = "acoustic_32d_v1"
ACOUSTIC_DIM = 32
CLAP_MODEL_KEY = "clap_htsat_512d"
CLAP_DIM = 512

_BAND_ORDER = ("sub", "low", "low_mid", "mid", "high_mid", "high")


@dataclass(frozen=True)
class EmbeddingResult:
    """Extracted L2-normalized audio texture embedding."""

    model_key: str
    dim: int
    vector: np.ndarray  # float32 1D L2-normalized array
    text_alignment: float | None = None


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-9:
        arr = arr / norm
    return arr.astype(np.float32)


def vector_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype="<f4").tobytes()


def blob_to_vector(blob: bytes, dim: int | None = None) -> np.ndarray:
    arr = np.frombuffer(blob, dtype="<f4").astype(np.float32)
    if dim is not None and arr.size != dim:
        raise ValueError(f"Expected embedding dim {dim}, got {arr.size}.")
    return arr.copy()


def vector_to_b64(vec: np.ndarray) -> str:
    return base64.b64encode(vector_to_blob(vec)).decode("ascii")


def b64_to_vector(encoded: str, dim: int | None = None) -> np.ndarray:
    return blob_to_vector(base64.b64decode(encoded.encode("ascii")), dim=dim)


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _compute_log_mel_summary(
    freqs: np.ndarray,
    power_mean: np.ndarray,
    sr: int,
    n_mels: int = 12,
) -> np.ndarray:
    """Compute a 12-band triangular mel filterbank log-energy summary using pure NumPy."""
    nyq = sr / 2.0
    mel_pts = np.linspace(_hz_to_mel(40.0), _hz_to_mel(min(nyq, 18000.0)), n_mels + 2)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mel_pts], dtype=np.float64)

    mel_energies = np.zeros(n_mels, dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        left_slope = (freqs - f_left) / max(1e-6, f_center - f_left)
        right_slope = (f_right - freqs) / max(1e-6, f_right - f_center)
        weights = np.maximum(0.0, np.minimum(left_slope, right_slope))
        e = float(np.sum(power_mean * weights))
        mel_energies[m] = math.log10(max(e, 1e-12))

    # Relative spectral shape (mean-centered & scaled) for gain-invariant texture matching
    centered = mel_energies - float(np.mean(mel_energies))
    return centered / 6.0


def extract_acoustic_32d_from_samples(samples: np.ndarray, sr: int) -> EmbeddingResult:
    """Extract a gain-invariant 32D acoustic texture vector using pure NumPy/SciPy."""
    arr = np.asarray(samples, dtype=np.float64)
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr.reshape(-1)
    n = mono.shape[0]
    if n < 32 or sr <= 0:
        return EmbeddingResult(
            model_key=ACOUSTIC_MODEL_KEY,
            dim=ACOUSTIC_DIM,
            vector=np.zeros(ACOUSTIC_DIM, dtype=np.float32),
        )

    # 1. 6-band relative energy distribution (6D)
    bands = measure_band_energies_db(mono, sr)
    b_vals = np.array([float(bands.get(k, -80.0)) for k in _BAND_ORDER], dtype=np.float64)
    b_rel = (b_vals - float(np.mean(b_vals))) / 30.0

    # 2. STFT frame-level spectral shape stats (8D)
    nperseg = min(1024, max(64, 2 ** int(math.floor(math.log2(n)))))
    noverlap = nperseg // 2
    freqs, _, zxx = signal.stft(mono, fs=sr, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(zxx) + 1e-12
    power = mag * mag
    nyq = max(1.0, sr / 2.0)

    mag_sum = np.sum(mag, axis=0) + 1e-12
    centroid = np.sum(freqs[:, None] * mag, axis=0) / mag_sum
    centroid_norm = centroid / nyq

    bw = np.sqrt(np.sum(((freqs[:, None] - centroid[None, :]) ** 2) * mag, axis=0) / mag_sum)
    bw_norm = bw / nyq

    cum_pow = np.cumsum(power, axis=0)
    tot_pow = np.maximum(cum_pow[-1:, :], 1e-12)
    rolloff_idx = np.argmax(cum_pow >= 0.85 * tot_pow, axis=0)
    rolloff_norm = freqs[rolloff_idx] / nyq

    geo_mean = np.exp(np.mean(np.log(power + 1e-12), axis=0))
    arith_mean = np.mean(power, axis=0) + 1e-12
    flatness = np.clip(geo_mean / arith_mean, 0.0, 1.0)

    spectral_stats = np.array(
        [
            float(np.mean(centroid_norm)),
            float(np.std(centroid_norm)),
            float(np.mean(rolloff_norm)),
            float(np.std(rolloff_norm)),
            float(np.mean(bw_norm)),
            float(np.std(bw_norm)),
            float(np.mean(flatness)),
            float(np.std(flatness)),
        ],
        dtype=np.float64,
    )

    # 3. Frame-level Zero-Crossing Rate mean & std (2D)
    hop = max(32, nperseg // 2)
    zcr_frames: list[float] = []
    for start in range(0, max(1, n - nperseg + 1), hop):
        seg = mono[start : start + nperseg]
        crossings = float(np.mean(seg[:-1] * seg[1:] < 0.0)) if seg.size > 1 else 0.0
        zcr_frames.append(crossings)
    zcr_arr = np.asarray(zcr_frames or [0.0], dtype=np.float64)
    zcr_stats = np.array([float(np.mean(zcr_arr)), float(np.std(zcr_arr))], dtype=np.float64)

    # 4. Temporal attack / punch / decay dynamics (4D)
    abs_m = np.abs(mono)
    peak = float(np.max(abs_m)) or 1e-9
    peak_idx = int(np.argmax(abs_m))
    attack_sec = peak_idx / float(sr)
    attack_feat = math.log1p(attack_sec * 20.0) / 3.0

    crest = measure_crest_factor_db(mono) or 0.0
    crest_feat = float(np.clip(crest / 24.0, 0.0, 1.5))

    q1 = max(1, n // 4)
    early_rms = float(np.sqrt(np.mean(mono[:q1] ** 2)))
    late_rms = float(np.sqrt(np.mean(mono[-q1:] ** 2)))
    env_slope = (late_rms - early_rms) / (early_rms + late_rms + 1e-9)
    tail_ratio = min(1.0, late_rms / peak)
    temporal_stats = np.array([attack_feat, crest_feat, env_slope, tail_ratio], dtype=np.float64)

    # 5. 12-band relative Log-Mel profile (12D)
    mel_summary = _compute_log_mel_summary(freqs, np.mean(power, axis=1), sr, n_mels=12)

    raw_vec = np.concatenate([b_rel, spectral_stats, zcr_stats, temporal_stats, mel_summary])
    assert raw_vec.shape == (ACOUSTIC_DIM,)
    return EmbeddingResult(
        model_key=ACOUSTIC_MODEL_KEY,
        dim=ACOUSTIC_DIM,
        vector=l2_normalize(raw_vec),
    )


def extract_acoustic_32d_from_file(file_path: Path) -> EmbeddingResult:
    """Decode audio file and compute its 32D CPU acoustic texture embedding."""
    probe = probe_audio_metadata(file_path)
    samples, sr = decode_audio_samples(file_path, probe)
    return extract_acoustic_32d_from_samples(samples, sr)


def worker_supports_clap_embedding(
    worker_url: str | None,
    *,
    http_client: httpx.Client | None = None,
    timeout_sec: float = 0.6,
) -> bool:
    """Fast single-probe check on worker `/health` for `embed_audio` CLAP capability."""
    if not worker_url or not worker_url.strip():
        return False
    url = f"{worker_url.strip().rstrip('/')}/health"
    try:
        if http_client is not None:
            resp = http_client.get(url, timeout=timeout_sec)
        else:
            with httpx.Client() as client:
                resp = client.get(url, timeout=timeout_sec)
        if resp.status_code != 200:
            return False
        caps = resp.json().get("capabilities") or []
        return "embed_audio" in caps
    except Exception:
        return False


def request_worker_clap_embedding(
    file_path: Path,
    *,
    worker_url: str,
    prompt: str | None = None,
    http_client: httpx.Client | None = None,
    timeout_sec: float = 15.0,
) -> EmbeddingResult | None:
    """Request a 512D CLAP embedding from the worker `POST /embed/audio` (None if unavailable)."""
    if not worker_url.strip() or not file_path.is_file():
        return None
    audio_b64 = base64.b64encode(file_path.read_bytes()).decode("ascii")
    payload: dict[str, Any] = {"audio_b64": audio_b64, "prompt": prompt}
    url = f"{worker_url.strip().rstrip('/')}/embed/audio"

    try:
        if http_client is not None:
            resp = http_client.post(url, json=payload, timeout=timeout_sec)
        else:
            with httpx.Client() as client:
                resp = client.post(url, json=payload, timeout=timeout_sec)
        if resp.status_code != 200:
            return None
        data = resp.json()
        vec = np.asarray(data["audio_embedding"], dtype=np.float32)
        if vec.ndim != 1 or vec.size == 0:
            return None
        return EmbeddingResult(
            model_key=str(data.get("model_key") or CLAP_MODEL_KEY),
            dim=int(vec.size),
            vector=l2_normalize(vec),
            text_alignment=(
                float(data["text_alignment"]) if data.get("text_alignment") is not None else None
            ),
        )
    except Exception:
        return None


def extract_dual_embeddings(
    file_path: Path,
    *,
    prompt: str | None = None,
    worker_url: str | None = None,
    try_worker_clap: bool = False,
    http_client: httpx.Client | None = None,
) -> list[EmbeddingResult]:
    """Always extract local 32D acoustic embedding + optional worker 512D CLAP embedding."""
    results: list[EmbeddingResult] = []
    try:
        results.append(extract_acoustic_32d_from_file(file_path))
    except Exception:
        pass

    if try_worker_clap and worker_url:
        clap = request_worker_clap_embedding(
            file_path,
            worker_url=worker_url,
            prompt=prompt,
            http_client=http_client,
        )
        if clap is not None:
            results.append(clap)
    return results
