"""Synthetic audio WAV fixtures for deterministic Phase 1A acceptance testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def _write_wav(
    path: Path,
    samples: np.ndarray,
    sample_rate: int = 48000,
    subtype: str = "PCM_16",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, sample_rate, subtype=subtype)
    return path


def _decaying_metallic_hit(
    *,
    duration_sec: float = 0.6,
    sample_rate: int = 48000,
    peak_linear: float = 0.7,
    freq_hz: float = 440.0,
    leading_silence_ms: float = 0.0,
) -> np.ndarray:
    total = int(round(duration_sec * sample_rate))
    lead = int(round((leading_silence_ms / 1000.0) * sample_rate))
    active = max(1, total - lead)
    t = np.arange(active, dtype=np.float64) / sample_rate
    env = np.exp(-t * 6.0)
    wave = (
        0.65 * np.sin(2.0 * np.pi * freq_hz * t) + 0.35 * np.sin(2.0 * np.pi * (freq_hz * 2.73) * t)
    ) * env
    max_abs = float(np.max(np.abs(wave))) or 1.0
    wave = (wave / max_abs) * peak_linear
    if lead > 0:
        wave = np.concatenate([np.zeros(lead, dtype=np.float64), wave])
    return wave


@pytest.fixture
def sample_wavs(tmp_path: Path) -> dict[str, Path]:
    """Generate deterministic test WAVs (clean, silent, clipped, quiet, stereo)."""
    src_dir = tmp_path / "fixture_wavs"
    sr = 48000

    # 1. Three clean Unity-ready mono 48kHz 16-bit combat SFX (-3 dBFS peak, sharp attack)
    hit1 = _decaying_metallic_hit(duration_sec=0.6, sample_rate=sr, peak_linear=0.70, freq_hz=420.0)
    hit2 = _decaying_metallic_hit(duration_sec=0.8, sample_rate=sr, peak_linear=0.72, freq_hz=510.0)
    hit3 = _decaying_metallic_hit(
        duration_sec=0.55, sample_rate=sr, peak_linear=0.68, freq_hz=600.0
    )

    # 2. Leading silence (85 ms) mono 48kHz WAV (candidate trim point, must NOT auto-trim)
    lead85 = _decaying_metallic_hit(
        duration_sec=0.6, sample_rate=sr, peak_linear=0.70, freq_hz=480.0, leading_silence_ms=85.0
    )

    # 3. Clipped WAV (contiguous full-scale saturated samples)
    clipped = _decaying_metallic_hit(
        duration_sec=0.5, sample_rate=sr, peak_linear=0.95, freq_hz=440.0
    )
    clipped[1000:1040] = 1.0  # 40 consecutive full-scale saturated samples

    # 4. Quiet WAV (-18 dBFS peak ≈ 0.1259 linear)
    quiet_linear = 10.0 ** (-18.0 / 20.0)
    quiet = _decaying_metallic_hit(
        duration_sec=0.5, sample_rate=sr, peak_linear=quiet_linear, freq_hz=390.0
    )

    # 5. All-silent WAV
    silent = np.zeros(int(0.4 * sr), dtype=np.float64)

    # 6. Stereo 44.1kHz WAV (needs conversion for unity_3d_sfx)
    sr44 = 44100
    mono44 = _decaying_metallic_hit(
        duration_sec=0.5, sample_rate=sr44, peak_linear=0.96, freq_hz=520.0
    )
    stereo44 = np.column_stack([mono44, mono44 * 0.9])

    return {
        "hit_01": _write_wav(src_dir / "hit_01.wav", hit1, sample_rate=sr),
        "hit_02": _write_wav(src_dir / "hit_02.wav", hit2, sample_rate=sr),
        "hit_03": _write_wav(src_dir / "hit_03.wav", hit3, sample_rate=sr),
        "leading_silence_85ms": _write_wav(src_dir / "lead85.wav", lead85, sample_rate=sr),
        "clipped": _write_wav(src_dir / "clipped.wav", clipped, sample_rate=sr),
        "quiet_minus18": _write_wav(src_dir / "quiet.wav", quiet, sample_rate=sr),
        "all_silent": _write_wav(src_dir / "silent.wav", silent, sample_rate=sr),
        "stereo_44k_hot": _write_wav(src_dir / "stereo44.wav", stereo44, sample_rate=sr44),
    }
