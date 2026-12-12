"""Built-in game audio presets (Unity 1st-class + engine-agnostic standards)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AudioRole = Literal["sfx_3d", "sfx_2d", "bgm", "ambience"]
AudioFormat = Literal["wav", "ogg"]


@dataclass(frozen=True)
class AudioPreset:
    """Target audio delivery specification and QA thresholds."""

    preset_id: str
    revision: str
    role: AudioRole
    channels: int
    sample_rate: int
    bit_depth: int | None
    format: AudioFormat
    max_peak_dbfs: float
    target_lufs: float | None
    leading_silence_warn_ms: float | None
    preserve_unity_meta: bool
    default_subdir: str
    description: str


BUILTIN_PRESETS: dict[str, AudioPreset] = {
    "unity_3d_sfx": AudioPreset(
        preset_id="unity_3d_sfx",
        revision="1.0.0",
        role="sfx_3d",
        channels=1,
        sample_rate=48000,
        bit_depth=16,
        format="wav",
        max_peak_dbfs=-1.0,
        target_lufs=None,
        leading_silence_warn_ms=20.0,
        preserve_unity_meta=True,
        default_subdir="SFX",
        description=(
            "Unity 3D spatial combat/action SFX (Mono, 48kHz, 16-bit PCM WAV, preserves .meta)"
        ),
    ),
    "generic_sfx_mono": AudioPreset(
        preset_id="generic_sfx_mono",
        revision="1.0.0",
        role="sfx_3d",
        channels=1,
        sample_rate=48000,
        bit_depth=16,
        format="wav",
        max_peak_dbfs=-1.0,
        target_lufs=None,
        leading_silence_warn_ms=20.0,
        preserve_unity_meta=False,
        default_subdir="SFX",
        description="Engine-agnostic 3D SFX (Mono, 48kHz, 16-bit PCM WAV)",
    ),
    "sfx_2d_ui": AudioPreset(
        preset_id="sfx_2d_ui",
        revision="1.0.0",
        role="sfx_2d",
        channels=2,
        sample_rate=48000,
        bit_depth=16,
        format="wav",
        max_peak_dbfs=-1.0,
        target_lufs=None,
        leading_silence_warn_ms=10.0,
        preserve_unity_meta=True,
        default_subdir="SFX/UI",
        description="2D / UI interaction SFX (Stereo, 48kHz, 16-bit PCM WAV)",
    ),
    "bgm_master_wav": AudioPreset(
        preset_id="bgm_master_wav",
        revision="1.0.0",
        role="bgm",
        channels=2,
        sample_rate=48000,
        bit_depth=24,
        format="wav",
        max_peak_dbfs=-1.0,
        target_lufs=-14.0,
        leading_silence_warn_ms=None,
        preserve_unity_meta=True,
        default_subdir="BGM",
        description=(
            "Studio Master BGM (Lossless Stereo, 48kHz, 24-bit PCM WAV, -14 LUFS, -1.0 dBTP)"
        ),
    ),
    "bgm_loop": AudioPreset(
        preset_id="bgm_loop",
        revision="1.1.0",
        role="bgm",
        channels=2,
        sample_rate=48000,
        bit_depth=None,
        format="ogg",
        max_peak_dbfs=-1.0,
        target_lufs=-14.0,
        leading_silence_warn_ms=None,
        preserve_unity_meta=True,
        default_subdir="BGM",
        description="Loopable BGM (Stereo, 48kHz High-Bitrate OGG Vorbis q9, -14 LUFS target)",
    ),
    "ambience_loop": AudioPreset(
        preset_id="ambience_loop",
        revision="1.0.0",
        role="ambience",
        channels=2,
        sample_rate=48000,
        bit_depth=None,
        format="ogg",
        max_peak_dbfs=-1.0,
        target_lufs=-20.0,
        leading_silence_warn_ms=None,
        preserve_unity_meta=True,
        default_subdir="Ambience",
        description="Loopable ambient soundscape (Stereo, 48kHz OGG Vorbis, -20 LUFS target)",
    ),
}


def get_preset(preset_id: str) -> AudioPreset:
    """Look up a built-in preset by ID."""
    if preset_id not in BUILTIN_PRESETS:
        available = ", ".join(sorted(BUILTIN_PRESETS))
        raise KeyError(f"Unknown preset '{preset_id}'. Available presets: {available}")
    return BUILTIN_PRESETS[preset_id]
