"""Precision audio QA inspector (re-decode verification, clipping, peak, leading silence)."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from soundforge.core.models import ClippingRun, QAReport, QAVerdict, utc_now_iso
from soundforge.core.presets import AudioPreset
from soundforge.synth.dsp_ops import (
    measure_band_energies_db,
    measure_crest_factor_db,
    measure_true_peak_dbtp,
)

CLIP_SAMPLE_THRESHOLD = 0.999
CLIP_MIN_CONSECUTIVE_SAMPLES = 3
CLIP_MAX_STORED_RUNS = 20
ALL_SILENCE_LINEAR_THRESHOLD = 1e-5  # ~ -100 dBFS
LEADING_SILENCE_DBFS = -50.0
LEADING_SILENCE_LINEAR_THRESHOLD = 10.0 ** (LEADING_SILENCE_DBFS / 20.0)

PCM_CODEC_BIT_DEPTH: dict[str, int] = {
    "pcm_u8": 8,
    "pcm_s8": 8,
    "pcm_s16le": 16,
    "pcm_s16be": 16,
    "pcm_s24le": 24,
    "pcm_s24be": 24,
    "pcm_s32le": 32,
    "pcm_s32be": 32,
    "pcm_f32le": 32,
    "pcm_f64le": 64,
}


class AudioDecodeError(RuntimeError):
    """Raised when an audio file cannot be probed or decoded."""


@dataclass(frozen=True)
class AudioProbeInfo:
    """Verified audio stream metadata obtained by re-decoding/probing the file."""

    codec: str
    channels: int
    sample_rate: int
    bit_depth: int | None
    duration_ms: int


def sha256_file(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_audio_metadata(file_path: Path) -> AudioProbeInfo:
    """Inspect real container/stream metadata via ffprobe."""
    if not file_path.is_file():
        raise AudioDecodeError(f"Audio file does not exist: {file_path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if completed.returncode != 0 or not completed.stdout.strip():
        raise AudioDecodeError(
            f"ffprobe failed for '{file_path}': {completed.stderr.strip() or 'no output'}"
        )

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise AudioDecodeError(f"Invalid ffprobe JSON output for '{file_path}': {exc}") from exc

    audio_streams = [s for s in payload.get("streams", []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise AudioDecodeError(f"No audio stream found in '{file_path}'.")

    stream = audio_streams[0]
    codec = str(stream.get("codec_name") or "unknown")
    channels = int(stream.get("channels") or 0)
    sample_rate = int(stream.get("sample_rate") or 0)
    if channels <= 0 or sample_rate <= 0:
        raise AudioDecodeError(
            f"Invalid audio stream parameters in '{file_path}': "
            f"channels={channels}, sample_rate={sample_rate}"
        )

    bit_depth: int | None = None
    for key in ("bits_per_raw_sample", "bits_per_sample"):
        val = stream.get(key)
        if val is not None:
            try:
                parsed = int(val)
                if parsed > 0:
                    bit_depth = parsed
                    break
            except (TypeError, ValueError):
                pass
    if bit_depth is None:
        bit_depth = PCM_CODEC_BIT_DEPTH.get(codec)

    duration_str = stream.get("duration") or payload.get("format", {}).get("duration")
    if duration_str is not None:
        duration_ms = max(0, int(round(float(duration_str) * 1000.0)))
    else:
        duration_ms = 0

    return AudioProbeInfo(
        codec=codec,
        channels=channels,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        duration_ms=duration_ms,
    )


def decode_audio_samples(file_path: Path, probe: AudioProbeInfo) -> tuple[np.ndarray, int]:
    """Decode audio samples as 2D float64 array (frames, channels). Falls back to ffmpeg pipe."""
    try:
        samples, sr = sf.read(str(file_path), dtype="float64", always_2d=True)
        return samples, int(sr)
    except Exception:
        # Fallback to ffmpeg float32 pipe (handles MP3/M4A/Opus regardless of libsndfile build)
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(file_path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            str(probe.channels),
            "-ar",
            str(probe.sample_rate),
            "pipe:1",
        ]
        completed = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
        if completed.returncode != 0:
            raise AudioDecodeError(
                f"ffmpeg fallback decode failed for '{file_path}': "
                f"{completed.stderr.decode('utf-8', errors='replace').strip()}"
            ) from None
        raw = np.frombuffer(completed.stdout, dtype=np.float32)
        if raw.size % probe.channels != 0:
            raw = raw[: raw.size - (raw.size % probe.channels)]
        samples = raw.reshape((-1, probe.channels)).astype(np.float64)
        return samples, probe.sample_rate


def detect_clipping_runs(samples: np.ndarray, sample_rate: int) -> list[ClippingRun]:
    """Detect contiguous runs of saturated full-scale samples across all channels."""
    runs: list[ClippingRun] = []
    if samples.size == 0:
        return runs

    for ch in range(samples.shape[1]):
        saturated = np.abs(samples[:, ch]) >= CLIP_SAMPLE_THRESHOLD
        if not np.any(saturated):
            continue
        padded = np.concatenate(([False], saturated, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        for s_idx, e_idx in zip(starts, ends, strict=True):
            length = int(e_idx - s_idx)
            if length >= CLIP_MIN_CONSECUTIVE_SAMPLES:
                runs.append(
                    ClippingRun(
                        channel=ch,
                        start_sample=int(s_idx),
                        end_sample=int(e_idx),
                        start_ms=round((float(s_idx) / sample_rate) * 1000.0, 2),
                        length_samples=length,
                    )
                )
                if len(runs) >= CLIP_MAX_STORED_RUNS:
                    return runs
    return runs


def measure_leading_silence_ms(samples: np.ndarray, sample_rate: int) -> float:
    """Measure duration of leading frames below LEADING_SILENCE_DBFS."""
    if samples.size == 0 or sample_rate <= 0:
        return 0.0
    frame_peaks = np.max(np.abs(samples), axis=1)
    above = np.flatnonzero(frame_peaks >= LEADING_SILENCE_LINEAR_THRESHOLD)
    if above.size == 0:
        return round((samples.shape[0] / sample_rate) * 1000.0, 2)
    return round((int(above[0]) / sample_rate) * 1000.0, 2)


def measure_lufs_optional(samples: np.ndarray, sample_rate: int) -> float | None:
    """Compute integrated LUFS if optional pyloudnorm is installed and clip is long enough."""
    if samples.shape[0] < int(sample_rate * 0.4):
        return None
    try:
        import pyloudnorm as pyln  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        meter = pyln.Meter(sample_rate)
        data = samples[:, 0] if samples.shape[1] == 1 else samples
        value = float(meter.integrated_loudness(data))
        return round(value, 2) if math.isfinite(value) else None
    except Exception:
        return None


def measure_loop_seam_diff_db(samples: np.ndarray, sample_rate: int) -> float | None:
    """Measure RMS energy jump (dB) between the tail 50ms and head 50ms wrap boundary."""
    win = max(64, int(round(sample_rate * 0.05)))
    if samples.shape[0] < win * 2:
        return None
    head_rms = float(np.sqrt(np.mean(np.square(samples[:win]))))
    tail_rms = float(np.sqrt(np.mean(np.square(samples[-win:]))))
    eps = 1e-6
    head_db = 20.0 * math.log10(max(head_rms, eps))
    tail_db = 20.0 * math.log10(max(tail_rms, eps))
    return round(abs(tail_db - head_db), 2)


def render_spectrogram_png(
    audio_path: Path,
    out_png_path: Path,
    *,
    width: int = 1024,
    height: int = 384,
) -> Path:
    """Render a log-scale frequency spectrogram PNG via FFmpeg `showspectrumpic` for QA review."""
    if not audio_path.is_file():
        raise AudioDecodeError(f"Audio file not found for spectrogram: {audio_path}")
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-lavfi",
        f"showspectrumpic=s={width}x{height}:legend=1:color=magma:scale=log:fscale=log",
        "-frames:v",
        "1",
        str(out_png_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if completed.returncode != 0 or not out_png_path.is_file():
        raise AudioDecodeError(
            f"FFmpeg spectrogram render failed for '{audio_path}': {completed.stderr.strip()}"
        )
    return out_png_path


def _codec_matches_preset(codec: str, preset: AudioPreset) -> bool:
    if preset.format == "wav":
        if preset.bit_depth == 16:
            return codec in ("pcm_s16le", "pcm_s16be")
        if preset.bit_depth == 24:
            return codec in ("pcm_s24le", "pcm_s24be")
        return codec.startswith("pcm_")
    if preset.format == "ogg":
        return codec in ("vorbis", "opus")
    return True


def inspect_audio_file(
    file_path: Path,
    *,
    version_id: str,
    role: str | None = None,
    preset: AudioPreset | None = None,
    inherited_clipping_warning: bool = False,
) -> tuple[AudioProbeInfo | None, QAReport]:
    """Run full quantitative QA inspection on an audio file without modifying it."""
    report_id = f"qa_{uuid.uuid4().hex[:12]}"
    warnings: list[str] = []

    try:
        probe = probe_audio_metadata(file_path)
        samples, sr = decode_audio_samples(file_path, probe)
    except AudioDecodeError as exc:
        return None, QAReport(
            id=report_id,
            version_id=version_id,
            verdict="blocked",
            decode_verified=False,
            warnings=[f"Decode verification failed: {exc}"],
            created_at=utc_now_iso(),
        )

    # Recompute exact duration from decoded frames if ffprobe duration was missing/zero
    if probe.duration_ms == 0 and samples.shape[0] > 0:
        probe = AudioProbeInfo(
            codec=probe.codec,
            channels=probe.channels,
            sample_rate=probe.sample_rate,
            bit_depth=probe.bit_depth,
            duration_ms=int(round((samples.shape[0] / sr) * 1000.0)),
        )

    peak_lin = float(np.max(np.abs(samples))) if samples.size > 0 else 0.0
    if samples.size == 0 or peak_lin < ALL_SILENCE_LINEAR_THRESHOLD:
        warnings.append("Audio file is completely silent or empty; export is blocked.")
        return probe, QAReport(
            id=report_id,
            version_id=version_id,
            verdict="blocked",
            decode_verified=True,
            peak_dbfs=None,
            is_all_silent=True,
            warnings=warnings,
            created_at=utc_now_iso(),
        )

    peak_dbfs = round(float(20.0 * math.log10(peak_lin)), 2)
    true_peak_dbtp = measure_true_peak_dbtp(samples, sr, oversample=4)
    lufs_i = measure_lufs_optional(samples, sr)
    crest_factor_db = measure_crest_factor_db(samples)
    band_energy_db = measure_band_energies_db(samples, sr)
    is_loop_role = (preset.role if preset else role) in ("bgm", "ambience")
    enforce_loop_seam = (
        preset.preset_id in ("bgm_loop", "ambience_loop") if preset is not None else is_loop_role
    )
    loop_seam_diff_db = measure_loop_seam_diff_db(samples, sr) if is_loop_role else None
    clipping_runs = detect_clipping_runs(samples, sr)
    clipping_suspected = len(clipping_runs) > 0
    leading_silence_ms = measure_leading_silence_ms(samples, sr)
    leading_silence_candidate_ms: float | None = None

    verdict: QAVerdict = "pass"

    # 1. Peak ceiling check (separated from clipping distortion!)
    max_peak = preset.max_peak_dbfs if preset else -1.0
    if peak_dbfs > max_peak + 0.05:
        warnings.append(
            f"Sample peak {peak_dbfs:.2f} dBFS exceeds upper limit {max_peak:.2f} dBFS "
            "(use attenuate_peak_to_preset to lower gain without boosting quiet signals)."
        )
        verdict = "needs_review"

    # 1b. 4x oversampled True-Peak inter-sample clipping protection
    if true_peak_dbtp is not None and (true_peak_dbtp > 0.0 or true_peak_dbtp > max_peak + 0.5):
        warnings.append(
            f"Inter-sample True Peak {true_peak_dbtp:.2f} dBTP risks DAC clipping "
            f"(ceiling {max_peak:.2f} dBTP; apply true_peak_limit_dbtp={max_peak:.1f})."
        )
        verdict = "needs_review"

    # 2. Waveform distortion / clipping suspicion (preserved across gain-reduced children!)
    if clipping_suspected:
        first_ms = clipping_runs[0].start_ms
        warnings.append(
            f"Waveform clipping/distortion suspected ({len(clipping_runs)} run(s), "
            f"first at {first_ms:.1f} ms); verify original audio by listening."
        )
        verdict = "needs_review"

    if inherited_clipping_warning:
        warnings.append(
            "Ancestor version had suspected waveform distortion; lowering gain does not "
            "repair source clipping — verify by listening before approval."
        )
        verdict = "needs_review"

    # 3. Leading silence candidate (never auto-trimmed; user confirms after listening)
    silence_warn_ms = (
        preset.leading_silence_warn_ms
        if preset is not None
        else (20.0 if role in ("sfx_3d", "sfx_2d") else None)
    )
    if silence_warn_ms is not None and leading_silence_ms > silence_warn_ms:
        leading_silence_candidate_ms = leading_silence_ms
        warnings.append(
            f"Leading silence {leading_silence_ms:.1f} ms exceeds {silence_warn_ms:.1f} ms "
            "(candidate start trim point — could be subtle pre-attack/whoosh; "
            "listen before trimming)."
        )
        verdict = "needs_review"

    # 4. Loop seam & LUFS target checks for BGM / Ambience
    if enforce_loop_seam and loop_seam_diff_db is not None and loop_seam_diff_db > 6.0:
        warnings.append(
            f"Loop wrap boundary RMS jump is {loop_seam_diff_db:.1f} dB (> 6.0 dB); "
            "apply loop_crossfade_ms and verify with Loop Seam Jump before approval."
        )
        verdict = "needs_review"

    if preset is not None and preset.target_lufs is not None and lufs_i is not None:
        if abs(lufs_i - preset.target_lufs) > 2.5:
            warnings.append(
                f"Integrated loudness {lufs_i:.1f} LUFS differs from preset target "
                f"{preset.target_lufs:.1f} LUFS (use target_lufs normalization)."
            )
            verdict = "needs_review"

    # 5. Preset specification compliance check
    if preset is not None:
        if probe.channels != preset.channels:
            warnings.append(
                f"Channel mismatch: got {probe.channels}ch, preset '{preset.preset_id}' expects "
                f"{preset.channels}ch."
            )
            verdict = "needs_review"
        if probe.sample_rate != preset.sample_rate:
            warnings.append(
                f"Sample rate mismatch: got {probe.sample_rate} Hz, preset '{preset.preset_id}' "
                f"expects {preset.sample_rate} Hz."
            )
            verdict = "needs_review"
        if preset.bit_depth is not None and probe.bit_depth != preset.bit_depth:
            warnings.append(
                f"Bit depth mismatch: got {probe.bit_depth}-bit, preset '{preset.preset_id}' "
                f"expects {preset.bit_depth}-bit."
            )
            verdict = "needs_review"
        if not _codec_matches_preset(probe.codec, preset):
            warnings.append(
                f"Codec mismatch: got '{probe.codec}', preset '{preset.preset_id}' expects "
                f"'{preset.format}'."
            )
            verdict = "needs_review"

    return probe, QAReport(
        id=report_id,
        version_id=version_id,
        verdict=verdict,
        decode_verified=True,
        peak_dbfs=peak_dbfs,
        true_peak_dbtp=true_peak_dbtp,
        lufs_i=lufs_i,
        crest_factor_db=crest_factor_db,
        band_energy_db=band_energy_db,
        clipping_suspected=clipping_suspected,
        inherited_clipping_warning=inherited_clipping_warning,
        clipping_runs=clipping_runs,
        leading_silence_ms=leading_silence_ms,
        leading_silence_candidate_ms=leading_silence_candidate_ms,
        loop_seam_diff_db=loop_seam_diff_db,
        is_all_silent=False,
        warnings=warnings,
        created_at=utc_now_iso(),
    )
