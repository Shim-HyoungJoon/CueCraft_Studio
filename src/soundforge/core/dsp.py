"""Non-destructive FFmpeg DSP pipeline (raw ingest, trim, fade, peak-attenuate, convert)."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from soundforge.core.models import ProcessOptions
from soundforge.core.presets import AudioPreset
from soundforge.core.qa import decode_audio_samples, measure_lufs_optional, probe_audio_metadata
from soundforge.synth.dsp_ops import (
    apply_3band_eq,
    butter_filter,
    deharsh_highband,
    mono_below_hz,
    rms_compress,
    room_reverb,
    true_peak_limit,
)


class DSPProcessingError(RuntimeError):
    """Raised when non-destructive audio processing fails."""


def ingest_raw_bytes(src_path: Path, dest_path: Path) -> None:
    """Copy raw source audio bytes verbatim without re-encoding."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Source audio file not found: {src_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".ingest_tmp_{uuid.uuid4().hex[:8]}{dest_path.suffix}")
    try:
        shutil.copy2(src_path, tmp_path)
        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-y", "-v", "error", *args]
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if completed.returncode != 0:
        raise DSPProcessingError(
            f"FFmpeg processing failed (exit {completed.returncode}): {completed.stderr.strip()}"
        )


def _codec_args_for_preset(preset: AudioPreset | None, dest_suffix: str) -> list[str]:
    if preset is not None:
        args = ["-ac", str(preset.channels), "-ar", str(preset.sample_rate)]
        if preset.format == "wav":
            codec = "pcm_s24le" if preset.bit_depth == 24 else "pcm_s16le"
            args.extend(["-c:a", codec])
        elif preset.format == "ogg":
            # q:a 9 (~320 kbps VBR) preserves high-frequency cymbal/string clarity transparently
            args.extend(["-c:a", "libvorbis", "-q:a", "9"])
        return args

    if dest_suffix.lower() == ".ogg":
        return ["-c:a", "libvorbis", "-q:a", "9"]
    return ["-c:a", "pcm_s16le"]


def _run_ffmpeg_two_pass_loudnorm(
    src_wav: Path,
    dest_wav: Path,
    *,
    target_lufs: float,
    true_peak_dbtp: float = -1.2,
    lra: float = 11.0,
    sample_rate: int = 48000,
) -> dict[str, Any] | None:
    """Run EBU R128 FFmpeg 2-pass linear `loudnorm` mastering; returns measured stats or None."""
    pass1_filter = (
        f"loudnorm=I={target_lufs:.2f}:TP={true_peak_dbtp:.2f}:LRA={lra:.1f}:print_format=json"
    )
    cmd1 = ["ffmpeg", "-y", "-i", str(src_wav), "-af", pass1_filter, "-f", "null", "-"]
    res1 = subprocess.run(cmd1, capture_output=True, text=True, timeout=60, check=False)
    if res1.returncode != 0:
        return None

    # Extract trailing JSON object emitted by loudnorm in stderr
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", res1.stderr, flags=re.DOTALL)
    if not matches:
        return None
    try:
        stats = json.loads(matches[-1])
        m_i = float(stats["input_i"])
        m_tp = float(stats["input_tp"])
        m_lra = float(stats["input_lra"])
        m_thresh = float(stats["input_thresh"])
        m_offset = float(stats["target_offset"])
        if not all(math.isfinite(v) for v in (m_i, m_tp, m_lra, m_thresh, m_offset)):
            return None
    except (KeyError, ValueError, json.JSONDecodeError):
        return None

    pass2_filter = (
        f"loudnorm=I={target_lufs:.2f}:TP={true_peak_dbtp:.2f}:LRA={lra:.1f}:"
        f"measured_I={m_i:.2f}:measured_TP={m_tp:.2f}:measured_LRA={m_lra:.2f}:"
        f"measured_thresh={m_thresh:.2f}:offset={m_offset:.2f}:linear=true:print_format=summary"
    )
    cmd2 = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src_wav),
        "-af",
        pass2_filter,
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_f32le",
        str(dest_wav),
    ]
    res2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=60, check=False)
    if res2.returncode != 0 or not dest_wav.is_file():
        return None
    return {
        "input_i": m_i,
        "input_tp": m_tp,
        "input_lra": m_lra,
        "target_offset": m_offset,
    }


def _measure_peak_dbfs(audio_path: Path) -> float | None:
    probe = probe_audio_metadata(audio_path)
    samples, _ = decode_audio_samples(audio_path, probe)
    if samples.size == 0:
        return None
    peak_lin = float(np.max(np.abs(samples)))
    if peak_lin <= 1e-12:
        return None
    return float(20.0 * math.log10(peak_lin))


def apply_equal_power_loop(
    samples: np.ndarray,
    sample_rate: int,
    crossfade_ms: float,
) -> tuple[np.ndarray, float]:
    """Create a click-free seamless loop by equal-power crossfading tail onto head.

    The output length is `N - L`, where `head[:L]` is blended with `tail[-L:]` using
    sin/cos equal-power curves so `output[-1]` connects smoothly into `output[0]`.
    """
    if crossfade_ms <= 0:
        raise ValueError("loop_crossfade_ms must be > 0.")
    n = samples.shape[0]
    requested = int(round((crossfade_ms / 1000.0) * sample_rate))
    # Cap crossfade safely at 25% of total length so track keeps at least 75% unique body
    max_fade = max(64, n // 4)
    fade_len = min(requested, max_fade)
    if n < fade_len * 2 + 16:
        raise ValueError(
            f"Audio too short ({n / sample_rate:.2f}s) for {crossfade_ms:.0f}ms loop crossfade."
        )

    t = np.linspace(0.0, 0.5 * math.pi, fade_len, dtype=np.float64)
    fade_in = np.sin(t)[:, None]
    fade_out = np.cos(t)[:, None]

    head = samples[:fade_len]
    body = samples[fade_len : n - fade_len]
    tail = samples[n - fade_len :]
    blended_head = head * fade_in + tail * fade_out
    looped = np.concatenate([blended_head, body], axis=0)
    actual_ms = round((fade_len / sample_rate) * 1000.0, 2)
    return looped, actual_ms


def process_audio_file(
    src_path: Path,
    dest_path: Path,
    options: ProcessOptions,
    *,
    preset: AudioPreset | None = None,
) -> dict[str, Any]:
    """Apply non-destructive DSP edits to src_path and write a verified new file to dest_path.

    Guarantees:
    - Never modifies src_path.
    - When `attenuate_peak_to_preset` is enabled, ONLY attenuates signals above the ceiling;
      quiet signals below the ceiling keep their original loudness.
    """
    if not src_path.is_file():
        raise FileNotFoundError(f"Parent audio file not found: {src_path}")

    src_probe = probe_audio_metadata(src_path)
    src_duration_sec = src_probe.duration_ms / 1000.0

    start_sec = (options.start_ms / 1000.0) if options.start_ms is not None else 0.0
    end_sec = (options.end_ms / 1000.0) if options.end_ms is not None else src_duration_sec

    if start_sec < 0.0:
        raise ValueError("start_ms must be >= 0.")
    if options.end_ms is not None and end_sec <= start_sec:
        raise ValueError(
            f"end_ms ({options.end_ms}) must be greater than start_ms ({start_sec * 1000:.1f})."
        )
    if start_sec >= src_duration_sec and src_duration_sec > 0:
        raise ValueError(
            f"start_ms ({options.start_ms}) exceeds source duration ({src_probe.duration_ms} ms)."
        )

    eff_end_sec = min(end_sec, src_duration_sec) if src_duration_sec > 0 else end_sec
    eff_duration_sec = max(0.0, eff_end_sec - start_sec)

    stage1_filters: list[str] = []
    if options.start_ms is not None or options.end_ms is not None:
        trim_parts = [f"start={start_sec:.6f}"]
        if options.end_ms is not None:
            trim_parts.append(f"end={eff_end_sec:.6f}")
        stage1_filters.append("atrim=" + ":".join(trim_parts))
        stage1_filters.append("asetpts=PTS-STARTPTS")

    if options.fade_in_ms is not None and options.fade_in_ms > 0:
        fade_in_sec = min(options.fade_in_ms / 1000.0, eff_duration_sec)
        if fade_in_sec > 0:
            stage1_filters.append(f"afade=t=in:st=0:d={fade_in_sec:.6f}")

    if options.fade_out_ms is not None and options.fade_out_ms > 0:
        fade_out_sec = min(options.fade_out_ms / 1000.0, eff_duration_sec)
        fade_out_start = max(0.0, eff_duration_sec - fade_out_sec)
        if fade_out_sec > 0:
            stage1_filters.append(f"afade=t=out:st={fade_out_start:.6f}:d={fade_out_sec:.6f}")

    explicit_gain_db = float(options.gain_db) if options.gain_db is not None else 0.0
    if abs(explicit_gain_db) > 1e-6:
        stage1_filters.append(f"volume={explicit_gain_db:.4f}dB")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_final = dest_path.with_name(f".dsp_tmp_{uuid.uuid4().hex[:8]}{dest_path.suffix}")
    attenuation_applied_db = 0.0
    lufs_gain_applied_db = 0.0
    applied_loop_crossfade_ms: float | None = None
    loudnorm_stats: dict[str, Any] | None = None

    has_eq_bands = any(
        val is not None and abs(float(val)) >= 1e-4
        for val in (options.eq_low_db, options.eq_mid_db, options.eq_high_db)
    )
    has_compressor = bool(
        options.comp_ratio is not None and float(options.comp_ratio) > 1.001
    )
    has_deharsh = bool(
        options.deharsh_amount is not None and float(options.deharsh_amount) > 1e-4
    )
    has_mono_sub = bool(
        options.mono_below_hz is not None and float(options.mono_below_hz) >= 25.0
    )
    needs_two_pass = bool(
        options.attenuate_peak_to_preset
        or options.loop_crossfade_ms is not None
        or options.target_lufs is not None
        or options.use_loudnorm
        or options.true_peak_limit_dbtp is not None
        or options.highpass_hz is not None
        or options.lowpass_hz is not None
        or has_eq_bands
        or has_compressor
        or has_deharsh
        or has_mono_sub
        or (options.room_mix is not None and options.room_mix > 0.0)
    )

    with tempfile.TemporaryDirectory(prefix="soundforge_dsp_") as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        working_input = src_path

        if needs_two_pass:
            intermediate = tmp_dir_path / "stage1.wav"
            pass1_args = ["-i", str(working_input)]
            if stage1_filters:
                pass1_args.extend(["-af", ",".join(stage1_filters)])
            if preset is not None:
                pass1_args.extend(["-ac", str(preset.channels), "-ar", str(preset.sample_rate)])
            pass1_args.extend(["-c:a", "pcm_f32le", str(intermediate)])
            _run_ffmpeg(pass1_args)

            inter_probe = probe_audio_metadata(intermediate)
            samples, sr = decode_audio_samples(intermediate, inter_probe)
            orig_channels = samples.shape[1]
            # Sanitize non-finite samples & eliminate DC bias that wastes mastering headroom
            samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
            if samples.shape[0] >= 64:
                dc_offset = np.mean(samples, axis=0, keepdims=True)
                if float(np.max(np.abs(dc_offset))) > 1e-4:
                    samples = samples - dc_offset

            # 0) Optional EQ filters (HP/LP cut + sub-bass mono centering + 3-band EQ)
            if options.highpass_hz is not None and options.highpass_hz > 0:
                samples = butter_filter(samples, sr, "highpass", options.highpass_hz, order=2)
            if has_mono_sub and samples.shape[1] >= 2:
                samples = mono_below_hz(
                    samples, sr, cutoff_hz=float(options.mono_below_hz or 90.0)
                )
            if has_eq_bands:
                samples = apply_3band_eq(
                    samples,
                    sr,
                    low_db=float(options.eq_low_db or 0.0),
                    mid_db=float(options.eq_mid_db or 0.0),
                    high_db=float(options.eq_high_db or 0.0),
                    low_hz=options.eq_low_hz,
                    mid_hz=options.eq_mid_hz,
                    high_hz=options.eq_high_hz,
                )
            if options.lowpass_hz is not None and options.lowpass_hz > 0:
                samples = butter_filter(samples, sr, "lowpass", options.lowpass_hz, order=2)
            # 0b) Dynamic high-band de-harsher (2.8k-9.5k) & soft-knee RMS compressor
            if has_deharsh:
                dh_out = deharsh_highband(
                    samples, sr, amount=float(options.deharsh_amount or 0.0)
                )
                samples = dh_out[:, :orig_channels] if orig_channels == 1 else dh_out
            if has_compressor:
                comp_out = rms_compress(
                    samples,
                    sr,
                    threshold_db=(
                        float(options.comp_threshold_db)
                        if options.comp_threshold_db is not None
                        else -18.0
                    ),
                    ratio=float(options.comp_ratio or 1.0),
                    attack_ms=max(1.0, min(150.0, float(options.comp_attack_ms))),
                    release_ms=max(20.0, min(1000.0, float(options.comp_release_ms))),
                    makeup_db=max(-12.0, min(18.0, float(options.comp_makeup_db))),
                    knee_db=6.0,
                )
                samples = comp_out[:, :orig_channels] if orig_channels == 1 else comp_out
            if options.room_mix is not None and options.room_mix > 0:
                reverb_out = room_reverb(
                    samples,
                    sr,
                    size=options.room_size if options.room_size is not None else 0.45,
                    mix=options.room_mix,
                )
                samples = reverb_out[:, :orig_channels] if orig_channels == 1 else reverb_out

            # 1) Equal-power seamless loop crossfade (sample-accurate)
            if options.loop_crossfade_ms is not None and options.loop_crossfade_ms > 0:
                samples, applied_loop_crossfade_ms = apply_equal_power_loop(
                    samples, sr, options.loop_crossfade_ms
                )

            # 2) Integrated LUFS normalization (2-pass FFmpeg loudnorm or pyloudnorm linear)
            if options.target_lufs is not None:
                if options.use_loudnorm and samples.shape[0] >= int(sr * 0.5):
                    ln_in = tmp_dir_path / "ln_in.wav"
                    ln_out = tmp_dir_path / "ln_out.wav"
                    sf.write(str(ln_in), samples.astype(np.float32), sr, subtype="FLOAT")
                    tp_target = (
                        min(float(options.true_peak_limit_dbtp) - 0.2, -1.2)
                        if options.true_peak_limit_dbtp is not None
                        else (preset.max_peak_dbfs - 0.2 if preset is not None else -1.2)
                    )
                    loudnorm_stats = _run_ffmpeg_two_pass_loudnorm(
                        ln_in,
                        ln_out,
                        target_lufs=options.target_lufs,
                        true_peak_dbtp=tp_target,
                        sample_rate=sr,
                    )
                    if loudnorm_stats is not None:
                        ln_probe = probe_audio_metadata(ln_out)
                        samples, sr = decode_audio_samples(ln_out, ln_probe)
                        lufs_gain_applied_db = round(
                            options.target_lufs - loudnorm_stats["input_i"], 4
                        )
                if loudnorm_stats is None:
                    measured_lufs = measure_lufs_optional(samples, sr)
                    if measured_lufs is not None:
                        lufs_gain_applied_db = round(options.target_lufs - measured_lufs, 4)
                        samples = samples * (10.0 ** (lufs_gain_applied_db / 20.0))

            # 3) 4x oversampled delay-compensated True-Peak limiter
            if options.true_peak_limit_dbtp is not None:
                samples = true_peak_limit(
                    samples, sr, ceiling_dbtp=options.true_peak_limit_dbtp, oversample=4
                )

            # 4) Peak ceiling attenuation (only attenuate above ceiling; never boost quiet signals)
            if options.attenuate_peak_to_preset or options.target_lufs is not None:
                ceiling_dbfs = preset.max_peak_dbfs if preset is not None else -1.0
                peak_lin = float(np.max(np.abs(samples))) if samples.size > 0 else 0.0
                if peak_lin > 1e-12:
                    measured_peak = float(20.0 * math.log10(peak_lin))
                    if measured_peak > ceiling_dbfs:
                        attenuation_applied_db = round(ceiling_dbfs - measured_peak, 4)
                        samples = samples * (10.0 ** (attenuation_applied_db / 20.0))

            # Final NaN/Inf + digital full-scale clip guard before writing float stage
            samples = np.clip(
                np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0),
                -0.995,
                0.995,
            )
            stage2_wav = tmp_dir_path / "stage2.wav"
            sf.write(str(stage2_wav), samples.astype(np.float32), sr, subtype="FLOAT")

            pass2_args = ["-i", str(stage2_wav)]
            if preset is None or preset.format == "wav":
                pass2_args.extend(["-af", "aresample=dither_method=triangular"])
            pass2_args.extend(_codec_args_for_preset(preset, dest_path.suffix))
            pass2_args.append(str(tmp_final))
            _run_ffmpeg(pass2_args)
        else:
            args = ["-i", str(working_input)]
            single_filters = list(stage1_filters)
            if preset is None or preset.format == "wav":
                single_filters.append("aresample=dither_method=triangular")
            if single_filters:
                args.extend(["-af", ",".join(single_filters)])
            args.extend(_codec_args_for_preset(preset, dest_path.suffix))
            args.append(str(tmp_final))
            _run_ffmpeg(args)

    try:
        # Verify re-decodability before committing file into workspace
        probe_audio_metadata(tmp_final)
        os.replace(tmp_final, dest_path)
    except Exception:
        if tmp_final.exists():
            tmp_final.unlink(missing_ok=True)
        raise

    return {
        "start_ms": options.start_ms,
        "end_ms": options.end_ms,
        "fade_in_ms": options.fade_in_ms,
        "fade_out_ms": options.fade_out_ms,
        "explicit_gain_db": explicit_gain_db if options.gain_db is not None else None,
        "attenuate_peak_to_preset": options.attenuate_peak_to_preset,
        "attenuation_applied_db": attenuation_applied_db,
        "loop_crossfade_ms": applied_loop_crossfade_ms,
        "target_lufs": options.target_lufs,
        "use_loudnorm": options.use_loudnorm,
        "loudnorm_stats": loudnorm_stats,
        "true_peak_limit_dbtp": options.true_peak_limit_dbtp,
        "highpass_hz": options.highpass_hz,
        "lowpass_hz": options.lowpass_hz,
        "eq_low_db": options.eq_low_db if has_eq_bands else None,
        "eq_mid_db": options.eq_mid_db if has_eq_bands else None,
        "eq_high_db": options.eq_high_db if has_eq_bands else None,
        "comp_threshold_db": (
            (options.comp_threshold_db if options.comp_threshold_db is not None else -18.0)
            if has_compressor
            else None
        ),
        "comp_ratio": options.comp_ratio if has_compressor else None,
        "comp_attack_ms": options.comp_attack_ms if has_compressor else None,
        "comp_release_ms": options.comp_release_ms if has_compressor else None,
        "comp_makeup_db": options.comp_makeup_db if has_compressor else None,
        "deharsh_amount": options.deharsh_amount if has_deharsh else None,
        "mono_below_hz": options.mono_below_hz if has_mono_sub else None,
        "room_size": options.room_size,
        "room_mix": options.room_mix,
        "lufs_gain_applied_db": lufs_gain_applied_db if options.target_lufs is not None else None,
        "preset_id": preset.preset_id if preset is not None else None,
        "preset_revision": preset.revision if preset is not None else None,
    }


PREVIEW_MIN_BYTES = 512 * 1024  # Transcode WAV >= 512 KB into lightweight 192kbps web preview


def _media_type_for_path(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".wav":
        return "audio/wav"
    if suf == ".mp3":
        return "audio/mpeg"
    if suf == ".m4a":
        return "audio/mp4"
    if suf == ".ogg":
        return "audio/ogg"
    return "application/octet-stream"


def preview_cache_paths(audio_path: Path) -> tuple[Path, Path]:
    """Return candidate sidecar preview paths (.preview.mp3, .preview.m4a) for a workspace audio."""
    return (
        audio_path.with_name(f"{audio_path.stem}.preview.mp3"),
        audio_path.with_name(f"{audio_path.stem}.preview.m4a"),
    )


def waveform_cache_path(audio_path: Path, *, buckets: int = 420) -> Path:
    """Return sidecar JSON path for precomputed waveform peaks."""
    return audio_path.with_name(f"{audio_path.stem}.wf{int(buckets)}.json")


def ensure_web_preview_proxy(
    audio_path: Path, *, min_bytes: int = PREVIEW_MIN_BYTES
) -> tuple[Path, str, bool]:
    """Return `(file_path, media_type, is_preview_proxy)` optimized for fast browser playback.

    - Lossless download/export ALWAYS uses the original 24-bit WAV (`audio_path`).
    - Small files (<512 KB, e.g. short UI/combat SFX) or already-compressed files are served
      verbatim with zero transcode overhead and exact sample precision.
    - Large WAVs (e.g. 17-35 MB 24-bit BGM) are transcoded once into a 192kbps MP3 (or AAC
      fallback) sidecar (~12x smaller, ~1.4 MB for 60s) and cached atomically on disk.
    """
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    suf = audio_path.suffix.lower()
    if suf in (".mp3", ".m4a", ".ogg", ".opus"):
        return audio_path, _media_type_for_path(audio_path), False

    try:
        st = audio_path.stat()
    except OSError:
        return audio_path, _media_type_for_path(audio_path), False

    if st.st_size < min_bytes:
        return audio_path, _media_type_for_path(audio_path), False

    mp3_path, m4a_path = preview_cache_paths(audio_path)
    for cand, mime in ((mp3_path, "audio/mpeg"), (m4a_path, "audio/mp4")):
        try:
            if (
                cand.is_file()
                and cand.stat().st_size > 1024
                and cand.stat().st_mtime >= st.st_mtime
            ):
                return cand, mime, True
        except OSError:
            continue

    # Transcode atomically to 192kbps MP3 (universal Chrome/Firefox/Safari WebAudio decode)
    # with LAME Xing header for accurate padding trim; fall back to AAC/M4A if needed.
    attempts = (
        (
            mp3_path,
            "audio/mpeg",
            [
                "-i",
                str(audio_path),
                "-vn",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                "-write_xing",
                "1",
            ],
        ),
        (
            m4a_path,
            "audio/mp4",
            [
                "-i",
                str(audio_path),
                "-vn",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
            ],
        ),
    )
    for dest, mime, enc_args in attempts:
        tmp = dest.with_name(f".prev_tmp_{uuid.uuid4().hex[:8]}{dest.suffix}")
        try:
            _run_ffmpeg([*enc_args, str(tmp)])
            if tmp.is_file() and tmp.stat().st_size > 1024:
                os.replace(tmp, dest)
                return dest, mime, True
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            continue

    return audio_path, _media_type_for_path(audio_path), False


def compute_and_cache_waveform_peaks(audio_path: Path, *, buckets: int = 420) -> dict[str, Any]:
    """Compute (or load cached) min/max peak envelopes for instant high-DPI waveform rendering."""
    eff_buckets = max(32, min(2048, int(buckets)))
    wf_path = waveform_cache_path(audio_path, buckets=eff_buckets)
    try:
        if (
            wf_path.is_file()
            and audio_path.is_file()
            and wf_path.stat().st_mtime >= audio_path.stat().st_mtime
        ):
            cached = json.loads(wf_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("peaks"), list):
                return cached
    except Exception:
        pass

    probe = probe_audio_metadata(audio_path)
    samples, sr = decode_audio_samples(audio_path, probe)
    mono = np.mean(samples, axis=1) if samples.ndim == 2 else samples
    total = int(mono.shape[0])
    duration_ms = round((total / sr) * 1000.0, 2) if sr > 0 else float(probe.duration_ms)
    if total == 0:
        result: dict[str, Any] = {"duration_ms": 0.0, "sample_rate": sr, "peaks": []}
    else:
        count = max(1, min(eff_buckets, total))
        edges = np.linspace(0, total, count + 1, dtype=int)
        abs_mono = np.abs(mono)
        # Fast vectorized bucket peak reduction (strictly increasing indices < total)
        valid_starts = edges[:-1]
        bucket_max = np.maximum.reduceat(abs_mono, valid_starts)
        peaks = [round(float(v) if math.isfinite(float(v)) else 0.0, 4) for v in bucket_max]
        result = {"duration_ms": duration_ms, "sample_rate": sr, "peaks": peaks}

    try:
        tmp = wf_path.with_name(f".wf_tmp_{uuid.uuid4().hex[:8]}.json")
        tmp.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, wf_path)
    except Exception:
        pass
    return result


def warm_playback_caches(audio_path: Path, *, buckets: int = 420) -> None:
    """Pre-generate lightweight web preview proxy + waveform JSON right after audio creation."""
    try:
        compute_and_cache_waveform_peaks(audio_path, buckets=buckets)
    except Exception:
        pass
    try:
        ensure_web_preview_proxy(audio_path)
    except Exception:
        pass
