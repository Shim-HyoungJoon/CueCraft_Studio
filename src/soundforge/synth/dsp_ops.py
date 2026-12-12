"""Modular DSP building blocks: filters, envelopes, spatial placement, reverb, dynamics, TP limit.

All operations run in float64 using NumPy/SciPy (MIT/BSD) with zero GPU requirement.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy import ndimage, signal

FilterKind = Literal["lowpass", "highpass", "bandpass", "bandstop"]

# Standard 6-band frequency partition for agent-readable spectral QA
SPECTRAL_BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("sub", 20.0, 60.0),
    ("low", 60.0, 250.0),
    ("low_mid", 250.0, 500.0),
    ("mid", 500.0, 2000.0),
    ("high_mid", 2000.0, 6000.0),
    ("high", 6000.0, 20000.0),
)


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Return a contiguous 2D float64 stereo array with shape (frames, 2)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return np.repeat(arr, 2, axis=1)
        if arr.shape[1] == 2:
            return arr.copy()
        # Downmix multi-channel to stereo cleanly
        left = np.mean(arr[:, 0::2], axis=1)
        right = np.mean(arr[:, 1::2], axis=1)
        return np.column_stack([left, right])
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}.")


def butter_filter(
    audio: np.ndarray,
    sr: int,
    kind: FilterKind,
    cutoff_hz: float,
    *,
    high_hz: float | None = None,
    order: int = 4,
) -> np.ndarray:
    """Apply a numerically stable SOS Butterworth filter to 1D or 2D audio."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    nyq = 0.5 * float(sr)
    low = max(10.0, min(float(cutoff_hz), nyq * 0.96))

    if kind in ("bandpass", "bandstop"):
        if high_hz is None:
            raise ValueError(f"{kind} filter requires high_hz.")
        hi = max(low + 10.0, min(float(high_hz), nyq * 0.98))
        wn: float | list[float] = [low / nyq, hi / nyq]
    else:
        wn = low / nyq

    sos = signal.butter(order, wn, btype=kind, output="sos")
    return signal.sosfilt(sos, arr, axis=0)


EqFilterKind = Literal["lowshelf", "peaking", "highshelf"]


def biquad_eq_filter(
    audio: np.ndarray,
    sr: int,
    kind: EqFilterKind,
    freq_hz: float,
    gain_db: float,
    *,
    q: float = 1.0,
) -> np.ndarray:
    """Apply an RBJ Audio EQ Cookbook biquad filter (1:1 with Web Audio BiquadFilterNode)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0 or abs(float(gain_db)) < 1e-4 or sr <= 0:
        return arr.copy()

    nyq = 0.5 * float(sr)
    f0 = max(20.0, min(float(freq_hz), nyq * 0.94))
    g_db = float(np.clip(gain_db, -18.0, 18.0))
    a_amp = 10.0 ** (g_db / 40.0)
    w0 = 2.0 * math.pi * f0 / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)

    if kind == "peaking":
        q_eff = max(0.25, min(float(q), 12.0))
        alpha = sin_w0 / (2.0 * q_eff)
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a_amp
    elif kind == "lowshelf":
        beta = math.sqrt(2.0 * a_amp) * sin_w0
        b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + beta)
        b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - beta)
        a0 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + beta
        a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - beta
    elif kind == "highshelf":
        beta = math.sqrt(2.0 * a_amp) * sin_w0
        b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + beta)
        b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - beta)
        a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + beta
        a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - beta
    else:
        raise ValueError(f"Unsupported EQ filter kind: {kind}")

    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return signal.sosfilt(sos, arr, axis=0)


def apply_3band_eq(
    audio: np.ndarray,
    sr: int,
    *,
    low_db: float = 0.0,
    mid_db: float = 0.0,
    high_db: float = 0.0,
    low_hz: float = 120.0,
    mid_hz: float = 1200.0,
    high_hz: float = 4800.0,
    mid_q: float = 1.0,
) -> np.ndarray:
    """Apply a clean 3-band mastering EQ (Low Shelf + Mid Peaking + High Shelf)."""
    out = np.asarray(audio, dtype=np.float64)
    if abs(float(low_db)) >= 1e-4:
        out = biquad_eq_filter(out, sr, "lowshelf", low_hz, low_db)
    if abs(float(mid_db)) >= 1e-4:
        out = biquad_eq_filter(out, sr, "peaking", mid_hz, mid_db, q=mid_q)
    if abs(float(high_db)) >= 1e-4:
        out = biquad_eq_filter(out, sr, "highshelf", high_hz, high_db)
    return out


def adsr_envelope(
    n_samples: int,
    sr: int,
    *,
    attack_ms: float = 5.0,
    decay_ms: float = 80.0,
    sustain_level: float = 0.7,
    release_ms: float = 120.0,
) -> np.ndarray:
    """Generate a smooth float64 ADSR amplitude envelope of length n_samples."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)

    a_n = max(1, int(round((max(0.0, attack_ms) / 1000.0) * sr)))
    d_n = max(0, int(round((max(0.0, decay_ms) / 1000.0) * sr)))
    r_n = max(1, int(round((max(0.0, release_ms) / 1000.0) * sr)))
    sustain = float(np.clip(sustain_level, 0.0, 1.0))

    # Scale segments proportionally if clip is shorter than A + D + R
    if a_n + d_n + r_n > n_samples:
        r_n = min(r_n, max(1, n_samples // 3))
        a_n = min(a_n, max(1, (n_samples - r_n) // 2))
        d_n = max(0, n_samples - a_n - r_n)

    s_n = max(0, n_samples - a_n - d_n - r_n)
    env = np.empty(n_samples, dtype=np.float64)
    idx = 0
    env[idx : idx + a_n] = np.linspace(0.0, 1.0, a_n, endpoint=False)
    idx += a_n
    if d_n > 0:
        env[idx : idx + d_n] = np.linspace(1.0, sustain, d_n, endpoint=False)
        idx += d_n
    if s_n > 0:
        env[idx : idx + s_n] = sustain
        idx += s_n
    end_start = env[idx - 1] if idx > 0 else sustain
    env[idx : idx + r_n] = np.linspace(end_start, 0.0, r_n, endpoint=True)
    return env


def add_event(
    buf: np.ndarray,
    sound: np.ndarray,
    at_sec: float,
    sr: int,
    *,
    gain: float = 1.0,
    pan: float = 0.0,
    wrap_loop: bool = False,
) -> None:
    """Mix a mono or stereo sound into stereo `buf` in-place at `at_sec` with equal-power panning.

    When `wrap_loop=True`, audio extending past `len(buf)` wraps seamlessly onto the start of `buf`
    so reverb tails and sustained notes form click-free bar-accurate game music loops.
    """
    if buf.ndim != 2 or buf.shape[1] != 2:
        raise ValueError("Destination buffer must be stereo with shape (frames, 2).")
    src = np.asarray(sound, dtype=np.float64)
    if src.size == 0 or buf.shape[0] == 0:
        return

    pan_clamped = float(np.clip(pan, -1.0, 1.0))
    angle = (pan_clamped + 1.0) * 0.25 * math.pi  # 0 .. pi/2
    gain_l = float(gain) * math.cos(angle) * math.sqrt(2.0) if src.ndim == 1 else float(gain)
    gain_r = float(gain) * math.sin(angle) * math.sqrt(2.0) if src.ndim == 1 else float(gain)

    if src.ndim == 1:
        stereo = np.column_stack([src * gain_l, src * gain_r])
    elif src.shape[1] == 1:
        mono = src[:, 0]
        stereo = np.column_stack([mono * gain_l, mono * gain_r])
    else:
        # Constant-power stereo balance pan
        bal_l = math.cos(angle) * math.sqrt(2.0)
        bal_r = math.sin(angle) * math.sqrt(2.0)
        stereo = np.column_stack([src[:, 0] * gain * bal_l, src[:, 1] * gain * bal_r])

    start = int(round(at_sec * sr))
    n_buf = buf.shape[0]
    n_src = stereo.shape[0]

    if start < 0:
        skip = -start
        if skip >= n_src:
            return
        stereo = stereo[skip:]
        n_src = stereo.shape[0]
        start = 0

    if not wrap_loop:
        if start >= n_buf:
            return
        end = min(n_buf, start + n_src)
        buf[start:end] += stereo[: end - start]
        return

    # Seamless modulo wrap-around into buffer length
    pos = start % n_buf
    remaining = n_src
    src_offset = 0
    while remaining > 0:
        chunk = min(remaining, n_buf - pos)
        buf[pos : pos + chunk] += stereo[src_offset : src_offset + chunk]
        pos = (pos + chunk) % n_buf
        src_offset += chunk
        remaining -= chunk


def _damped_comb(x: np.ndarray, delay_samples: int, feedback: float, damp: float) -> np.ndarray:
    """Exact O(N) block-vectorized damped comb filter (equivalent to dense Freeverb IIR)."""
    n = x.shape[0]
    if n == 0:
        return x.copy()
    d = max(1, int(delay_samples))
    g = float(np.clip(feedback, 0.0, 0.96))
    dp = float(np.clip(damp, 0.0, 0.92))
    fb_scale = g * (1.0 - dp)

    rhs_x = np.empty(n, dtype=np.float64)
    rhs_x[0] = x[0]
    if n > 1:
        rhs_x[1:] = x[1:] - dp * x[:-1]

    y = np.empty(n, dtype=np.float64)
    b_1 = np.array([1.0], dtype=np.float64)
    a_1 = np.array([1.0, -dp], dtype=np.float64)
    zi = np.array([0.0], dtype=np.float64)

    for start in range(0, n, d):
        end = min(n, start + d)
        u = rhs_x[start:end]
        if start > 0:
            u = u + fb_scale * y[start - d : end - d]
        y[start:end], zi = signal.lfilter(b_1, a_1, u, zi=zi)
    return y


def _allpass(x: np.ndarray, delay_samples: int, gain: float = 0.5) -> np.ndarray:
    """Exact O(N) block-vectorized Schroeder allpass diffuser."""
    n = x.shape[0]
    if n == 0:
        return x.copy()
    d = max(1, int(delay_samples))
    g = float(np.clip(gain, -0.85, 0.85))
    y = np.empty(n, dtype=np.float64)
    first = min(n, d)
    y[:first] = -g * x[:first]
    for start in range(d, n, d):
        end = min(n, start + d)
        y[start:end] = -g * x[start:end] + x[start - d : end - d] + g * y[start - d : end - d]
    return y


def room_reverb(
    audio: np.ndarray,
    sr: int,
    *,
    size: float = 0.5,
    mix: float = 0.25,
    damp: float = 0.45,
    predelay_ms: float = 12.0,
    tail_pad_sec: float = 0.0,
) -> np.ndarray:
    """Stereo Schroeder/Freeverb-style algorithmic room reverb.

    Args:
        audio: Mono or stereo audio array.
        sr: Sample rate in Hz.
        size: Room size / decay time control in [0.05, 0.98].
        mix: Wet mix ratio in [0.0, 1.0].
        damp: High-frequency damping in [0.0, 0.9].
        predelay_ms: Pre-delay before wet reflections begin (ms).
        tail_pad_sec: Optional extra silence appended before reverb so tail rings out cleanly.
    """
    dry = ensure_stereo(audio)
    wet_mix = float(np.clip(mix, 0.0, 1.0))
    if dry.shape[0] == 0 or wet_mix <= 1e-6:
        return dry

    if tail_pad_sec > 0:
        pad_n = int(round(tail_pad_sec * sr))
        dry = np.vstack([dry, np.zeros((pad_n, 2), dtype=np.float64)])

    sz = float(np.clip(size, 0.05, 0.98))
    feedback = 0.62 + 0.30 * sz  # 0.635 .. 0.914
    scale = sr / 44100.0

    # Classic Freeverb prime-ish delay lengths (scaled to sample rate) + stereo spread
    comb_delays_l = [int(round(d * scale)) for d in (1116, 1188, 1277, 1356, 1422, 1491)]
    comb_delays_r = [d + int(round(23 * scale)) for d in comb_delays_l]
    ap_delays_l = [int(round(d * scale)) for d in (556, 441, 341)]
    ap_delays_r = [d + int(round(19 * scale)) for d in ap_delays_l]

    mono_in = 0.5 * (dry[:, 0] + dry[:, 1])
    predelay_n = int(round((max(0.0, predelay_ms) / 1000.0) * sr))
    if predelay_n > 0 and predelay_n < mono_in.shape[0]:
        delayed = np.zeros_like(mono_in)
        delayed[predelay_n:] = mono_in[:-predelay_n]
    else:
        delayed = mono_in

    wet_l = np.zeros_like(delayed)
    wet_r = np.zeros_like(delayed)
    for dl, dr in zip(comb_delays_l, comb_delays_r, strict=True):
        wet_l += _damped_comb(delayed, dl, feedback, damp)
        wet_r += _damped_comb(delayed, dr, feedback, damp)
    wet_l /= len(comb_delays_l)
    wet_r /= len(comb_delays_r)

    for dl, dr in zip(ap_delays_l, ap_delays_r, strict=True):
        wet_l = _allpass(wet_l, dl, 0.5)
        wet_r = _allpass(wet_r, dr, 0.5)

    # Gentle highpass on wet signal to keep sub-bass clean and mud-free
    wet = np.column_stack([wet_l, wet_r])
    wet = butter_filter(wet, sr, "highpass", 120.0, order=2)

    return dry * (1.0 - wet_mix) + wet * wet_mix


def _smooth_envelope(
    levels: np.ndarray,
    sr: int,
    attack_ms: float,
    release_ms: float,
) -> np.ndarray:
    """Fast asymmetric attack/release envelope smoother on downsampled control rate."""
    n = levels.shape[0]
    if n == 0:
        return levels.copy()
    # Process control signal at ~1000 Hz block rate for speed, then linearly interpolate back
    hop = max(1, int(round(sr / 1000.0)))
    ctrl_sr = sr / hop
    n_blocks = int(math.ceil(n / hop))
    padded_len = n_blocks * hop
    if padded_len > n:
        pad_vals = np.pad(levels, (0, padded_len - n), mode="edge")
    else:
        pad_vals = levels
    block_max = np.max(pad_vals.reshape(n_blocks, hop), axis=1)

    att_coeff = math.exp(-1.0 / max(1.0, (max(0.5, attack_ms) / 1000.0) * ctrl_sr))
    rel_coeff = math.exp(-1.0 / max(1.0, (max(1.0, release_ms) / 1000.0) * ctrl_sr))

    env_blk = np.empty(n_blocks, dtype=np.float64)
    state = float(block_max[0])
    for i in range(n_blocks):
        val = float(block_max[i])
        coeff = att_coeff if val > state else rel_coeff
        state = coeff * state + (1.0 - coeff) * val
        env_blk[i] = state

    if hop == 1:
        return env_blk[:n]
    x_blk = np.arange(n_blocks, dtype=np.float64) * hop + 0.5 * hop
    x_full = np.arange(n, dtype=np.float64)
    return np.interp(x_full, x_blk, env_blk)


def rms_compress(
    audio: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -20.0,
    ratio: float = 3.0,
    attack_ms: float = 10.0,
    release_ms: float = 120.0,
    makeup_db: float = 0.0,
    knee_db: float = 6.0,
) -> np.ndarray:
    """Stereo-linked soft-knee RMS dynamic range compressor."""
    arr = ensure_stereo(audio)
    r_eff = max(1.0, float(ratio))
    if arr.shape[0] == 0 or r_eff <= 1.001:
        if abs(float(makeup_db)) > 1e-4:
            return arr * (10.0 ** (float(makeup_db) / 20.0))
        return arr

    # 10ms RMS power window via boxcar filter
    win = max(1, int(round(0.01 * sr)))
    power = 0.5 * (arr[:, 0] ** 2 + arr[:, 1] ** 2)
    rms = np.sqrt(np.maximum(ndimage.uniform_filter1d(power, size=win, mode="nearest"), 1e-18))
    env = _smooth_envelope(rms, sr, attack_ms=attack_ms, release_ms=release_ms)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))

    t_db = float(threshold_db)
    w_db = max(0.0, float(knee_db))
    slope = 1.0 - (1.0 / r_eff)
    if w_db > 1e-6:
        half_w = 0.5 * w_db
        delta = env_db - t_db
        in_knee = (delta > -half_w) & (delta < half_w)
        above = delta >= half_w
        gain_reduction_db = np.zeros_like(env_db)
        gain_reduction_db[in_knee] = slope * ((delta[in_knee] + half_w) ** 2) / (2.0 * w_db)
        gain_reduction_db[above] = slope * delta[above]
    else:
        gain_reduction_db = np.maximum(0.0, env_db - t_db) * slope

    gain_lin = 10.0 ** ((float(makeup_db) - gain_reduction_db) / 20.0)
    return arr * gain_lin[:, None]


def deharsh_highband(
    audio: np.ndarray,
    sr: int,
    *,
    amount: float = 0.5,
    low_hz: float = 2800.0,
    high_hz: float = 9500.0,
) -> np.ndarray:
    """Dynamic high-band de-harsher / de-esser targeting 2.8k–9.5k piercing spikes.

    Attenuates ONLY the harsh upper-mid/high presence band when sharp transients spike,
    leaving low-end warmth, midrange body, and gentle passages completely untouched.
    """
    arr = ensure_stereo(audio)
    amt = float(np.clip(amount, 0.0, 1.0))
    if arr.shape[0] == 0 or amt < 1e-4 or sr < 8000:
        return arr

    hi_cut = min(float(high_hz), 0.45 * float(sr))
    lo_cut = min(float(low_hz), hi_cut - 200.0)
    if lo_cut <= 100.0 or hi_cut <= lo_cut + 100.0:
        return arr

    if arr.shape[0] > 64:
        # Zero-phase Butterworth bandpass prevents crossover phase cancellation/comb-filtering
        # when subtracting the dynamically attenuated upper-mid presence band from the full mix.
        nyq = 0.5 * float(sr)
        sos = signal.butter(2, [lo_cut / nyq, hi_cut / nyq], btype="bandpass", output="sos")
        band_sig = signal.sosfiltfilt(sos, arr, axis=0)
    else:
        band_sig = butter_filter(arr, sr, "bandpass", lo_cut, high_hz=hi_cut, order=2)

    # Fast 5ms RMS detector with crisp 3ms attack / 65ms release
    win = max(1, int(round(0.005 * sr)))
    power = 0.5 * (band_sig[:, 0] ** 2 + band_sig[:, 1] ** 2)
    rms = np.sqrt(np.maximum(ndimage.uniform_filter1d(power, size=win, mode="nearest"), 1e-18))
    env = _smooth_envelope(rms, sr, attack_ms=3.0, release_ms=65.0)
    band_db = 20.0 * np.log10(np.maximum(env, 1e-12))

    thresh_db = -14.0 - 20.0 * amt
    ratio = 2.0 + 6.0 * amt
    w_db = 6.0
    half_w = 0.5 * w_db
    slope = 1.0 - (1.0 / ratio)
    delta = band_db - thresh_db
    in_knee = (delta > -half_w) & (delta < half_w)
    above = delta >= half_w
    gr_db = np.zeros_like(band_db)
    gr_db[in_knee] = slope * ((delta[in_knee] + half_w) ** 2) / (2.0 * w_db)
    gr_db[above] = slope * delta[above]
    gr_db = np.minimum(gr_db, 12.0 * amt)

    band_gain = 10.0 ** (-gr_db / 20.0)
    return arr - band_sig * (1.0 - band_gain)[:, None]


def mono_below_hz(
    audio: np.ndarray,
    sr: int,
    *,
    cutoff_hz: float = 90.0,
    side_attenuation: float = 0.85,
) -> np.ndarray:
    """Zero-phase M/S sub-bass mono centering below `cutoff_hz` for tighter low-end translation.

    Attenuates stereo Side energy only below `cutoff_hz` using zero-phase Butterworth filtering
    so upper-bass, mids, and wide stereo highs remain completely untouched.
    """
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] <= 64 or sr <= 0:
        return arr.copy()
    cut = max(25.0, min(float(cutoff_hz), 0.35 * float(sr)))
    atten = float(np.clip(side_attenuation, 0.0, 1.0))
    if atten <= 1e-4:
        return arr.copy()

    mid = 0.5 * (arr[:, 0] + arr[:, 1])
    side = 0.5 * (arr[:, 0] - arr[:, 1])
    sos = signal.butter(2, cut / (0.5 * float(sr)), btype="lowpass", output="sos")
    side_low = signal.sosfiltfilt(sos, side)
    side_clean = side - atten * side_low
    return np.column_stack([mid + side_clean, mid - side_clean])


def envelope_duck(
    bed: np.ndarray,
    guide: np.ndarray,
    sr: int,
    *,
    duck_db: float = -6.0,
    threshold_db: float = -35.0,
    attack_ms: float = 25.0,
    release_ms: float = 220.0,
) -> np.ndarray:
    """Smoothly duck `bed` beneath active `guide` track energy (e.g. BGM under dialogue/SFX)."""
    bed_st = ensure_stereo(bed)
    guide_st = ensure_stereo(guide)
    n = bed_st.shape[0]
    if n == 0:
        return bed_st

    g_len = min(n, guide_st.shape[0])
    guide_lvl = np.zeros(n, dtype=np.float64)
    guide_lvl[:g_len] = np.max(np.abs(guide_st[:g_len]), axis=1)

    env = _smooth_envelope(guide_lvl, sr, attack_ms=attack_ms, release_ms=release_ms)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))
    # Smooth 12 dB soft knee above threshold
    depth = np.clip((env_db - threshold_db) / 12.0, 0.0, 1.0)
    gain_db = float(duck_db) * depth
    gain_lin = 10.0 ** (gain_db / 20.0)
    return bed_st * gain_lin[:, None]


def measure_true_peak_dbtp(audio: np.ndarray, sr: int, *, oversample: int = 4) -> float | None:
    """Measure ITU-R BS.1770-style inter-sample True Peak (dBTP) via 4x polyphase oversampling."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0 or sr <= 0:
        return None
    if arr.ndim == 1:
        arr = arr[:, None]
    if oversample > 1 and arr.shape[0] >= 16:
        up = signal.resample_poly(arr, oversample, 1, axis=0)
        peak_lin = float(np.max(np.abs(up)))
    else:
        peak_lin = float(np.max(np.abs(arr)))
    if peak_lin <= 1e-12:
        return None
    return round(float(20.0 * math.log10(peak_lin)), 2)


def true_peak_limit(
    audio: np.ndarray,
    sr: int,
    *,
    ceiling_dbtp: float = -1.0,
    lookahead_ms: float = 5.0,
    release_ms: float = 65.0,
    oversample: int = 4,
) -> np.ndarray:
    """4x oversampled, delay-compensated look-ahead True-Peak brickwall limiter.

    Guarantees output inter-sample True Peak <= ceiling_dbtp while keeping quiet passages intact.
    """
    was_1d = audio.ndim == 1
    orig_channels = 1 if was_1d else audio.shape[1]
    arr = ensure_stereo(audio)
    n = arr.shape[0]
    if n == 0:
        return audio.copy()

    ceiling_lin = 10.0 ** (float(ceiling_dbtp) / 20.0)
    # Fast early exit if already safely below ceiling
    pre_tp = measure_true_peak_dbtp(arr, sr, oversample=oversample)
    if pre_tp is not None and pre_tp <= ceiling_dbtp:
        if was_1d:
            return arr[:, 0]
        return arr[:, :orig_channels]

    os_factor = max(1, int(oversample))
    os_sr = sr * os_factor
    up = signal.resample_poly(arr, os_factor, 1, axis=0) if os_factor > 1 else arr.copy()

    # Lookahead peak hold (delay-compensated via centered maximum filter!)
    la_samples = max(3, int(round((max(1.0, lookahead_ms) / 1000.0) * os_sr)))
    if la_samples % 2 == 0:
        la_samples += 1
    inst_peak = np.max(np.abs(up), axis=1)
    held_peak = ndimage.maximum_filter1d(inst_peak, size=la_samples, mode="nearest")

    # Smooth release without sacrificing attack protection
    rel_env = _smooth_envelope(
        held_peak,
        os_sr,
        attack_ms=max(0.5, lookahead_ms * 0.35),
        release_ms=release_ms,
    )
    peak_env = np.maximum(held_peak, rel_env)

    # Required gain curve smoothed slightly across half-lookahead for clean transients
    raw_gain = np.minimum(1.0, ceiling_lin / np.maximum(peak_env, 1e-12))
    smooth_win = max(3, la_samples // 2)
    gain_curve = ndimage.uniform_filter1d(raw_gain, size=smooth_win, mode="nearest")
    gain_curve = np.minimum(gain_curve, raw_gain)

    limited_up = up * gain_curve[:, None]
    out = (
        signal.resample_poly(limited_up, 1, os_factor, axis=0)[:n]
        if os_factor > 1
        else limited_up[:n]
    )

    # Final true-peak safety trim (handles tiny polyphase filter overshoot <= 0.1 dB)
    post_tp = measure_true_peak_dbtp(out, sr, oversample=os_factor)
    if post_tp is not None and post_tp > ceiling_dbtp:
        trim_lin = 10.0 ** ((ceiling_dbtp - post_tp - 0.05) / 20.0)
        out = out * trim_lin

    if was_1d:
        return out[:, 0]
    if orig_channels == 1:
        return out[:, :1]
    return out


def measure_crest_factor_db(audio: np.ndarray) -> float | None:
    """Measure peak-to-RMS dynamic range (crest factor) in dB."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return None
    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(np.square(arr))))
    if peak <= 1e-12 or rms <= 1e-12:
        return None
    return round(float(20.0 * math.log10(peak / rms)), 2)


def measure_band_energies_db(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Compute RMS energy (dBFS) across 6 perceptual frequency bands for agent EQ diagnostics."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0 or sr <= 0:
        return {}
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
    n = mono.shape[0]
    if n < 32:
        return {}

    # Windowed rFFT normalized for Parseval energy conservation
    window = np.hanning(n)
    win_norm = float(np.sqrt(np.mean(window**2))) or 1.0
    spec = np.fft.rfft(mono * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    # One-sided power spectrum density normalized so full-scale sine ~ -3 dBFS
    mag_sq = (np.abs(spec) / (n * win_norm)) ** 2
    if mag_sq.size > 2:
        mag_sq[1:-1] *= 2.0

    energies: dict[str, float] = {}
    nyq = 0.5 * sr
    for name, f_lo, f_hi in SPECTRAL_BANDS_HZ:
        if f_lo >= nyq:
            continue
        hi_eff = min(f_hi, nyq)
        mask = (freqs >= f_lo) & (freqs < hi_eff)
        if not np.any(mask):
            energies[name] = -100.0
            continue
        band_power = float(np.sum(mag_sq[mask]))
        band_rms = math.sqrt(max(band_power, 1e-20))
        energies[name] = round(max(-100.0, 20.0 * math.log10(band_rms)), 1)
    return energies
