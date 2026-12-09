"""Commercial-safe audio DSP building blocks (EQ, filters, reverb, dynamics, True-Peak, QA)."""

from __future__ import annotations

from soundforge.synth.dsp_ops import (
    SPECTRAL_BANDS_HZ,
    add_event,
    adsr_envelope,
    apply_3band_eq,
    biquad_eq_filter,
    butter_filter,
    ensure_stereo,
    envelope_duck,
    measure_band_energies_db,
    measure_crest_factor_db,
    measure_true_peak_dbtp,
    rms_compress,
    room_reverb,
    true_peak_limit,
)

__all__ = [
    "SPECTRAL_BANDS_HZ",
    "add_event",
    "adsr_envelope",
    "apply_3band_eq",
    "biquad_eq_filter",
    "butter_filter",
    "ensure_stereo",
    "envelope_duck",
    "measure_band_energies_db",
    "measure_crest_factor_db",
    "measure_true_peak_dbtp",
    "rms_compress",
    "room_reverb",
    "true_peak_limit",
]
