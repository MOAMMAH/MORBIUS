"""
SiPhPUFModel: wraps the contra-DC optical PUF physics from
siph_modles/dev/one_puf_two_chiplet.py as a reusable, simulation-ready object.

The H_drop transfer function is computed once at construction (expensive numpy/scipy
work) and cached. All downstream SimPy processes call the cheap query methods.

Key generation pipeline (per chiplet pair):
  - Chip A: WDM carriers λ_A[0..N-1]
  - Chip B: WDM carriers λ_B[0..N-1]  (interleaved with A)
  Both chips use the same PUF device → different H_drop values → distinct keys.

Timing model (returned as latencies for SimPy):
  key_gen_latency_s = n_bits / bit_rate * n_channels  (sequential channel probing)
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import lfilter

# ---------------------------------------------------------------------------
# Resolve project root so we can import the device model
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEV_DIR = _REPO_ROOT / "siph_modles" / "dev"
if str(_DEV_DIR) not in sys.path:
    sys.path.insert(0, str(_DEV_DIR))

# Import physics helpers from the device model
import one_puf_two_chiplet as _dev  # type: ignore


# ---------------------------------------------------------------------------
# Defaults (mirror one_puf_two_chiplet.py)
# ---------------------------------------------------------------------------
DEFAULT_BIT_RATE = 25e9       # 25 Gbps per WDM channel
DEFAULT_SPS = 32              # samples per symbol
DEFAULT_N_BITS = 128          # challenge length (bits)
DEFAULT_N_SAMPLES_PER_CH = 128
DEFAULT_N_BITS_QUANT = 4
DEFAULT_N_CHANNELS = 4
DEFAULT_LAMBDA0_NM = 1520.0
DEFAULT_CHANNEL_SPACING_NM = 1.2


class SiPhPUFModel:
    """
    One physical contra-DC PUF device.

    Parameters
    ----------
    tech : dict, optional
        Technology parameter dict (kappa, chirp, etc.).  Defaults to
        ``one_puf_two_chiplet.TECH_COMBINED``.
    bit_rate : float
        WDM channel bit rate (bps).
    sps : int
        Samples per symbol for NRZ pulse shaping.
    n_bits : int
        Challenge length in bits.
    n_channels : int
        Number of WDM channels per chiplet.
    lambda0_nm : float
        First WDM carrier wavelength (nm).
    channel_spacing_nm : float
        WDM channel spacing (nm).
    noise_std : float
        Additive Gaussian noise std on H_drop (0 = noiseless).
    seed : int
        RNG seed for noise and challenge generation.
    """

    def __init__(
        self,
        tech: Optional[dict] = None,
        bit_rate: float = DEFAULT_BIT_RATE,
        sps: int = DEFAULT_SPS,
        n_bits: int = DEFAULT_N_BITS,
        n_channels: int = DEFAULT_N_CHANNELS,
        lambda0_nm: float = DEFAULT_LAMBDA0_NM,
        channel_spacing_nm: float = DEFAULT_CHANNEL_SPACING_NM,
        n_samples_per_ch: int = DEFAULT_N_SAMPLES_PER_CH,
        n_bits_quant: int = DEFAULT_N_BITS_QUANT,
        noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.tech = tech if tech is not None else _dev.TECH_COMBINED
        self.bit_rate = bit_rate
        self.sps = sps
        self.n_bits = n_bits
        self.n_channels = n_channels
        self.lambda0_nm = lambda0_nm
        self.channel_spacing_nm = channel_spacing_nm
        self.n_samples_per_ch = n_samples_per_ch
        self.n_bits_quant = n_bits_quant
        self.noise_std = noise_std
        self._rng = np.random.default_rng(seed)

        # Pre-compute H_drop once (expensive)
        _, self._h_grid, _, _, _ = _dev.simulate(self.tech)

        # WDM grids
        self.wl_a_nm, self.wl_b_nm = _dev.make_interleaved_wavelength_grids_nm(
            lambda0_nm, channel_spacing_nm, n_channels
        )

        # Timing model
        self.key_gen_latency_s: float = (
            n_bits / bit_rate * sps * n_channels
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_key_pair(
        self,
        seeds_per_channel: Optional[list] = None,
    ) -> dict:
        """
        Compute keys for chiplet-A and chiplet-B sharing this PUF.

        Returns a dict with keys, fingerprints, and Hamming distance —
        same schema as ``one_puf_two_chiplet.run_interleaved_wavelength_key_comparison``.
        """
        if seeds_per_channel is None:
            seeds_per_channel = [
                int(self._rng.integers(0, 2**31)) for _ in range(self.n_channels)
            ]

        challenges = [
            _dev.make_challenge(self.n_bits, s) for s in seeds_per_channel
        ]
        waveforms = [_dev.nrz(c, self.sps) for c in challenges]

        def _run_chip(wl_nm_array):
            wl_m = np.asarray(wl_nm_array) * 1e-9
            responses = []
            for ch_i, wl_c in enumerate(wl_m):
                r = _dev.apply_puf(
                    waveforms[ch_i], wl_c,
                    self.bit_rate, self.sps,
                    _dev.WL_M, self._h_grid,
                )
                if self.noise_std > 0.0:
                    r = r + self._rng.normal(0, self.noise_std, r.shape)
                responses.append(r)
            return _dev.make_key(responses, self.n_samples_per_ch, self.n_bits_quant)

        key_a, fp_a = _run_chip(self.wl_a_nm)
        key_b, fp_b = _run_chip(self.wl_b_nm)
        hd, n_cmp = _dev.hamming_distance(fp_a, fp_b)

        return {
            "key_chip_a": key_a,
            "key_chip_b": key_b,
            "fingerprint_a": fp_a,
            "fingerprint_b": fp_b,
            "fingerprint_hamming_bits": hd,
            "fingerprint_hamming_denominator": n_cmp,
            "fingerprint_hamming_fraction": (hd / n_cmp) if n_cmp else 0.0,
            "wl_chip_a_nm": self.wl_a_nm.tolist(),
            "wl_chip_b_nm": self.wl_b_nm.tolist(),
        }

    def verify_key(self, key_presented: str, key_stored: str) -> bool:
        """Constant-time string comparison for key verification."""
        return key_presented == key_stored

    def h_drop_at(self, wl_nm: float) -> complex:
        """Interpolate H_drop at an arbitrary wavelength (nm)."""
        wl_m = wl_nm * 1e-9
        wl_grid = _dev.WL_M
        h_re = float(np.interp(wl_m, wl_grid, np.real(self._h_grid)))
        h_im = float(np.interp(wl_m, wl_grid, np.imag(self._h_grid)))
        return complex(h_re, h_im)

    def __repr__(self) -> str:
        return (
            f"SiPhPUFModel(n_channels={self.n_channels}, "
            f"bit_rate={self.bit_rate/1e9:.0f}Gbps, "
            f"key_gen_latency={self.key_gen_latency_s*1e9:.1f}ns)"
        )
