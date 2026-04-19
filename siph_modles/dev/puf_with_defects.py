"""
WDM Optical PUF — Contra-DC with Fabrication Defects
=====================================================

Root physics (from jax_modle_puf.py):
  The uniform contra-DC uses  C = expm(S1·L) @ expm(S2·L)  which is a
  closed-form analytical result for a perfectly uniform grating.
  That form is NOT composable into sections — you cannot split L into
  pieces and chain it, which is why a naïve piecewise version gives a
  flat H_drop.

  Instead we use the proper COUPLED-MODE THEORY (CMT) 4×4 differential
  equation, whose transfer matrix  T = expm(M·dL)  IS composable:
      T_total = T_{N-1} @ … @ T_0   (piecewise, via lax.scan)

  The CMT matrix for the contra-DC (slow-envelope form):

        [  -j·δ1    0      -j·κ11  -j·κ12 ]
   M =  [   0      -j·δ2  -j·κ12  -j·κ22 ]
        [  +j·κ11  +j·κ12  +j·δ1   0     ]
        [  +j·κ12  +j·κ22   0      +j·δ2 ]

  where  δ_i = β_i − π/Λ  (detuning from Bragg, complex — includes loss).

  State vector: [A_f1, A_f2, A_b1, A_b2]
    A_f  = slowly-varying forward envelopes (in WG1 and WG2)
    A_b  = slowly-varying backward envelopes (counter-propagating)

  Boundary-value problem (input at z=0, no back-injection at z=L):
    a_b(L) = 0
    → a_b(0) = −T_bb⁻¹ · T_bf · a_f(0)   (drop-port amplitude)

Two classes of fabrication defect (per chip, from a unique seed):

  1. Corrugation-depth disorder (Δw noise)
     Each section gets a κ-scale drawn from a spatially correlated
     Gaussian with σ ≈ 5–7 %.  κ ∝ Δw so Δw roughness directly
     maps to section-by-section κ variation.
     Affects: coupling coefficients κ only.

  2. Void holes in the waveguide core
     Small pits/voids (e.g. from resist residue, EBL proximity dose,
     or etch loading) locally reduce the waveguide effective index.
     A hole section has Δneff < 0 (air/void replaces core material),
     which shifts the local propagation constant β → detuning δ.
     The grating corrugations are still present so κ is UNCHANGED.
     Affects: propagation constant β (and thus detuning δ = β−π/Λ) only.

All chips share the same nominal neff; disorder alone makes each
chip's H_drop(λ) unique and chaotic.

Requires: numpy scipy matplotlib jax jaxlib
"""

import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm as jax_expm

jax.config.update("jax_enable_x64", True)

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter

C_LIGHT   = 3e8
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"


# ─────────────────────────────────────────────────────────────────
# 1.  CMT transfer matrix for one section  (composable, JAX)
# ─────────────────────────────────────────────────────────────────

def _cmt_matrix(wl, n1_0, n2_0, ng1, ng2, wl0,
                kappa11, kappa12, kappa22,
                loss_dBcm, Lambda):
    """
    4×4 CMT matrix M for one infinitesimal contra-DC section.
    T_section = expm(M · dL)  is composable across sections.

    State vector order: [A_f1, A_f2, A_b1, A_b2]
      A_f = forward slow envelopes (WG1, WG2)
      A_b = backward slow envelopes (WG1, WG2)
    """
    # — same neff dispersion as jax_modle_puf.py ──────────────────
    alpha = loss_dBcm * 100.0 / (20.0 * jnp.log10(jnp.e))
    n1    = n1_0 - (ng1 - n1_0) / wl0 * (wl - wl0)
    n2    = n2_0 - (ng2 - n2_0) / wl0 * (wl - wl0)
    beta1 = 2.0 * jnp.pi * n1 / wl - 1j * alpha
    beta2 = 2.0 * jnp.pi * n2 / wl - 1j * alpha

    # Detuning from Bragg condition
    K  = jnp.pi / Lambda
    d1 = beta1 - K          # complex (includes loss)
    d2 = beta2 - K

    # 4×4 CMT matrix (see module docstring)
    M = jnp.array([
        [-1j*d1,    0,        -1j*kappa11,  -1j*kappa12],
        [ 0,       -1j*d2,    -1j*kappa12,  -1j*kappa22],
        [+1j*kappa11, +1j*kappa12,  +1j*d1,  0         ],
        [+1j*kappa12, +1j*kappa22,   0,     +1j*d2     ],
    ], dtype=jnp.complex128)
    return M


# ─────────────────────────────────────────────────────────────────
# 2.  Disordered H_drop at one wavelength  (JAX — lax.scan)
# ─────────────────────────────────────────────────────────────────

def H_drop_defect_scalar(wl,
                         n1_0, n2_0, ng1, ng2, wl0,
                         kappa11, kappa12, kappa22,
                         loss_dBcm, Lambda, L,
                         ka1, ka2,
                         kappa_scales, delta_n_holes):
    """
    Drop-port complex amplitude for one wavelength using the piecewise CMT.

    kappa_scales  : (N_sections,) — κ multiplier from Δw disorder (~1.0 nominal)
                    Scales the coupling off-diagonal blocks of M.

    delta_n_holes : (N_sections,) — local neff perturbation from void holes (≤ 0)
                    Shifts β₁, β₂ → changes detuning δ = β − π/Λ in that section.
                    κ is UNCHANGED (corrugations still present).
    """
    N_sec = kappa_scales.shape[0]
    dL    = L / N_sec
    K     = jnp.pi / Lambda
    alpha = loss_dBcm * 100.0 / (20.0 * jnp.log10(jnp.e))

    # Nominal propagation constants (used as base — holes add delta_n on top)
    n1_nom = n1_0 - (ng1 - n1_0) / wl0 * (wl - wl0)
    n2_nom = n2_0 - (ng2 - n2_0) / wl0 * (wl - wl0)

    def step(T_acc, args):
        ka_scale, dn_hole = args

        # ── Detuning: holes shift neff → β → δ (κ unchanged) ─────
        # Each waveguide gets the same void-induced neff reduction
        # (symmetric — hole spans both waveguide ridges at that position)
        n1_loc  = n1_nom + dn_hole
        n2_loc  = n2_nom + dn_hole
        beta1   = 2.0 * jnp.pi * n1_loc / wl - 1j * alpha
        beta2   = 2.0 * jnp.pi * n2_loc / wl - 1j * alpha
        d1      = beta1 - K
        d2      = beta2 - K

        # ── Coupling: scaled by local Δw, unaffected by holes ─────
        k11 = kappa11 * ka_scale
        k12 = kappa12 * ka_scale
        k22 = kappa22 * ka_scale

        M_sec = jnp.array([
            [-1j*d1,   0,       -1j*k11,  -1j*k12],
            [ 0,      -1j*d2,   -1j*k12,  -1j*k22],
            [+1j*k11, +1j*k12,  +1j*d1,   0      ],
            [+1j*k12, +1j*k22,   0,       +1j*d2 ],
        ], dtype=jnp.complex128)

        T_sec = jax_expm(M_sec * dL)
        return T_acc @ T_sec, None

    I4   = jnp.eye(4, dtype=jnp.complex128)
    T, _ = jax.lax.scan(step, I4, (kappa_scales, delta_n_holes))

    # ── Boundary-value problem ────────────────────────────────────
    # a_f(0) = [ka1, ka2]  (forward input),  a_b(L) = [0, 0]
    # T in block form [T_ff T_fb ; T_bf T_bb]:
    #   T_bf · a_f(0) + T_bb · a_b(0) = 0
    #   → a_b(0) = −T_bb⁻¹ · T_bf · a_f(0)
    T_bf = T[2:4, 0:2]
    T_bb = T[2:4, 2:4]
    a_f0 = jnp.array([ka1, ka2], dtype=jnp.complex128)
    a_b0 = -jnp.linalg.solve(T_bb, T_bf @ a_f0)

    P_in = ka1**2 + ka2**2
    Td   = jnp.clip(
        (jnp.abs(a_b0[0])**2 + jnp.abs(a_b0[1])**2) / P_in, 0.0, 1.0
    )
    return jnp.sqrt(Td) * jnp.exp(1j * jnp.angle(a_b0[0] + a_b0[1]))


# vmap over wavelength; both defect arrays stay fixed per chip
_N_SCALAR = 15   # 14 scalar device params + 2 per-section arrays (not scalar)
_H_defect_batch = jax.jit(
    jax.vmap(H_drop_defect_scalar, in_axes=(0,) + (None,) * _N_SCALAR)
)


def H_drop_defect_array(wl_arr, kappa_scales_jax, delta_n_holes_jax, **kw):
    """Vectorised H_drop(λ) for a disordered chip."""
    wl_j = jnp.asarray(wl_arr, dtype=jnp.float64)
    return np.asarray(_H_defect_batch(
        wl_j,
        kw["n1_0"], kw["n2_0"],
        kw["ng1"],  kw["ng2"],  kw["wl0"],
        kw["kappa11"], kw["kappa12"], kw["kappa22"],
        kw["loss_dBcm"], kw["Lambda"], kw["L"],
        kw["ka1"], kw["ka2"],
        kappa_scales_jax, delta_n_holes_jax,
    ))


# ─────────────────────────────────────────────────────────────────
# 3.  Apply PUF in frequency domain
# ─────────────────────────────────────────────────────────────────

def apply_puf_defect(baseband_wfm, wl_carrier, bit_rate, sps,
                     puf_kw, kappa_scales_jax, delta_n_holes_jax):
    """Convolve baseband signal with disordered H_drop(λ) via FFT."""
    N    = len(baseband_wfm)
    FS   = bit_rate * sps
    f_bb = np.fft.fftfreq(N, d=1.0 / FS)
    wl_optical = jnp.asarray(C_LIGHT / (C_LIGHT / wl_carrier + f_bb))
    H = _H_defect_batch(
        wl_optical,
        puf_kw["n1_0"], puf_kw["n2_0"],
        puf_kw["ng1"],  puf_kw["ng2"],  puf_kw["wl0"],
        puf_kw["kappa11"], puf_kw["kappa12"], puf_kw["kappa22"],
        puf_kw["loss_dBcm"], puf_kw["Lambda"], puf_kw["L"],
        puf_kw["ka1"], puf_kw["ka2"],
        kappa_scales_jax, delta_n_holes_jax,
    )
    Xf = jnp.fft.fft(jnp.asarray(baseband_wfm, dtype=jnp.float64))
    return np.asarray(jnp.real(jnp.fft.ifft(Xf * H)))


# ─────────────────────────────────────────────────────────────────
# 4.  Per-chip defect profile  (NumPy — not JAX-traced)
# ─────────────────────────────────────────────────────────────────

def make_hole_mask(N_sections, p_hole, global_seed=0xF1ED):
    """
    Fixed hole positions shared by ALL chips — same physical defect locations
    on every die (e.g. a reticle-level mask imperfection or systematic e-beam
    stitching error at known positions along the grating).

    Returns a boolean array of length N_sections.
    """
    rng = np.random.default_rng(global_seed)
    return rng.random(N_sections) < p_hole


def make_defect_profile(chip_seed, hole_mask,
                        sigma_dw=0.0,
                        delta_n_hole_min=-0.001,
                        delta_n_hole_max=-0.08,
                        sigma_neff=0.009,
                        corr_len=5,
                        hole_strength_cv=0.0):
    """
    Generate per-chip disorder.

    hole_mask  (N_sections,) bool  — SHARED across chips (same positions).
    Per chip, a baseline hole strength is drawn uniformly in
    [min(Δn_min,Δn_max), max(...)].  If hole_strength_cv > 0, each hole site
    multiplies that by Normal(1, hole_strength_cv) (then clips to the same
    interval) so void depth varies along the grating within a die.

      delta_n_hole_min : smallest impact  (≈ 0 → barely any phase shift)
      delta_n_hole_max : largest impact   (negative; e.g. −0.08 → ~1–3 nm
                         effective spectral shift depending on hole count)

    kappa_scales  (N_sections,) float64
      Δw disorder, off by default (sigma_dw=0).  Kept for completeness.

    dn_global (float, float)
      Die-to-die passband shift, clipped at ±1.5σ.
    """
    N_sections = len(hole_mask)
    rng = np.random.default_rng(chip_seed)

    # ── Δw disorder → kappa_scales  (disabled by default) ────────
    if sigma_dw > 0.0:
        white  = rng.normal(0.0, sigma_dw, N_sections + corr_len)
        kernel = np.ones(corr_len) / corr_len
        dw     = np.convolve(white, kernel, mode='valid')[:N_sections]
    else:
        dw = np.zeros(N_sections)
    kappa_scales = (1.0 + dw).astype(np.float64)

    # ── Hole strength — same positions, chip-unique magnitude ─────
    # Draw one scalar strength per chip from the adjustable range.
    # delta_n_hole_min/max are by *impact* (weakest … strongest), so both
    # may be negative with min > max algebraically; numpy needs low < high.
    lo = min(delta_n_hole_min, delta_n_hole_max)
    hi = max(delta_n_hole_min, delta_n_hole_max)
    chip_hole_strength = float(rng.uniform(lo, hi))
    if hole_strength_cv > 0.0:
        rel = rng.normal(1.0, hole_strength_cv, N_sections)
        raw = chip_hole_strength * rel
        delta_n_holes = np.where(hole_mask, np.clip(raw, lo, hi), 0.0).astype(np.float64)
    else:
        delta_n_holes = np.where(hole_mask, chip_hole_strength, 0.0).astype(np.float64)

    # ── Global die-to-die neff offset ─────────────────────────────
    clip = 1.5 * sigma_neff
    dn1_global = float(np.clip(rng.normal(0.0, sigma_neff), -clip, clip))
    dn2_global = float(np.clip(rng.normal(0.0, sigma_neff), -clip, clip))

    return kappa_scales, delta_n_holes, dn1_global, dn2_global


# ─────────────────────────────────────────────────────────────────
# 5.  Challenge, fingerprint, key  (identical to jax_modle_puf.py)
# ─────────────────────────────────────────────────────────────────

def make_challenge(n_bits, seed):
    return np.random.default_rng(seed).integers(0, 2, n_bits).astype(float)


def nrz(bits, sps):
    raw  = np.repeat(bits * 2 - 1, sps).astype(float)
    span = 6; beta = 0.3
    t    = np.arange(-span*sps//2, span*sps//2 + 1) / sps
    den  = 1 - (2*beta*t)**2; den[np.abs(den) < 1e-6] = 1e-6
    rc   = np.sinc(t) * np.cos(np.pi*beta*t) / den; rc /= rc.sum()
    return lfilter(rc, [1.0], raw)


def extract_fingerprint(wfm, n_samples):
    idx = np.linspace(0, len(wfm)-1, n_samples, dtype=int)
    return wfm[idx]


def quantize(samples, n_bits_quant=4):
    lo, hi = samples.min(), samples.max()
    return quantize_with_bounds(samples, lo, hi, n_bits_quant)


def quantize_with_bounds(samples, lo, hi, n_bits_quant=4):
    """Quantize using a fixed (lo, hi) range; values are clipped into [0, 1] before binning."""
    if hi == lo:
        hi = lo + 1e-9
    norm = np.clip((samples - lo) / (hi - lo), 0.0, 1.0)
    lvls = int(2**n_bits_quant)
    q = np.clip(np.floor(norm * lvls), 0, lvls - 1).astype(int)
    bits = np.unpackbits(q.astype(np.uint8).reshape(-1, 1), axis=1)[:, -n_bits_quant:]
    return bits.flatten()


def fingerprint_global_bounds(responses_by_chip, chip_order, n_samples):
    """One (lo, hi) per channel index, taken over all listed chips (same measurement span)."""
    n_ch = len(responses_by_chip[chip_order[0]])
    bounds = []
    for ch in range(n_ch):
        blocks = [
            extract_fingerprint(responses_by_chip[name][ch], n_samples)
            for name in chip_order
        ]
        cat = np.concatenate(blocks)
        lo, hi = float(cat.min()), float(cat.max())
        if hi == lo:
            hi = lo + 1e-9
        bounds.append((lo, hi))
    return bounds


def make_key(all_responses, n_samples=128, n_bits_quant=4):
    parts = [quantize(extract_fingerprint(r, n_samples), n_bits_quant)
             for r in all_responses]
    fp = np.concatenate(parts)
    n_bytes = len(fp) // 8
    fp_bytes = np.packbits(fp[:n_bytes * 8]).tobytes()
    return hashlib.sha256(fp_bytes).hexdigest(), fp


def make_key_global(all_responses, bounds_per_ch, n_samples=128, n_bits_quant=4):
    """Same as make_key but each channel uses shared (lo, hi) from all dies."""
    parts = [
        quantize_with_bounds(
            extract_fingerprint(r, n_samples),
            bounds_per_ch[ch][0],
            bounds_per_ch[ch][1],
            n_bits_quant,
        )
        for ch, r in enumerate(all_responses)
    ]
    fp = np.concatenate(parts)
    n_bytes = len(fp) // 8
    fp_bytes = np.packbits(fp[:n_bytes * 8]).tobytes()
    return hashlib.sha256(fp_bytes).hexdigest(), fp


def hamming_distance(a, b):
    n = min(len(a), len(b))
    return int(np.sum(a[:n] != b[:n])), n


# ─────────────────────────────────────────────────────────────────
# 6.  Main simulation
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Signal parameters ─────────────────────────────────────────
    BIT_RATE = 25e9
    SPS      = 32
    N_BITS   = 128

    # Carriers: span Bragg neighbourhood + sidelobe so |H(λ)| differs a lot
    # chip-to-chip (steep slopes + high sidelobe contrast → higher HD).
    # (Tight 1505–1511 nm clustering made spectra too similar across chips.)
    WDM = np.array([1514e-9, 1518e-9, 1521e-9, 1530e-9])
    SEEDS = [42, 137, 256, 999]

    N_SAMPLES_PER_CH = 128
    N_BITS_QUANT     = 4

    # ── Device parameters ─────────────────────────────────────────
    # kappa12 increased and L extended to sharpen the passband and raise
    # sidelobe extinction — taller sidelobes give more H_drop dynamic range
    # at carriers placed there, amplifying inter-chip differences.
    PUF_COMMON = dict(
        ng1=3.65, ng2=3.55, wl0=1.521e-6,
        kappa11=5000., kappa12=22000., kappa22=6200.,
        loss_dBcm=3.0, Lambda=300e-9, L=310e-6,
        ka1=0.99, ka2=0.14,
    )

    # ── Defect parameters ─────────────────────────────────────────
    # Hole positions are FIXED (same on every chip) — only the per-chip
    # hole strength varies.  Range [DELTA_N_MIN, DELTA_N_MAX] is the key knob:
    #   DELTA_N_MIN ≈ 0      → weakest chip: holes barely affect β
    #   DELTA_N_MAX ≈ −0.08  → strongest chip: holes cause ~1–3 nm effective shift
    N_SECTIONS    = 100    # grating sections (dL = 310µm/100 = 3.1 µm each)
    P_HOLE        = 0.12
    SIGMA_DW      = 0.052
    CORR_LEN_DW   = 3
    HOLE_STRENGTH_CV = 0.0
    DELTA_N_MIN   = -0.001
    DELTA_N_MAX   = -0.086
    SIGMA_NEFF    = 0.019

    # ── All chips have IDENTICAL nominal neff — only disorder differs
    CHIP_NEFF  = dict(n1_0=2.5800, n2_0=2.4900)

    CHIP_SEEDS = {
        "Chip A": 1001,
        "Chip C": 3003,
        "Chip D": 4004,
        "Chip E": 5005,
    }

    challenges = [make_challenge(N_BITS, s) for s in SEEDS]
    waveforms  = [nrz(c, SPS) for c in challenges]

    print("=" * 65)
    print("  WDM Optical PUF — Contra-DC with Fabrication Defects")
    print("=" * 65)
    print(f"  Model      : piecewise CMT  ({N_SECTIONS} sections, "
          f"dL={PUF_COMMON['L']/N_SECTIONS*1e6:.1f} µm)")
    print(f"  Holes      : {P_HOLE*100:.0f}% of sections, fixed positions, "
          f"strength ∈ [{DELTA_N_MIN}, {DELTA_N_MAX}] per chip")
    print(f"  Δw disorder: σ={SIGMA_DW}, corr_len={CORR_LEN_DW}  |  σ_neff={SIGMA_NEFF}  "
          f"| hole CV={HOLE_STRENGTH_CV}")
    print("  Fingerprint  : per-channel min/max pooled across all dies (fair cross-chip HD)")
    print(f"  Challenge  : {N_BITS} bits × {len(WDM)} ch  (fixed)")
    print(f"  Fingerprint: {len(WDM)}×{N_SAMPLES_PER_CH}×{N_BITS_QUANT}"
          f" = {len(WDM)*N_SAMPLES_PER_CH*N_BITS_QUANT} bits → SHA-256")
    print()

    # Build the shared hole mask once — same positions for every chip
    shared_hole_mask = make_hole_mask(N_SECTIONS, P_HOLE)
    n_holes_shared   = int(np.sum(shared_hole_mask))
    print(f"  Shared hole positions: {n_holes_shared} sections out of {N_SECTIONS}")
    print()

    keys            = {}
    fingerprints    = {}
    responses       = {}
    defect_profiles = {}

    for chip_name, chip_seed in CHIP_SEEDS.items():
        ks_np, dn_np, dn1g, dn2g = make_defect_profile(
            chip_seed, shared_hole_mask,
            sigma_dw=SIGMA_DW,
            delta_n_hole_min=DELTA_N_MIN,
            delta_n_hole_max=DELTA_N_MAX,
            sigma_neff=SIGMA_NEFF,
            corr_len=CORR_LEN_DW,
            hole_strength_cv=HOLE_STRENGTH_CV)
        chip_neff = {"n1_0": CHIP_NEFF["n1_0"] + dn1g,
                     "n2_0": CHIP_NEFF["n2_0"] + dn2g}
        puf_kw = {**PUF_COMMON, **chip_neff}
        ks_jax = jnp.asarray(ks_np)
        dn_jax = jnp.asarray(dn_np)
        defect_profiles[chip_name] = (ks_np, dn_np, dn1g, dn2g)

        chip_responses = []
        for ch_idx, wl_c in enumerate(WDM):
            resp = apply_puf_defect(waveforms[ch_idx], wl_c,
                                    BIT_RATE, SPS, puf_kw, ks_jax, dn_jax)
            chip_responses.append(resp)
        responses[chip_name] = chip_responses

    chip_order = list(CHIP_SEEDS.keys())
    fp_bounds = fingerprint_global_bounds(responses, chip_order, N_SAMPLES_PER_CH)
    for chip_name in chip_order:
        key, fp = make_key_global(
            responses[chip_name], fp_bounds, N_SAMPLES_PER_CH, N_BITS_QUANT)
        keys[chip_name] = key
        fingerprints[chip_name] = fp

    for chip_name, chip_seed in CHIP_SEEDS.items():
        ks_np, dn_np, dn1g, dn2g = defect_profiles[chip_name]
        key = keys[chip_name]
        hole_vals = dn_np[shared_hole_mask]
        if len(hole_vals):
            hlo, hhi = float(hole_vals.min()), float(hole_vals.max())
            htxt = f"Δneff ∈ [{hlo:+.4f}, {hhi:+.4f}] at {n_holes_shared} positions"
        else:
            htxt = "no holes"
        print(f"  {chip_name}  (seed={chip_seed})")
        print(f"    Global neff   : Δn1={dn1g:+.4f}  Δn2={dn2g:+.4f}  (shifts passband)")
        print(f"    Hole strength : {htxt}")
        print(f"    K_device = {key[:32]}…{key[-8:]}")
        print()

    chip_names = list(keys.keys())
    print("  Inter-chip Hamming distances:")
    for i in range(len(chip_names)):
        for j in range(i+1, len(chip_names)):
            hd, n = hamming_distance(fingerprints[chip_names[i]],
                                     fingerprints[chip_names[j]])
            print(f"    {chip_names[i]} vs {chip_names[j]}: "
                  f"HD={hd}/{n} ({hd/n*100:.1f}%)")
    print()

    # ─────────────────────────────────────────────────────────────
    # 7.  Plots
    # ─────────────────────────────────────────────────────────────

    CHIP_COLORS = ['#2980b9', '#e74c3c', '#27ae60', '#f39c12', '#8e44ad']
    CHIP_LS     = ['-', '--', '-.', ':', (0,(3,1,1,1))]
    CH_COLORS   = ['#e67e00', '#27ae60', '#8e44ad', '#c0392b']

    fig = plt.figure(figsize=(18, 15))
    gs  = gridspec.GridSpec(4, 4, figure=fig, hspace=0.60, wspace=0.40)
    fig.suptitle(
        "WDM Optical PUF — Contra-DC with Fabrication Defects\n"
        "Piecewise CMT: corrugation-depth disorder (Δw) + missing-period holes → chaotic H_drop(λ)",
        fontsize=13, fontweight="bold",
    )

    wl_nm  = np.linspace(1490, 1555, 2000)
    wl_arr = wl_nm * 1e-9

    # ── Row 0: Per-chip hole strength profile ────────────────────
    ax_def = fig.add_subplot(gs[0, :])
    z_um   = np.arange(N_SECTIONS) * PUF_COMMON['L'] / N_SECTIONS * 1e6
    # Shared hole positions (same for all chips)
    shared_pos = z_um[shared_hole_mask]
    for idx, (chip_name, chip_seed) in enumerate(CHIP_SEEDS.items()):
        ks, dn, _, _ = defect_profiles[chip_name]
        hole_strengths = dn[shared_hole_mask]  # per-hole Δneff for this chip
        # stem() linefmt/markerfmt are legacy short codes (e.g. "bo"), not hex.
        ml, stems, base = ax_def.stem(
            shared_pos, hole_strengths,
            linefmt="C0-", markerfmt="C0o", basefmt=" ",
            label=chip_name,
        )
        c = CHIP_COLORS[idx]
        ml.set_color(c)
        ml.set_markerfacecolor(c)
        ml.set_markeredgecolor(c)
        stems.set_color(c)
        base.set_visible(False)
    ax_def.set_xlabel("Position along grating (µm)", fontsize=10)
    ax_def.set_ylabel("Hole Δneff strength", fontsize=10)
    ax_def.set_title(
        f"Hole defect profile — same {n_holes_shared} positions on all chips, "
        f"chip-unique strength ∈ [{DELTA_N_MIN}, {DELTA_N_MAX}]",
        fontsize=10,
    )
    ax_def.legend(fontsize=8, ncol=4, loc='lower right')
    ax_def.grid(True, alpha=0.25)

    # ── Row 1: H_drop(λ) spectra — all chips ─────────────────────
    ax_tf = fig.add_subplot(gs[1, :])
    for idx, (chip_name, chip_seed) in enumerate(CHIP_SEEDS.items()):
        ks_np, dn_np, _, _ = defect_profiles[chip_name]
        _, _, dn1g, dn2g = make_defect_profile(
            chip_seed, shared_hole_mask,
            sigma_dw=SIGMA_DW,
            delta_n_hole_min=DELTA_N_MIN,
            delta_n_hole_max=DELTA_N_MAX,
            sigma_neff=SIGMA_NEFF,
            corr_len=CORR_LEN_DW,
            hole_strength_cv=HOLE_STRENGTH_CV)
        chip_neff = {"n1_0": CHIP_NEFF["n1_0"] + dn1g,
                     "n2_0": CHIP_NEFF["n2_0"] + dn2g}
        puf_kw = {**PUF_COMMON, **chip_neff}
        ks_jax = jnp.asarray(ks_np)
        dn_jax = jnp.asarray(dn_np)
        Hd     = H_drop_defect_array(wl_arr, ks_jax, dn_jax, **puf_kw)
        Hd_dB  = 10 * np.log10(np.clip(np.abs(Hd)**2, 1e-8, 1.0))
        ax_tf.plot(wl_nm, Hd_dB,
                   color=CHIP_COLORS[idx], lw=1.5, ls=CHIP_LS[idx],
                   label=chip_name, alpha=0.85)
    for i, wl_c in enumerate(WDM):
        ax_tf.axvline(wl_c*1e9, color=CH_COLORS[i], lw=1.4, ls=':',
                      label=f"Ch{i+1}: {wl_c*1e9:.0f} nm")
    ax_tf.axhline(0, color='k', lw=0.5, ls='--', alpha=0.3)
    ax_tf.set_xlabel("Wavelength (nm)", fontsize=10)
    ax_tf.set_ylabel("H_drop (dB)", fontsize=10)
    ax_tf.set_title(
        "Drop-port transfer function — per-chip neff offset + local defects (Δw + holes)",
        fontsize=10,
    )
    ax_tf.set_ylim(-35, 3)
    ax_tf.set_xlim(1490, 1555)
    ax_tf.legend(fontsize=8, ncol=5, loc='lower right')
    ax_tf.grid(True, alpha=0.3)

    # ── Row 2: Response waveforms (Ch3 peak and Ch1 sidelobe) ─────
    n_show  = N_BITS * SPS
    t_ns    = np.arange(n_show) / (BIT_RATE * SPS) * 1e9

    for ax, ch_idx, title_suffix in [
        (fig.add_subplot(gs[2, 0:2]), 2,
         f"Ch3 — {WDM[2]*1e9:.0f} nm (passband peak)"),
        (fig.add_subplot(gs[2, 2:]),  0,
         f"Ch1 — {WDM[0]*1e9:.0f} nm (sidelobe)"),
    ]:
        wfm_in = waveforms[ch_idx][:n_show]
        ax.plot(t_ns, wfm_in / (np.max(np.abs(wfm_in)) + 1e-9),
                color='gray', lw=1.0, alpha=0.35, label="Challenge (TX)")
        for idx, chip_name in enumerate(chip_names):
            resp = responses[chip_name][ch_idx][:n_show]
            norm = np.max(np.abs(resp)) + 1e-9
            ax.plot(t_ns, resp / norm,
                    color=CHIP_COLORS[idx], lw=1.1, ls=CHIP_LS[idx],
                    alpha=0.85, label=chip_name)
        ax.set_xlabel("Time (ns)", fontsize=9)
        ax.set_ylabel("Normalised amplitude", fontsize=9)
        ax.set_title(title_suffix, fontsize=9)
        ax.legend(fontsize=7, loc='upper right')
        ax.set_xlim(t_ns[0], t_ns[min(15*SPS, n_show-1)])
        ax.grid(True, alpha=0.25)

    # ── Row 3: Fingerprint bitmap ─────────────────────────────────
    ax_fp = fig.add_subplot(gs[3, 0:2])
    fp_matrix = np.array([fingerprints[c] for c in chip_names])
    im = ax_fp.imshow(fp_matrix, aspect='auto', cmap='RdYlGn',
                      interpolation='nearest', vmin=0, vmax=1)
    ax_fp.set_yticks(range(len(chip_names)))
    ax_fp.set_yticklabels(chip_names, fontsize=8)
    ax_fp.set_xlabel("Fingerprint bit index", fontsize=9)
    ax_fp.set_title(
        f"Fingerprint bit patterns\n"
        f"({len(WDM)}ch × {N_SAMPLES_PER_CH} × {N_BITS_QUANT}b = "
        f"{len(WDM)*N_SAMPLES_PER_CH*N_BITS_QUANT} bits)",
        fontsize=9,
    )
    bnd = N_SAMPLES_PER_CH * N_BITS_QUANT
    for b in range(1, len(WDM)):
        ax_fp.axvline(b*bnd - 0.5, color='white', lw=1.5)
        ax_fp.text(b*bnd - bnd//2, -0.7, f"Ch{b}",
                   ha='center', fontsize=7, color='gray')
    plt.colorbar(im, ax=ax_fp, fraction=0.02, label='bit value')

    # ── Row 3: Hamming distance bar chart ─────────────────────────
    ax_hd = fig.add_subplot(gs[3, 2:])
    pairs, hd_vals = [], []
    palette = ['#3498db','#e74c3c','#2ecc71','#9b59b6','#f39c12',
               '#1abc9c','#e67e22','#34495e','#c0392b','#16a085']
    for i in range(len(chip_names)):
        for j in range(i+1, len(chip_names)):
            hd, n = hamming_distance(fingerprints[chip_names[i]],
                                     fingerprints[chip_names[j]])
            pairs.append(f"{chip_names[i]}\nvs\n{chip_names[j]}")
            hd_vals.append(hd / n * 100)

    bars = ax_hd.bar(range(len(pairs)), hd_vals,
                     color=palette[:len(pairs)], alpha=0.85, edgecolor='white')
    ax_hd.axhline(50, color='k', lw=1.2, ls='--', alpha=0.5, label='Ideal 50%')
    ax_hd.set_xticks(range(len(pairs)))
    ax_hd.set_xticklabels(pairs, fontsize=6)
    ax_hd.set_ylabel("Hamming distance (%)", fontsize=9)
    ax_hd.set_title(
        "Inter-chip fingerprint distance\n(disorder-only chips, same nominal neff)",
        fontsize=9,
    )
    ax_hd.set_ylim(0, 75)
    ax_hd.legend(fontsize=8)
    ax_hd.grid(True, alpha=0.25, axis='y')
    for bar, val in zip(bars, hd_vals):
        ax_hd.text(bar.get_x() + bar.get_width()/2, val + 0.5,
                   f"{val:.1f}%", ha='center', fontsize=7, fontweight='bold')

    out_png = OUTPUT_DIR / "wdm_puf_with_defects.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved → {out_png}")
