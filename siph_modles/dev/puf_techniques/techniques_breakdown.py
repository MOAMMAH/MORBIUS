# %%
"""
Contra-DC Drop Port Explorer — High Extinction Ratio PUF Design
================================================================
Target: 15–30 dB local ER between spectral peaks and nulls.

Key finding (from parameter sweep):
  - Sampled grating  depth=1.0  → true coupling nulls → 18+ dB ER
  - Anti-apo + edge boost       → sharp sidelobe peaks → 40+ dB ER
  - Phase shifts + κ×3          → isolated resonances  → 45+ dB ER
  - All combined                → rich fingerprint     → 25–35 dB ER

New vs previous version:
  + κ₁₂ multiplier slider  (1x–6x)  — global coupling strength
  + Edge boost slider              — amplifies coupling at device edges
  + Center dip slider              — independently nulls centre coupling
  + Sampled depth to 1.0           — enables true coupling zeros → deep nulls
  + N phase shifts to 15           — more resonances in stopband

Run: python drop_port_explorer.py

``00_normal_cdc`` is uniform Shi transfer-matrix CDC (no extras, κ×1). Fabrication-defect ``07_*`` … ``09_*``
use piecewise CMT (void / positive / balanced Δn); numpy/scipy only.
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')  # change to TkAgg/Qt5Agg for interactive   # change to 'Qt5Agg' or 'macosx' if TkAgg unavailable
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import CheckButtons, Slider, Button
from scipy.linalg import expm

# ── Constants & wavelength sweep ──────────────────────────────────────────
C_LIGHT = 3e8
# Wavelength sweep for plots and simulation (nm)
WL_NM   = np.linspace(1500, 1580, 300)
WL_M    = WL_NM * 1e-9
N_SECT  = 80     # sections — 80 is a good balance of speed vs accuracy

# ── Base device (Shi et al. 2013 Table 1, fit parameters) ─────────────────
# wl0        — reference wavelength for n1_0, n2_0 in the linear dispersion model; it is
#              NOT a separate “drop center” input (the spectrum is computed vs λ).
# Lambda0    — nominal grating pitch Λ [m]; with uniform Λ, drop features sit where the
#              contra-DC phasing lines up (Bragg / detuning δ = β − π/Λ). A rough scale
#              for the drop band is λ_D ≈ Λ (n1+n2) at the operating point (~1521 nm for
#              Λ=300 nm and Table-1 neff at 1.55 µm — the exact peak follows from the model).
# kappa12    — inter-guide contra-coupling [1/m]; raising it strengthens drop power
#              (narrower / deeper response for fixed L). Was 16300 (paper fit); increased
#              here for stronger drop in plots.
# L          — device length [m]. With Lambda0=308 nm, L was tuned so the **global maximum**
#              of H_drop(λ) on WL_NM≈1500–1580 nm sits near **1550 nm** (baseline / normal CDC).
P = dict(
    n1_0=2.580, n2_0=2.490, ng1=3.65, ng2=3.55, wl0=1.550e-6,
    kappa11=5000., kappa12=22000., kappa22=6200.,
    loss_dBcm=5.0, Lambda0=300e-9, L=280e-6,
    ka1=0.99, ka2=0.14,
)
ALPHA = P['loss_dBcm'] * 100 / (20 * np.log10(np.e))   # Np/m

# %%

# ─────────────────────────────────────────────────────────────────────────
# Physics
# ─────────────────────────────────────────────────────────────────────────

def section_C(wl, n1, n2, k12, Lambda, dL, z_c):
    """Transfer matrix for one grating section (Eqs. 8–10)."""
    b1 = 2*np.pi*n1/wl - 1j*ALPHA
    b2 = 2*np.pi*n2/wl - 1j*ALPHA
    pL = np.pi/Lambda;  d1 = b1-pL;  d2 = b2-pL
    r1 = np.real(b1);   r2 = np.real(b2)
    p11 = np.exp(2j*r1*z_c);  p22 = np.exp(2j*r2*z_c)
    p12 = np.exp(1j*(r1+r2)*z_c)
    S1 = np.diag([1j*d1, 1j*d2, -1j*d1, -1j*d2])
    S2 = np.array([
        [-1j*d1,                       0,              -1j*P['kappa11']*p11,  -1j*k12*p12          ],
        [ 0,                          -1j*d2,           -1j*k12*p12,           -1j*P['kappa22']*p22 ],
        [ 1j*P['kappa11']*np.conj(p11), 1j*k12*np.conj(p12),  1j*d1,          0                   ],
        [ 1j*k12*np.conj(p12),          1j*P['kappa22']*np.conj(p22),  0,      1j*d2              ],
    ], dtype=complex)
    return expm(S1*dL) @ expm(S2*dL)


def phase_shift_mat():
    """π/2 phase defect matrix — inserts a sharp transmission resonance."""
    ph = np.pi / 2
    return np.diag([np.exp(-1j*ph), np.exp(-1j*ph),
                    np.exp( 1j*ph), np.exp( 1j*ph)]).astype(complex)


def bvp_solve(M):
    """BVP solution: single input → T_drop power and phase."""
    ka1 = P['ka1'];  ka2 = P['ka2']
    P_in = ka1**2 + ka2**2
    Ein  = np.array([ka1, ka2], dtype=complex)
    try:
        Ef = np.linalg.solve(M[0:2, 0:2], Ein)
        Eb = M[2:4, 0:2] @ Ef
        Td = (abs(Eb[0])**2 + abs(Eb[1])**2) / P_in
        return float(np.clip(Td, 0, 1)), float(np.angle(Eb[0]+Eb[1]))
    except np.linalg.LinAlgError:
        return 0.0, 0.0

# %%
# ─────────────────────────────────────────────────────────────────────────
# Spatial profile builder — all techniques
# ─────────────────────────────────────────────────────────────────────────

def build_profiles(tech):
    """
    Build κ₁₂(z) and Λ(z) arrays from active techniques.

    Technique effects on κ₁₂(z):
      kappa_mult  — global scaling (increases all features proportionally)
      anti-apo    — center_dip  suppresses coupling in middle → sidelobe energy redistribution
                    edge_boost  amplifies coupling at edges  → higher sidelobe peaks
      sampled     — periodic |cos| envelope → true zeros → deep nulls → high local ER
      sampled_pitch — Λ(z) uses the same |1+d·cos(2πz/p)| pattern as sampled κ₁₂
                    (reuses samp when sampled is on; mean Λ = Λ₀). Overrides chirp Λ.
      chirp       — only affects Λ(z), not κ₁₂
      phase_shifts — inserted as P matrices, not part of κ₁₂ profile
    """
    N  = N_SECT
    L  = P['L']
    dL = L / N
    z  = np.linspace(0, L, N, endpoint=False) + dL/2
    z_norm = (z - L/2) / (L/2)      # runs −1 … +1

    km = tech['kappa_mult']          # global coupling multiplier

    # ── Anti-apodization: center dip + edge boost ──────────────────
    # center_dip (0–1): 0 = uniform, 1 = coupling goes to zero at centre
    # edge_boost (0–4): extra coupling at edges beyond baseline
    #
    # Profile: f(z) = (1 − cd × cos²(π z_norm/2)) × (1 + eb × sin²(π z_norm/2))
    #   At centre (z_norm=0): f = 1 − cd            (deep dip when cd→1)
    #   At edges  (z_norm=±1): f = 1 × (1 + eb)     (boosted when eb>0)
    if tech['antiapo']['on']:
        cd = tech['antiapo']['center_dip']
        eb = tech['antiapo']['edge_boost']
        apo = (1 - cd * np.cos(np.pi*z_norm/2)**2) * (1 + eb * np.sin(np.pi*z_norm/2)**2)
        apo = np.clip(apo, 0.0, 10.0)
    else:
        apo = np.ones(N)

    # ── Sampled grating: periodic coupling zeros ───────────────────
    # Envelope = |1 + depth × cos(2π z / period)|
    # At depth=1.0: envelope = |1 + cos(...)| → touches ZERO periodically
    # → creates exact transmission nulls → local ER → −∞ dB at null wavelengths
    if tech['sampled']['on']:
        period_m = tech['sampled']['period'] * 1e-6
        depth    = tech['sampled']['depth']
        samp = np.abs(1.0 + depth * np.cos(2*np.pi * z / period_m))
    else:
        samp = np.ones(N)

    kappa12_arr = P['kappa12'] * km * apo * samp

    # ── Grating period: chirp ──────────────────────────────────────
    if tech['chirp']['on']:
        rate_m   = tech['chirp']['rate'] * 1e-9
        Lambda_arr = P['Lambda0'] + np.linspace(-rate_m/2, rate_m/2, N)
    else:
        Lambda_arr = np.full(N, P['Lambda0'])

    # ── Sampled pitch: Λ(z) same spatial pattern as κ₁₂ sampled envelope ─
    sp = tech.get('sampled_pitch') or {}
    if sp.get('on'):
        if tech['sampled']['on']:
            env_L = samp
        else:
            period_m = float(sp.get('period', tech['sampled']['period'])) * 1e-6
            depth = float(sp.get('depth', tech['sampled']['depth']))
            env_L = np.abs(1.0 + depth * np.cos(2 * np.pi * z / period_m))
        env_L = np.maximum(env_L, 0.02 * (np.max(env_L) + 1e-30))
        Lambda_arr = P['Lambda0'] * (env_L / np.mean(env_L))

    # ── Phase shift positions (equally spaced) ─────────────────────
    if tech['phase_shifts']['on']:
        n_ps = max(1, int(round(tech['phase_shifts']['n'])))
        ps_positions = list(np.linspace(0, L, n_ps+2)[1:-1])
    else:
        ps_positions = []

    return kappa12_arr, Lambda_arr, ps_positions, z, apo, samp






#
# ─────────────────────────────────────────────────────────────────────────
# Main simulation
# ─────────────────────────────────────────────────────────────────────────
print("Simulating funciton defined")

def simulate(tech):
    """Compute H_drop(λ) in dB for all active techniques."""
    k12_arr, Lam_arr, ps_pos, z, apo, samp = build_profiles(tech)

    N  = N_SECT;  L  = P['L'];  dL = L/N
    z_c = z

    H = np.zeros(len(WL_M), dtype=complex)

    for wi, wl in enumerate(WL_M):
        n1 = P['n1_0'] - (P['ng1']-P['n1_0'])/P['wl0']*(wl-P['wl0'])
        n2 = P['n2_0'] - (P['ng2']-P['n2_0'])/P['wl0']*(wl-P['wl0'])

        M = np.eye(4, dtype=complex)
        for i in range(N):
            for z_ps in ps_pos:
                if (i == 0 and z_ps <= z_c[0]) or \
                   (i > 0  and z_c[i-1] < z_ps <= z_c[i]):
                    M = phase_shift_mat() @ M
            M = section_C(wl, n1, n2, k12_arr[i], Lam_arr[i], dL, z_c[i]) @ M

        Td, ph = bvp_solve(M)
        H[wi]  = np.sqrt(Td) * np.exp(1j*ph)

    # ── Cascade: multiply second device (offset Λ) ─────────────────
    if tech['cascade']['on']:
        dLam    = tech['cascade']['delta_Lambda'] * 1e-9
        Lambda2 = P['Lambda0'] + dLam
        H2 = np.zeros(len(WL_M), dtype=complex)

        for wi, wl in enumerate(WL_M):
            n1 = P['n1_0']-(P['ng1']-P['n1_0'])/P['wl0']*(wl-P['wl0'])
            n2 = P['n2_0']-(P['ng2']-P['n2_0'])/P['wl0']*(wl-P['wl0'])
            b1=2*np.pi*n1/wl-1j*ALPHA; b2=2*np.pi*n2/wl-1j*ALPHA
            pL=np.pi/Lambda2; d1=b1-pL; d2=b2-pL
            r1=np.real(b1); r2=np.real(b2)
            L_=P['L']
            p11=np.exp(2j*r1*L_); p22=np.exp(2j*r2*L_); p12=np.exp(1j*(r1+r2)*L_)
            S1=np.diag([1j*d1,1j*d2,-1j*d1,-1j*d2])
            k12_=P['kappa12']*tech['kappa_mult']
            S2=np.array([
                [-1j*d1,0,-1j*P['kappa11']*p11,-1j*k12_*p12],
                [0,-1j*d2,-1j*k12_*p12,-1j*P['kappa22']*p22],
                [1j*P['kappa11']*np.conj(p11),1j*k12_*np.conj(p12),1j*d1,0],
                [1j*k12_*np.conj(p12),1j*P['kappa22']*np.conj(p22),0,1j*d2],
            ],dtype=complex)
            C2=expm(S1*L_)@expm(S2*L_)
            Td2,ph2=bvp_solve(C2)
            H2[wi]=np.sqrt(Td2)*np.exp(1j*ph2)

        H = H * H2
        mx = np.max(np.abs(H))
        if mx > 1e-9:
            H = H / mx   # renormalize so peak ≤ 0 dB

    Hd_dB = 10 * np.log10(np.clip(np.abs(H)**2, 1e-12, 1.0))
    return Hd_dB, H, k12_arr, Lam_arr, z, apo, samp, ps_pos




######################################################################################

# %%
# ─────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────

def compute_metrics(Hd_dB):
    """Return peak, deepest null, local ER, number of spectral features."""
    peak  = np.max(Hd_dB)
    floor = np.min(Hd_dB)
    er    = peak - floor

    # Count local maxima above -35 dB as PUF features
    n_feats = sum(
        1 for i in range(1, len(Hd_dB)-1)
        if Hd_dB[i] > Hd_dB[i-1] and Hd_dB[i] > Hd_dB[i+1]
        and Hd_dB[i] > -35
    )
    # Local ER: average of (local peak − adjacent null) pairs
    local_ers = []
    for i in range(1, len(Hd_dB)-1):
        if Hd_dB[i] > Hd_dB[i-1] and Hd_dB[i] > Hd_dB[i+1]:
            left_null  = np.min(Hd_dB[max(0,i-20):i])
            right_null = np.min(Hd_dB[i:min(len(Hd_dB),i+20)])
            local_ers.append(Hd_dB[i] - min(left_null, right_null))

    local_er = np.mean(local_ers) if local_ers else 0
    return peak, floor, er, n_feats, local_er


def cumulative_phase_defect_vs_z(z_line, ps_positions):
    """
    Cumulative phase slip (rad) vs z from π/2 defects at each position in ps_positions.
    """
    z_line = np.asarray(z_line)
    if not len(ps_positions):
        return np.zeros_like(z_line, dtype=float)
    ps = np.asarray(ps_positions, dtype=float)
    n_before = np.sum(z_line[:, np.newaxis] >= ps[np.newaxis, :], axis=1)
    return (np.pi / 2.0) * n_before


def _puf_make_hole_mask(N_sections, p_hole, global_seed=0xF1ED):
    """Copied logic from ``puf_with_defects.make_hole_mask`` (numpy only, no JAX import)."""
    rng = np.random.default_rng(global_seed)
    return rng.random(N_sections) < p_hole


def _puf_make_defect_profile(
    chip_seed,
    hole_mask,
    sigma_dw=0.0,
    delta_n_hole_min=-0.001,
    delta_n_hole_max=-0.08,
    sigma_neff=0.009,
    corr_len=5,
    hole_strength_cv=0.0,
    hole_dn_mode="uniform",
    hole_mag_min=0.001,
    hole_mag_max=0.086,
):
    """
    numpy only.

    hole_dn_mode
      * ``"uniform"`` — one chip-wide strength in [min,max] (same as puf_with_defects).
      * ``"signed_zero_sum"`` — random sign × magnitude at each hole, then mean-subtract
        so **sum of Δn over all hole sections is 0** (excess and deduction balanced).
    """
    N_sections = len(hole_mask)
    rng = np.random.default_rng(chip_seed)
    if sigma_dw > 0.0:
        white = rng.normal(0.0, sigma_dw, N_sections + corr_len)
        kernel = np.ones(corr_len) / corr_len
        dw = np.convolve(white, kernel, mode="valid")[:N_sections]
    else:
        dw = np.zeros(N_sections)
    kappa_scales = (1.0 + dw).astype(np.float64)

    delta_n_holes = np.zeros(N_sections, dtype=np.float64)
    idx = np.flatnonzero(hole_mask)
    nv = len(idx)

    if hole_dn_mode == "signed_zero_sum":
        lo_m = float(min(hole_mag_min, hole_mag_max))
        hi_m = float(max(hole_mag_min, hole_mag_max))
        if nv >= 2:
            mag = rng.uniform(lo_m, hi_m, nv)
            sign = rng.choice(np.array([-1.0, 1.0]), size=nv)
            raw = mag * sign
            raw = raw - np.mean(raw)
            delta_n_holes[idx] = raw
        elif nv == 1:
            delta_n_holes[idx[0]] = 0.0
    else:
        lo = min(delta_n_hole_min, delta_n_hole_max)
        hi = max(delta_n_hole_min, delta_n_hole_max)
        chip_hole_strength = float(rng.uniform(lo, hi))
        if hole_strength_cv > 0.0:
            rel = rng.normal(1.0, hole_strength_cv, N_sections)
            raw = chip_hole_strength * rel
            delta_n_holes = np.where(hole_mask, np.clip(raw, lo, hi), 0.0).astype(np.float64)
        else:
            delta_n_holes = np.where(hole_mask, chip_hole_strength, 0.0).astype(np.float64)

    clip = 1.5 * sigma_neff
    dn1_global = float(np.clip(rng.normal(0.0, sigma_neff), -clip, clip))
    dn2_global = float(np.clip(rng.normal(0.0, sigma_neff), -clip, clip))
    return kappa_scales, delta_n_holes, dn1_global, dn2_global


def _h_drop_cmt_piecewise_one_wl(wl, puf_kw, kappa_scales, delta_n_holes):
    """
    One-wavelength drop response, same piecewise CMT as ``puf_with_defects.H_drop_defect_scalar``
    (numpy ``scipy.linalg.expm``, no JAX).
    """
    L = float(puf_kw["L"])
    Lambda = float(puf_kw["Lambda"])
    N_sec = len(kappa_scales)
    dL = L / N_sec
    K = np.pi / Lambda
    alpha = puf_kw["loss_dBcm"] * 100.0 / (20.0 * np.log10(np.e))
    n1_0 = puf_kw["n1_0"]
    n2_0 = puf_kw["n2_0"]
    ng1, ng2, wl0 = puf_kw["ng1"], puf_kw["ng2"], puf_kw["wl0"]
    kappa11 = puf_kw["kappa11"]
    kappa12 = puf_kw["kappa12"]
    kappa22 = puf_kw["kappa22"]

    n1_nom = n1_0 - (ng1 - n1_0) / wl0 * (wl - wl0)
    n2_nom = n2_0 - (ng2 - n2_0) / wl0 * (wl - wl0)

    T = np.eye(4, dtype=np.complex128)
    for i in range(N_sec):
        ka_scale = float(kappa_scales[i])
        dn_hole = float(delta_n_holes[i])
        n1_loc = n1_nom + dn_hole
        n2_loc = n2_nom + dn_hole
        beta1 = 2.0 * np.pi * n1_loc / wl - 1j * alpha
        beta2 = 2.0 * np.pi * n2_loc / wl - 1j * alpha
        d1 = beta1 - K
        d2 = beta2 - K
        k11 = kappa11 * ka_scale
        k12 = kappa12 * ka_scale
        k22 = kappa22 * ka_scale
        M_sec = np.array(
            [
                [-1j * d1, 0, -1j * k11, -1j * k12],
                [0, -1j * d2, -1j * k12, -1j * k22],
                [+1j * k11, +1j * k12, +1j * d1, 0],
                [+1j * k12, +1j * k22, 0, +1j * d2],
            ],
            dtype=np.complex128,
        )
        T_sec = expm(M_sec * dL)
        T = T @ T_sec

    T_bf = T[2:4, 0:2]
    T_bb = T[2:4, 2:4]
    a_f0 = np.array([puf_kw["ka1"], puf_kw["ka2"]], dtype=np.complex128)
    a_b0 = -np.linalg.solve(T_bb, T_bf @ a_f0)
    p_in = puf_kw["ka1"] ** 2 + puf_kw["ka2"] ** 2
    td = np.clip(
        (np.abs(a_b0[0]) ** 2 + np.abs(a_b0[1]) ** 2) / p_in, 0.0, 1.0
    )
    return np.sqrt(td) * np.exp(1j * np.angle(a_b0[0] + a_b0[1]))


def run_fabrication_defect_breakdown(
    chip_seed=4242,
    n_sections=None,
    *,
    delta_n_hole_min=-0.001,
    delta_n_hole_max=-0.086,
    hole_dn_mode="uniform",
    hole_mag_min=0.001,
    hole_mag_max=0.086,
):
    """
    Piecewise CMT model from ``puf_with_defects.py``: correlated Δw → κ_scales(z),
    fixed hole mask → per-chip local Δn_eff(z) at those sites; uniform Λ.

    Default hole range is **negative** Δn (void / core loss). Use **positive**
    ``delta_n_hole_min`` / ``delta_n_hole_max`` for the opposite case (local index excess).

    ``hole_dn_mode="signed_zero_sum"`` — random signed magnitudes at holes, then mean-centered
    so **total Δn from holes sums to zero** (combined excess and deduction).

    Uses numpy + ``scipy.linalg.expm``.

    Returns
    -------
    Hd_dB, z_sec, kappa_scales, delta_n_holes, dn1_global, dn2_global
    """
    n_sections = int(n_sections or N_SECT)
    L = float(P["L"])
    hole_mask = _puf_make_hole_mask(n_sections, 0.12, global_seed=0xF1ED)
    ks_np, dn_np, dn1g, dn2g = _puf_make_defect_profile(
        chip_seed,
        hole_mask,
        sigma_dw=0.052,
        delta_n_hole_min=delta_n_hole_min,
        delta_n_hole_max=delta_n_hole_max,
        sigma_neff=0.019,
        corr_len=3,
        hole_strength_cv=0.0,
        hole_dn_mode=hole_dn_mode,
        hole_mag_min=hole_mag_min,
        hole_mag_max=hole_mag_max,
    )
    puf_kw = dict(
        n1_0=float(P["n1_0"] + dn1g),
        n2_0=float(P["n2_0"] + dn2g),
        ng1=P["ng1"],
        ng2=P["ng2"],
        wl0=P["wl0"],
        kappa11=P["kappa11"],
        kappa12=P["kappa12"],
        kappa22=P["kappa22"],
        loss_dBcm=P["loss_dBcm"],
        Lambda=float(P["Lambda0"]),
        L=L,
        ka1=P["ka1"],
        ka2=P["ka2"],
    )
    H = np.zeros(len(WL_M), dtype=np.complex128)
    for wi, wl in enumerate(WL_M):
        H[wi] = _h_drop_cmt_piecewise_one_wl(wl, puf_kw, ks_np, dn_np)
    Hd_dB = 10 * np.log10(np.clip(np.abs(H) ** 2, 1e-12, 1.0))
    z_sec = (np.arange(n_sections) + 0.5) * (L / n_sections)
    return Hd_dB, z_sec, ks_np, dn_np, dn1g, dn2g


# %%
# ─────────────────────────────────────────────────────────────────────────
# Single-technique + combined breakdown figures (spectrum + κ envelope + phase vs z)
# ─────────────────────────────────────────────────────────────────────────

def generate_technique_figures(out_dir=None):
    """
    Save PNGs: **baseline uniform CDC** (``00_*``), isolated techniques (chirp … cascade),
    combined spatial design, and fabrication-defect variants (piecewise CMT).

    Each figure: H_drop(λ), middle/bottom panels as in code (envelope+Λ+phase slip, or defect κ/Λ/Δn).
    """
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    z_fine = np.linspace(0.0, P["L"], 800)
    z_um_f = z_fine * 1e6

    cases = [
        (
            "00_normal_cdc",
            "0. Baseline: uniform contra-DC  (Shi transfer matrix, κ×1, no design extras)",
            dict(
                kappa_mult=1.0,
                chirp=dict(on=False, rate=0.8),
                antiapo=dict(on=False, center_dip=0.95, edge_boost=2.0),
                sampled=dict(on=False, period=15.0, depth=1.0),
                sampled_pitch=dict(on=False),
                phase_shifts=dict(on=False, n=5),
                cascade=dict(on=False, delta_Lambda=2.0),
            ),
            "#7f8c8d",
        ),
        (
            "01_chirp",
            "1. Chirp Λ(z)  (flat passband)",
            dict(
                kappa_mult=3.0,
                chirp=dict(on=True, rate=1.5),
                antiapo=dict(on=False, center_dip=0.95, edge_boost=2.0),
                sampled=dict(on=False, period=15.0, depth=1.0),
                sampled_pitch=dict(on=False),
                phase_shifts=dict(on=False, n=5),
                cascade=dict(on=False, delta_Lambda=2.0),
            ),
            "#ff8844",
        ),
        (
            "02_anti_apodize",
            "2. Anti-apodize κ(z)  (sidelobe peaks up)",
            dict(
                kappa_mult=3.0,
                chirp=dict(on=False, rate=1.5),
                antiapo=dict(on=True, center_dip=0.95, edge_boost=2.5),
                sampled=dict(on=False, period=15.0, depth=1.0),
                sampled_pitch=dict(on=False),
                phase_shifts=dict(on=False, n=5),
                cascade=dict(on=False, delta_Lambda=2.0),
            ),
            "#44ff88",
        ),
        (
            "03_sampled",
            "3. Sampled grating depth=1  (coupling zeros → deep nulls)",
            dict(
                kappa_mult=3.0,
                chirp=dict(on=False, rate=1.5),
                antiapo=dict(on=False, center_dip=0.95, edge_boost=2.0),
                sampled=dict(on=True, period=12.0, depth=1.0),
                sampled_pitch=dict(on=False),
                phase_shifts=dict(on=False, n=5),
                cascade=dict(on=False, delta_Lambda=2.0),
            ),
            "#88aaff",
        ),
        (
            "03b_sampled_pitch",
            "3b. Sampled κ₁₂ + pitch Λ(z)  (same 12 μm period as coupling; mean Λ = Λ₀)",
            dict(
                kappa_mult=3.0,
                chirp=dict(on=False, rate=1.5),
                antiapo=dict(on=False, center_dip=0.95, edge_boost=2.0),
                sampled=dict(on=True, period=12.0, depth=1.0),
                sampled_pitch=dict(on=True),
                phase_shifts=dict(on=False, n=5),
                cascade=dict(on=False, delta_Lambda=2.0),
            ),
            "#6699ee",
        ),
        (
            "04_phase_shifts",
            "4. Phase shifts ×5  (resonances in stopband)",
            dict(
                kappa_mult=3.0,
                chirp=dict(on=False, rate=1.5),
                antiapo=dict(on=False, center_dip=0.95, edge_boost=2.0),
                sampled=dict(on=False, period=12.0, depth=1.0),
                sampled_pitch=dict(on=False),
                phase_shifts=dict(on=True, n=5),
                cascade=dict(on=False, delta_Lambda=2.0),
            ),
            "#ff44aa",
        ),
        (
            "05_cascade",
            "5. Cascade  (second device, ΔΛ)  + κ×3",
            dict(
                kappa_mult=3.0,
                chirp=dict(on=False, rate=1.5),
                antiapo=dict(on=False, center_dip=0.95, edge_boost=2.0),
                sampled=dict(on=False, period=15.0, depth=1.0),
                sampled_pitch=dict(on=False),
                phase_shifts=dict(on=False, n=5),
                cascade=dict(on=True, delta_Lambda=2.5),
            ),
            "#ffe066",
        ),
        (
            "06_all_spatial_techniques",
            "6. Combined: chirp + anti-apo + sampled + phase shifts  (κ×3, no cascade)",
            dict(
                kappa_mult=3.0,
                chirp=dict(on=True, rate=1.2),
                antiapo=dict(on=True, center_dip=0.90, edge_boost=2.0),
                sampled=dict(on=True, period=15.0, depth=1.0),
                sampled_pitch=dict(on=False),
                phase_shifts=dict(on=True, n=4),
                cascade=dict(on=False, delta_Lambda=2.5),
            ),
            "#b565d8",
        ),
        (
            "07_fabrication_defects",
            "7. Fabrication defects  (piecewise CMT: Δw disorder + void Δn)",
            {},
            "#c0392b",
        ),
        (
            "08_fabrication_defects_positive_dn",
            "8. Fabrication defects — positive Δn_eff  (opposite of voids: local index excess)",
            {},
            "#16a085",
        ),
        (
            "09_fabrication_defects_balanced_dn",
            "9. Fabrication defects — signed Δn, zero net  (excess + deduction, ∑Δn→0)",
            {},
            "#8e44ad",
        ),
    ]

    for slug, title, tech, col in cases:
        print(f"  Figure: {slug}...", flush=True)
        if slug in (
            "07_fabrication_defects",
            "08_fabrication_defects_positive_dn",
            "09_fabrication_defects_balanced_dn",
        ):
            try:
                if slug == "07_fabrication_defects":
                    Hd_dB, z_sec, ks_np, dn_np, dn1g, dn2g = (
                        run_fabrication_defect_breakdown()
                    )
                    defect_dn_plot = "void"
                elif slug == "08_fabrication_defects_positive_dn":
                    Hd_dB, z_sec, ks_np, dn_np, dn1g, dn2g = (
                        run_fabrication_defect_breakdown(
                            delta_n_hole_min=0.001,
                            delta_n_hole_max=0.086,
                        )
                    )
                    defect_dn_plot = "positive"
                else:
                    Hd_dB, z_sec, ks_np, dn_np, dn1g, dn2g = (
                        run_fabrication_defect_breakdown(
                            hole_dn_mode="signed_zero_sum",
                            hole_mag_min=0.001,
                            hole_mag_max=0.086,
                        )
                    )
                    defect_dn_plot = "balanced"
            except Exception as exc:
                print(f"    Skip fabrication-defect figure: {exc}", flush=True)
                continue

            peak, floor, er, n_feats, local_er = compute_metrics(Hd_dB)
            z_um_d = z_sec * 1e6
            lam_nm = P["Lambda0"] * 1e9
            cum_dn = np.cumsum(dn_np)

            fig = plt.figure(figsize=(11, 10))
            gs = fig.add_gridspec(3, 1, height_ratios=[2.1, 1.0, 1.0], hspace=0.33)
            ax0 = fig.add_subplot(gs[0, 0])
            ax1 = fig.add_subplot(gs[1, 0])
            ax2 = fig.add_subplot(gs[2, 0])

            fig.suptitle(
                f"Contra-DC drop port — {title}\n"
                r"(see puf_with_defects.py: composable CMT $T=\prod \exp(M\,dz)$; not Shi closed-form)",
                fontsize=10,
                fontweight="bold",
                y=0.98,
            )

            ax0.plot(WL_NM, Hd_dB, color=col, lw=1.8)
            ax0.fill_between(
                WL_NM, Hd_dB, np.clip(np.min(Hd_dB) - 2, -40, -40), alpha=0.12, color=col
            )
            ax0.axhline(0, color="gray", lw=0.5, ls="--", alpha=0.4)
            ax0.axhline(-15, color="#ff6666", lw=0.6, ls=":", alpha=0.6)
            ax0.axhline(-30, color="#ff3333", lw=0.6, ls=":", alpha=0.6)
            ax0.set_ylim(-42, 2)
            ax0.set_xlim(WL_NM[0], WL_NM[-1])
            ax0.set_xlabel("Wavelength (nm)")
            ax0.set_ylabel(r"$H_{\mathrm{drop}}$ (dB)")
            ax0.grid(True, alpha=0.25)
            er_color = (
                "#2a8f2a" if local_er >= 15 else ("#c98a2a" if local_er >= 8 else "#b03030")
            )
            ax0.text(
                0.98,
                0.97,
                f"Peak: {peak:.1f} dB\nFloor: {floor:.1f} dB\n"
                f"Local ER: {local_er:.1f} dB\nFeatures: {n_feats}",
                transform=ax0.transAxes,
                fontsize=8,
                ha="right",
                va="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="#ccc"),
            )
            ax0.text(
                0.02,
                0.97,
                f"ER≈{local_er:.0f} dB",
                transform=ax0.transAxes,
                fontsize=10,
                fontweight="bold",
                color=er_color,
                va="top",
            )

            ax1.set_title(
                r"$\Lambda$ uniform; $\kappa(z)$ from correlated $\Delta w$ noise (per-section scale)",
                fontsize=8,
                pad=6,
            )
            ax1.plot(
                z_um_d,
                ks_np,
                color=col,
                lw=1.6,
                label=r"$\kappa$-scale (all $\kappa_{ij}$)",
            )
            ax1.axhline(1.0, color="gray", lw=0.6, ls=":", alpha=0.5)
            ax1.set_xlabel(r"$z$ (μm)")
            ax1.set_ylabel(r"$\kappa$ multiplier", color=col)
            ax1.tick_params(axis="y", labelcolor=col)
            ax1.set_xlim(0, P["L"] * 1e6)
            ax1.grid(True, alpha=0.25)
            ax1b = ax1.twinx()
            ax1b.plot(
                z_um_d,
                np.full_like(z_um_d, lam_nm),
                color="#4444aa",
                lw=2,
                ls="--",
                alpha=0.85,
                label=rf"$\Lambda$ = {lam_nm:.1f} nm",
            )
            ax1b.set_ylabel(r"Pitch $\Lambda$ (nm)", color="#333399")
            ax1b.tick_params(axis="y", labelcolor="#333399")
            lines1, lab1 = ax1.get_legend_handles_labels()
            lines2, lab2 = ax1b.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, lab1 + lab2, loc="upper right", fontsize=7)

            if defect_dn_plot == "positive":
                ax2.set_title(
                    r"Positive $\Delta n_{\mathrm{eff}}$ sites (index excess $\rightarrow$ local $\beta$ up); "
                    r"cumulative $\sum\Delta n$ along $z$",
                    fontsize=8,
                    pad=6,
                )
                fill_c, line_c, ylab = "#aed6f1", "#1a5276", "#1a5276"
                hole_lbl = r"$\Delta n_{\mathrm{eff}}$ (excess)"
            elif defect_dn_plot == "balanced":
                ax2.set_title(
                    r"Signed $\Delta n_{\mathrm{eff}}$ at holes (excess + deduction); "
                    r"mean-centered $\Rightarrow$ final $\sum\Delta n = 0$ along device",
                    fontsize=8,
                    pad=6,
                )
                fill_c, line_c, ylab = "#d7bde2", "#6c3483", "#4a235a"
                hole_lbl = r"$\Delta n_{\mathrm{eff}}$ (balanced)"
            else:
                ax2.set_title(
                    r"Void holes: local $\Delta n_{\mathrm{eff}}$ ($\beta$ shift); "
                    r"cumulative $\sum\Delta n$ along $z$",
                    fontsize=8,
                    pad=6,
                )
                fill_c, line_c, ylab = "#8e44ad", "#6c3483", "#6c3483"
                hole_lbl = r"$\Delta n_{\mathrm{eff}}$ (void)"
            ax2.fill_between(z_um_d, 0.0, dn_np, alpha=0.25, color=fill_c)
            ax2.plot(
                z_um_d,
                dn_np,
                color=line_c,
                lw=1.2,
                label=hole_lbl,
            )
            ax2.set_xlabel(r"$z$ (μm)")
            ax2.set_ylabel(r"Local $\Delta n_{\mathrm{eff}}$", color=ylab)
            ax2.tick_params(axis="y", labelcolor=ylab)
            ax2.set_xlim(0, P["L"] * 1e6)
            ax2.grid(True, alpha=0.25)
            ax2b = ax2.twinx()
            ax2b.plot(
                z_um_d,
                cum_dn,
                color="#1e8449",
                lw=1.8,
                ls="--",
                label=r"Cumulative $\sum \Delta n$",
            )
            ax2b.set_ylabel(r"Cumulative $\sum \Delta n$", color="#1e8449")
            ax2b.tick_params(axis="y", labelcolor="#1e8449")
            lines3, lab3 = ax2.get_legend_handles_labels()
            lines4, lab4 = ax2b.get_legend_handles_labels()
            ax2.legend(lines3 + lines4, lab3 + lab4, loc="upper left", fontsize=7)
            ax2.text(
                0.98,
                0.03,
                f"Global die shift: Δn₁={dn1g:+.4f}, Δn₂={dn2g:+.4f}",
                transform=ax2.transAxes,
                ha="right",
                va="bottom",
                fontsize=7,
                color="#555",
            )
            if defect_dn_plot == "balanced":
                ax2.text(
                    0.02,
                    0.12,
                    rf"$\sum_i \Delta n_i$ = {np.sum(dn_np):+.2e}  (hole rows only; constructed $\approx 0$)",
                    transform=ax2.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7,
                    color="#444",
                )

            fname = out_dir / f"technique_breakdown_{slug}.png"
            fig.subplots_adjust(left=0.1, right=0.92, top=0.90, bottom=0.06, hspace=0.38)
            fig.savefig(fname, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"    Saved → {fname}", flush=True)
            continue

        Hd_dB, _, k12_arr, Lam_arr, z, apo, samp, ps_pos = simulate(tech)
        peak, floor, er, n_feats, local_er = compute_metrics(Hd_dB)

        env = apo * samp
        phi_z = cumulative_phase_defect_vs_z(z_fine, ps_pos)

        fig = plt.figure(figsize=(11, 10))
        gs = fig.add_gridspec(3, 1, height_ratios=[2.1, 1.0, 1.0], hspace=0.33)

        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[1, 0])
        ax2 = fig.add_subplot(gs[2, 0])

        fig.suptitle(
            f"Contra-DC drop port — {title}",
            fontsize=12,
            fontweight="bold",
            y=0.98,
        )

        ax0.plot(WL_NM, Hd_dB, color=col, lw=1.8)
        ax0.fill_between(
            WL_NM, Hd_dB, np.clip(np.min(Hd_dB) - 2, -40, -40), alpha=0.12, color=col
        )
        ax0.axhline(0, color="gray", lw=0.5, ls="--", alpha=0.4)
        ax0.axhline(-15, color="#ff6666", lw=0.6, ls=":", alpha=0.6)
        ax0.axhline(-30, color="#ff3333", lw=0.6, ls=":", alpha=0.6)
        ax0.set_ylim(-42, 2)
        ax0.set_xlim(WL_NM[0], WL_NM[-1])
        ax0.set_xlabel("Wavelength (nm)")
        ax0.set_ylabel(r"$H_{\mathrm{drop}}$ (dB)")
        ax0.grid(True, alpha=0.25)
        er_color = (
            "#2a8f2a" if local_er >= 15 else ("#c98a2a" if local_er >= 8 else "#b03030")
        )
        ax0.text(
            0.98,
            0.97,
            f"Peak: {peak:.1f} dB\nFloor: {floor:.1f} dB\n"
            f"Local ER: {local_er:.1f} dB\nFeatures: {n_feats}",
            transform=ax0.transAxes,
            fontsize=8,
            ha="right",
            va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="#ccc"),
        )
        ax0.text(
            0.02,
            0.97,
            f"ER≈{local_er:.0f} dB",
            transform=ax0.transAxes,
            fontsize=10,
            fontweight="bold",
            color=er_color,
            va="top",
        )

        L_um = P["L"] * 1e6
        z_um = z * 1e6

        if slug == "05_cascade" and tech.get("cascade", {}).get("on"):
            # Two spatial segments 0…L and L…2L: device 1 (sectioned model) vs device 2 (uniform Λ₂, same length)
            dlam_nm = float(tech["cascade"]["delta_Lambda"])
            lam2_m = P["Lambda0"] + dlam_nm * 1e-9
            lam0_nm = P["Lambda0"] * 1e9
            lam2_nm = lam2_m * 1e9
            z2_um = z_um + L_um

            ax1.set_title(
                r"Spatial layout: dev.1 (segmented) $\rightarrow$ dev.2 ($\Lambda_2=\Lambda_0+\Delta\Lambda$); "
                r"spectrum uses $H(\lambda)=H_1 H_2$",
                fontsize=8,
                pad=6,
            )
            ax1.fill_between(z_um, 0, env, alpha=0.25, color=col)
            ax1.fill_between(z2_um, 0, env, alpha=0.15, color=col)
            ax1.plot(z_um, env, color=col, lw=2, label=r"$\kappa_{12}$ env. device 1")
            ax1.plot(z2_um, env, color=col, lw=2, ls="--", label=r"$\kappa_{12}$ env. device 2 (same profile)")
            ax1.set_xlabel(r"$z$ (μm)  (two devices end-to-end, length $L$ each)")
            ax1.set_ylabel("Envelope (norm.)", color=col)
            ax1.tick_params(axis="y", labelcolor=col)
            ax1.set_xlim(0, 2.0 * L_um)
            ax1.axvline(L_um, color="#555", lw=1.2, ls=":", alpha=0.9)
            ax1.text(
                L_um * 0.5,
                0.05,
                "Device 1",
                ha="center",
                fontsize=8,
                color="#333",
                transform=ax1.get_xaxis_transform(),
            )
            ax1.text(
                L_um * 1.5,
                0.05,
                "Device 2",
                ha="center",
                fontsize=8,
                color="#333",
                transform=ax1.get_xaxis_transform(),
            )
            ax1.grid(True, alpha=0.25)
            ax1b = ax1.twinx()
            ax1b.plot([0, L_um], [lam0_nm, lam0_nm], color="#2244aa", lw=2.4, label=r"$\Lambda_1$ (uniform)")
            ax1b.plot([L_um, 2 * L_um], [lam2_nm, lam2_nm], color="#aa4422", lw=2.4, ls="--", label=rf"$\Lambda_2$ ($\Delta\Lambda$={dlam_nm:.2f} nm)")
            ax1b.set_ylabel(r"Grating pitch $\Lambda$ (nm)", color="#333399")
            ax1b.tick_params(axis="y", labelcolor="#333399")
            y1b = ax1b.get_ylim()
            pad_nm = max(2.0, abs(lam2_nm - lam0_nm) * 0.5)
            ax1b.set_ylim(min(lam0_nm, lam2_nm) - pad_nm, max(lam0_nm, lam2_nm) + pad_nm)
            lines1, lab1 = ax1.get_legend_handles_labels()
            lines2, lab2 = ax1b.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, lab1 + lab2, loc="upper right", fontsize=6.5)

            z_fine_2 = np.linspace(0.0, 2.0 * P["L"], len(z_fine) * 2 - 1)
            phi_z2 = cumulative_phase_defect_vs_z(z_fine_2, ps_pos)
            ax2.plot(z_fine_2 * 1e6, phi_z2, color="#663399", lw=2)
            ax2.axvspan(0, L_um, alpha=0.12, color="#2244aa", zorder=0)
            ax2.axvspan(L_um, 2 * L_um, alpha=0.12, color="#aa4422", zorder=0)
            ax2.axvline(L_um, color="#555", lw=1.2, ls=":", alpha=0.9)
            ax2.set_xlabel(r"$z$ (μm)")
            ax2.set_ylabel(r"Cumulative $\pi/2$ slip (rad)")
            ax2.set_xlim(0, 2.0 * L_um)
            ax2.grid(True, alpha=0.25, zorder=1)
            ax2.text(
                0.02,
                0.98,
                "No spatial π/2 defects in either device.\n"
                r"Cascade combines spectra: $H(\lambda)=H_1(\lambda)\,H_2(\lambda)$, then renormalize.",
                transform=ax2.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                color="#444",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.92, edgecolor="#ccc"),
            )
        else:
            ax1.fill_between(z_um, 0, env, alpha=0.25, color=col)
            ax1.plot(z_um, env, color=col, lw=2, label=r"$\kappa_{12}$ envelope: apo$(z)\times$samp$(z)$")
            ax1.set_xlabel(r"$z$ (μm)")
            ax1.set_ylabel("Envelope (norm.)", color=col)
            ax1.tick_params(axis="y", labelcolor=col)
            ax1.set_xlim(0, P["L"] * 1e6)
            ax1.grid(True, alpha=0.25)
            ax1b = ax1.twinx()
            ax1b.plot(z_um, Lam_arr * 1e9, color="#4444aa", lw=1.5, ls="--", alpha=0.85, label=r"$\Lambda(z)$ (nm)")
            ax1b.set_ylabel(r"Grating pitch $\Lambda(z)$ (nm)", color="#333399")
            ax1b.tick_params(axis="y", labelcolor="#333399")
            lines1, lab1 = ax1.get_legend_handles_labels()
            lines2, lab2 = ax1b.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, lab1 + lab2, loc="upper right", fontsize=7)

            ax2.plot(z_um_f, phi_z, color="#663399", lw=2)
            ax2.set_xlabel(r"$z$ (μm)")
            ax2.set_ylabel(r"Cumulative $\pi/2$ slip (rad)")
            ax2.set_xlim(0, P["L"] * 1e6)
            ax2.grid(True, alpha=0.25)
            for p in ps_pos:
                ax2.axvline(p * 1e6, color="#aa66cc", lw=0.8, ls=":", alpha=0.7)
            if not ps_pos:
                ax2.text(
                    0.5,
                    0.5,
                    "No phase-shift defects (technique off)",
                    transform=ax2.transAxes,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#888",
                )

        fname = out_dir / f"technique_breakdown_{slug}.png"
        fig.subplots_adjust(left=0.1, right=0.92, top=0.93, bottom=0.06, hspace=0.38)
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved → {fname}", flush=True)


# %%
# ─────────────────────────────────────────────────────────────────────────
# Static comparison figure
# ─────────────────────────────────────────────────────────────────────────

def generate_comparison():
    """
    6-panel comparison showing each technique and the combined result.
    Uses aggressive settings tuned for 15–30 dB local ER.
    """

    # Each config: (title, tech_state)
    configs = [
        (
            "Baseline",
            dict(kappa_mult=1.0,
                 chirp       =dict(on=False, rate=0.8),
                 antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
                 sampled     =dict(on=False, period=15., depth=1.0),
                 sampled_pitch=dict(on=False),
                 phase_shifts=dict(on=False, n=5),
                 cascade     =dict(on=False, delta_Lambda=2.0)),
        ),
        (
            "1. Chirp Λ(z)\n(flat passband)",
            dict(kappa_mult=3.0,
                 chirp       =dict(on=True,  rate=1.5),
                 antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
                 sampled     =dict(on=False, period=15., depth=1.0),
                 sampled_pitch=dict(on=False),
                 phase_shifts=dict(on=False, n=5),
                 cascade     =dict(on=False, delta_Lambda=2.0)),
        ),
        (
            "2. Anti-apodize κ(z)\n(sidelobe peaks up)",
            dict(kappa_mult=3.0,
                 chirp       =dict(on=False, rate=1.5),
                 antiapo     =dict(on=True,  center_dip=0.95, edge_boost=2.5),
                 sampled     =dict(on=False, period=15., depth=1.0),
                 sampled_pitch=dict(on=False),
                 phase_shifts=dict(on=False, n=5),
                 cascade     =dict(on=False, delta_Lambda=2.0)),
        ),
        (
            "3. Sampled grating depth=1\n(true coupling zeros → deep nulls)",
            dict(kappa_mult=3.0,
                 chirp       =dict(on=False, rate=1.5),
                 antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
                 sampled     =dict(on=True,  period=12., depth=1.0),
                 sampled_pitch=dict(on=False),
                 phase_shifts=dict(on=False, n=5),
                 cascade     =dict(on=False, delta_Lambda=2.0)),
        ),
        (
            "4. Phase shifts ×5\n(sharp resonances in stopband)",
            dict(kappa_mult=3.0,
                 chirp       =dict(on=False, rate=1.5),
                 antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
                 sampled     =dict(on=False, period=12., depth=1.0),
                 sampled_pitch=dict(on=False),
                 phase_shifts=dict(on=True,  n=5),
                 cascade     =dict(on=False, delta_Lambda=2.0)),
        ),
        (
            "5. All combined κ×3\n(maximum PUF entropy)",
            dict(kappa_mult=3.0,
                 chirp       =dict(on=True,  rate=1.2),
                 antiapo     =dict(on=True,  center_dip=0.90, edge_boost=2.0),
                 sampled     =dict(on=True,  period=15., depth=1.0),
                 sampled_pitch=dict(on=False),
                 phase_shifts=dict(on=True,  n=4),
                 cascade     =dict(on=True,  delta_Lambda=2.5)),
        ),
    ]

    COLORS = ['#aaaaff','#ff8844','#44ff88','#88aaff','#ff44aa','#ffe066']

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    # fig.patch.set_facecolor('#111128')
    fig.suptitle(
        "Contra-DC Drop Port — Sidelobe Enhancement for PUF  |  Target ER: 15–30 dB\n"
        "Each technique independently, then combined  (κ₁₂ multiplier = 3× for all except baseline)",
        fontsize=12, fontweight='bold', 
    )

    for ax, (title, tech), col in zip(axes.flat, configs, COLORS):
        ax.set_facecolor('#0a0a1a')
        for sp in ax.spines.values():
            sp.set_color('#3a3a5a')

        print(f"  Simulating: {title.split(chr(10))[0]}...", flush=True)
        Hd_dB, _, k12, _, _, _, _, _ = simulate(tech)
        peak, floor, er, n_feats, local_er = compute_metrics(Hd_dB)

        ax.plot(WL_NM, Hd_dB, color=col, lw=1.8, alpha=0.95)
        ax.fill_between(WL_NM, Hd_dB, np.clip(Hd_dB.min()-2,-40,-40),
                        alpha=0.10, color=col)
        ax.axhline(0,   color='white', lw=0.4, ls='--', alpha=0.25)
        ax.axhline(-15, color='#ff6666', lw=0.6, ls=':',  alpha=0.5,
                   label='-15 dB target')
        ax.axhline(-30, color='#ff3333', lw=0.6, ls=':',  alpha=0.5,
                   label='-30 dB target')

        ax.set_ylim(-42, 2)
        ax.set_xlim(WL_NM[0], WL_NM[-1])
        ax.set_title(title, color=col, fontsize=9.5, fontweight='bold', pad=4)
        ax.set_xlabel('Wavelength (nm)', color='#8888aa', fontsize=8)
        ax.set_ylabel('H_drop (dB)',     color='#8888aa', fontsize=8)
        ax.tick_params(colors='#7777aa', labelsize=7)
        ax.grid(True, alpha=0.12, color='#3333aa')

        # ER colour: green if target met, orange if partial, red if not
        er_color = '#44ff44' if local_er >= 15 else ('#ffaa44' if local_er >= 8 else '#ff4444')
        ax.text(0.98, 0.97,
                f"Peak:  {peak:.1f} dB\n"
                f"Floor: {floor:.1f} dB\n"
                f"Local ER: {local_er:.1f} dB\n"
                f"Features: {n_feats}",
                transform=ax.transAxes, color='#ffdd88',
                fontsize=7.5, ha='right', va='top',
                bbox=dict(fc='#050510', alpha=0.8, pad=3))
        # ER badge
        ax.text(0.02, 0.97, f"ER={local_er:.0f}dB",
                transform=ax.transAxes, color=er_color,
                fontsize=9, fontweight='bold', va='top',
                bbox=dict(fc='#050510', alpha=0.8, pad=2))

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out = 'drop_port_techniques.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────
# Interactive explorer
# ─────────────────────────────────────────────────────────────────────────

def run_interactive():
    """
    Full interactive explorer with checkboxes, sliders, and real-time update.
    Press 'Update' after adjusting sliders to recompute.
    """
    # Default technique state
    tech = dict(
        kappa_mult  = 3.0,
        chirp        = dict(on=False, rate=1.2),
        antiapo      = dict(on=False, center_dip=0.90, edge_boost=2.0),
        sampled      = dict(on=False, period=15., depth=1.0),
        sampled_pitch = dict(on=False),
        phase_shifts = dict(on=False, n=5),
        cascade      = dict(on=False, delta_Lambda=2.0),
    )

    # ── Figure layout ──────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 10))
    fig.patch.set_facecolor('#111128')

    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        left=0.06, right=0.97,
        top=0.93, bottom=0.03,
        hspace=0.42, wspace=0.30
    )
    ax_main  = fig.add_subplot(gs[0, 0:2])   # main spectrum (wide)
    ax_prof  = fig.add_subplot(gs[0, 2])      # κ₁₂(z) profile
    ax_info  = fig.add_subplot(gs[1, 0])      # checkboxes
    ax_sld   = fig.add_subplot(gs[1, 1:])     # sliders placeholder

    for ax in [ax_main, ax_prof, ax_info, ax_sld]:
        ax.set_facecolor('#080818')
        for sp in ax.spines.values():
            sp.set_color('#3a3a6a')
    ax_info.axis('off')
    ax_sld.axis('off')

    fig.text(0.5, 0.96,
             "Drop Port Explorer — Tune for 15–30 dB Extinction Ratio",
             ha='center', fontsize=13, fontweight='bold', color='#ddddff')

    # ── Checkboxes ─────────────────────────────────────────────────
    TECH_LABELS = ['1. Chirp  Λ(z)', '2. Anti-apodize', '3. Sampled grating',
                   '4. Phase shifts', '5. Cascade ×2']
    TECH_KEYS   = ['chirp','antiapo','sampled','phase_shifts','cascade']
    TECH_COLORS = ['#ff8844','#44ff88','#88aaff','#ff44aa','#ffe066']

    ax_cb = fig.add_axes([0.06, 0.08, 0.17, 0.32], facecolor='#0d0d25')
    chk   = CheckButtons(ax_cb, TECH_LABELS,
                         actives=[tech[k]['on'] for k in TECH_KEYS])
    chk.ax.set_title('Techniques  (toggle on/off)', color='#aaaaee', fontsize=9)
    chk.set_label_props({'color': TECH_COLORS})
    chk.set_check_props({'facecolor': TECH_COLORS, 'alpha': [0.5]*5})
    for lbl, col in zip(chk.labels, TECH_COLORS):
        
        lbl.set_fontsize(9)

    # ── Sliders ─────────────────────────────────────────────────────
    def sl(rect, label, lo, hi, init, step=None, color='#5577ff'):
        a = fig.add_axes(rect, facecolor='#14143a')
        s = Slider(a, label, lo, hi, valinit=init, color=color,
                   track_color='#1e1e4a')
        s.label.set_color('#ccccff'); s.label.set_fontsize(8)
        s.valtext.set_color('#ffdd88'); s.valtext.set_fontsize(8)
        if step: s.valstep = step
        return s

    X = 0.30;  W = 0.16;  H = 0.028;  SP = 0.046

    def r(row): return [X, 0.38 - row*SP, W, H]

    s_km   = sl(r(0), 'κ₁₂ multiplier',    0.5, 6.0, 3.0,  color='#ff6600')
    s_cr   = sl(r(1), 'Chirp rate (nm)',    0.1, 3.0, 1.2,  color='#ff8844')
    s_cd   = sl(r(2), 'Center dip',         0.0, 1.0, 0.90, color='#44ff88')
    s_eb   = sl(r(3), 'Edge boost',         0.0, 4.0, 2.0,  color='#44ff88')
    s_sp   = sl(r(4), 'Sample period (μm)',  5., 60., 15.,  color='#88aaff')
    s_sd   = sl(r(5), 'Sample depth',       0.0, 1.0, 1.0,  color='#88aaff')
    s_nps  = sl(r(6), 'N phase shifts',     1,   15,  5,    color='#ff44aa', step=1)
    s_cas  = sl(r(7), 'Cascade ΔΛ (nm)',    0.1, 5.0, 2.0,  color='#ffe066')

    # ── Buttons ────────────────────────────────────────────────────
    def btn(rect, label, fc='#1a2a5a'):
        a = fig.add_axes(rect, facecolor=fc)
        b = Button(a, label, color=fc, hovercolor='#2a3a8a')
        b.label.set_color('#ffffff'); b.label.set_fontsize(9)
        return b

    b_upd  = btn([0.52, 0.055, 0.10, 0.033], '▶ Update')
    b_rst  = btn([0.63, 0.055, 0.08, 0.033], 'Reset')
    b_all  = btn([0.72, 0.055, 0.08, 0.033], 'All ON')
    b_best = btn([0.81, 0.055, 0.10, 0.033], '★ Best ER',  '#3a1a5a')

    # ── Initial plot ────────────────────────────────────────────────
    Hd0, _, k12_0, _, z0, _, _, _ = simulate(tech)
    peak0, floor0, er0, nf0, ler0 = compute_metrics(Hd0)

    [ln_spec] = ax_main.plot(WL_NM, Hd0, color='#44aaff', lw=2)
    ax_main.fill_between(WL_NM, Hd0, -42, alpha=0.08, color='#44aaff')
    ax_main.axhline( 0,  color='white',   lw=0.5, ls='--', alpha=0.25)
    hl15 = ax_main.axhline(-15, color='#ff6666', lw=0.8, ls=':', alpha=0.6,
                            label='-15 dB target')
    hl30 = ax_main.axhline(-30, color='#ff3333', lw=0.8, ls=':', alpha=0.6,
                            label='-30 dB target')
    ax_main.set_ylim(-42, 2); ax_main.set_xlim(WL_NM[0], WL_NM[-1])
    ax_main.set_xlabel('Wavelength (nm)', color='#aaaaff', fontsize=10)
    ax_main.set_ylabel('H_drop (dB)',     color='#aaaaff', fontsize=10)
    ax_main.set_title('Drop port response', color='#ccccff', fontsize=11)
    ax_main.tick_params(colors='#8888aa')
    ax_main.grid(True, alpha=0.13, color='#3333aa')
    ax_main.legend(fontsize=8, loc='lower right',
                   facecolor='#0a0a1a', labelcolor='#dddddd')

    txt_metrics = ax_main.text(
        0.01, 0.97, '', transform=ax_main.transAxes,
        color='#ffdd88', fontsize=9, va='top',
        bbox=dict(fc='#050510', alpha=0.8, pad=3)
    )
    txt_metrics.set_text(
        f"Peak: {peak0:.1f} dB  |  Floor: {floor0:.1f} dB  |  "
        f"Local ER: {ler0:.1f} dB  |  Features: {nf0}"
    )

    # κ₁₂(z) profile
    z_um = z0 * 1e6
    [ln_k] = ax_prof.plot(z_um, k12_0/P['kappa12'], color='#ff8844', lw=2)
    ax_prof.axhline(1.0, color='white', lw=0.5, ls='--', alpha=0.3)
    ax_prof.set_xlabel('z (μm)', color='#aaaaff', fontsize=9)
    ax_prof.set_ylabel('κ₁₂(z) / κ₀', color='#aaaaff', fontsize=9)
    ax_prof.set_title('Coupling profile', color='#ccccff', fontsize=10)
    ax_prof.tick_params(colors='#8888aa', labelsize=7)
    ax_prof.grid(True, alpha=0.13, color='#3333aa')

    txt_status = fig.text(0.52, 0.41, 'Ready.', color='#88ff88',
                          fontsize=9, va='top')

    # ── Update function ─────────────────────────────────────────────
    def update(_=None):
        tech['kappa_mult']              = s_km.val
        tech['chirp']['rate']           = s_cr.val
        tech['antiapo']['center_dip']   = s_cd.val
        tech['antiapo']['edge_boost']   = s_eb.val
        tech['sampled']['period']        = s_sp.val
        tech['sampled']['depth']         = s_sd.val
        tech['phase_shifts']['n']        = int(round(s_nps.val))
        tech['cascade']['delta_Lambda']  = s_cas.val

        txt_status.set_text('Computing...'); txt_status.set_color('#ffdd44')
        fig.canvas.draw(); plt.pause(0.01)

        Hd, _, k12, _, z, _, _, _ = simulate(tech)
        peak, floor, er, nf, ler = compute_metrics(Hd)

        ln_spec.set_ydata(Hd)
        ax_main.set_ylim(min(-42, floor-3), 2)
        ln_k.set_ydata(k12/P['kappa12'])
        ax_prof.set_ylim(-0.1, max(1.5, np.max(k12/P['kappa12'])*1.05))

        er_color = '#44ff44' if ler >= 15 else ('#ffaa44' if ler >= 8 else '#ff6666')
        txt_metrics.set_text(
            f"Peak: {peak:.1f} dB  |  Floor: {floor:.1f} dB  |  "
            f"Local ER: "
        )
        txt_metrics.set_text(
            f"Peak: {peak:.1f} dB  |  Floor: {floor:.1f} dB  |  "
            f"Local ER: {ler:.1f} dB  |  Features: {nf}"
        )
        txt_metrics.set_color(er_color)

        status = '✓ Target met!' if ler >= 15 else f'ER={ler:.1f} dB (target ≥15)'
        txt_status.set_text(status)
        txt_status.set_color('#44ff88' if ler >= 15 else '#ffaa44')
        fig.canvas.draw()

    def on_check(label):
        k = TECH_KEYS[TECH_LABELS.index(label)]
        tech[k]['on'] = not tech[k]['on']
        update()

    def on_reset(_):
        for k in TECH_KEYS:
            tech[k]['on'] = False
        for i in range(len(TECH_KEYS)):
            if chk.get_status()[i]:
                chk.set_active(i)
        update()

    def on_all_on(_):
        for i, k in enumerate(TECH_KEYS):
            tech[k]['on'] = True
            if not chk.get_status()[i]:
                chk.set_active(i)
        update()

    def on_best(_):
        """Load the best known settings for high ER."""
        settings = dict(kappa_mult=3.0, chirp_rate=1.2,
                        center_dip=0.90, edge_boost=2.0,
                        period=15., depth=1.0, n_ps=4,
                        delta_Lambda=2.5)
        s_km.set_val(settings['kappa_mult'])
        s_cr.set_val(settings['chirp_rate'])
        s_cd.set_val(settings['center_dip'])
        s_eb.set_val(settings['edge_boost'])
        s_sp.set_val(settings['period'])
        s_sd.set_val(settings['depth'])
        s_nps.set_val(settings['n_ps'])
        s_cas.set_val(settings['delta_Lambda'])
        for i, k in enumerate(TECH_KEYS):
            tech[k]['on'] = True
            if not chk.get_status()[i]:
                chk.set_active(i)
        update()

    chk.on_clicked(on_check)
    b_upd.on_clicked(update)
    b_rst.on_clicked(on_reset)
    b_all.on_clicked(on_all_on)
    b_best.on_clicked(on_best)

    plt.show()


# ─────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Generating technique breakdown figures (baseline + techniques incl. sampled pitch + fabrication)...")
    generate_technique_figures()
    print("Generating comparison figure (6 panels)...")
    generate_comparison()
    print("Launching interactive explorer...")
    print("  Press '★ Best ER' for optimal 15-30 dB settings")
    run_interactive()
          
