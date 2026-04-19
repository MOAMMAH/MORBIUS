"""
Inter-Hamming distance comparison across PUF techniques.

5 device variants per technique (process variation → additive complex Gaussian
noise on H_drop for deterministic-design techniques; distinct chip_seeds with
piecewise CMT for the fabrication-defect technique).

For each technique the C(5,2)=10 pairwise inter-device HDs are computed via
the WDM fingerprint pipeline (same as one_puf_two_chiplet / siph_puf_model):
  NRZ challenge → apply_puf (freq-domain H_drop filter) → quantise → SHA-256 key

Output: inter_hd_comparison.png
"""

import sys
from pathlib import Path
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Path setup ──────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_DEV  = _HERE.parent
for _p in [str(_HERE), str(_DEV)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import techniques_breakdown as tb   # physics: simulate(), run_fabrication_defect_breakdown()
import one_puf_two_chiplet  as oc   # WDM pipeline helpers

# ── WDM / key-gen config (matches siph_puf_model.py defaults) ───────────────
N_DEVICES    = 10
N_CHANNELS   = 4
LAMBDA0_NM   = 1520.0
CH_SPACING   = 1.2      # nm between carriers
N_BITS       = 128
SPS          = 32
BIT_RATE     = 25e9
N_SAMP_CH    = 128
N_BITS_QUANT = 4
CHANNEL_SEEDS = [42, 137, 256, 999]   # one RNG seed per WDM channel

# Carrier combs (chip-A and chip-B, same WDM grid as siph_puf_model)
wl_a_nm, wl_b_nm = oc.make_interleaved_wavelength_grids_nm(
    LAMBDA0_NM, CH_SPACING, N_CHANNELS
)

# Pre-build challenges + waveforms once (shared across all techniques)
_challenges = [oc.make_challenge(N_BITS, s) for s in CHANNEL_SEEDS]
_waveforms  = [oc.nrz(c, SPS) for c in _challenges]

# ── Technique definitions (mirror techniques_breakdown case list) ─────────────
TECHNIQUES = {
    "Baseline": dict(
        kappa_mult=1.0,
        chirp       =dict(on=False, rate=0.8),
        antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
        sampled     =dict(on=False, period=15.,  depth=1.0),
        sampled_pitch=dict(on=False),
        phase_shifts=dict(on=False, n=5),
        cascade     =dict(on=False, delta_Lambda=2.0),
    ),
    "Chirp": dict(
        kappa_mult=3.0,
        chirp       =dict(on=True,  rate=1.5),
        antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
        sampled     =dict(on=False, period=15.,  depth=1.0),
        sampled_pitch=dict(on=False),
        phase_shifts=dict(on=False, n=5),
        cascade     =dict(on=False, delta_Lambda=2.0),
    ),
    "Sampled": dict(
        kappa_mult=3.0,
        chirp       =dict(on=False, rate=1.5),
        antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
        sampled     =dict(on=True,  period=12.,  depth=1.0),
        sampled_pitch=dict(on=False),
        phase_shifts=dict(on=False, n=5),
        cascade     =dict(on=False, delta_Lambda=2.0),
    ),
    "Phase Shifts": dict(
        kappa_mult=3.0,
        chirp       =dict(on=False, rate=1.5),
        antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
        sampled     =dict(on=False, period=12.,  depth=1.0),
        sampled_pitch=dict(on=False),
        phase_shifts=dict(on=True,  n=5),
        cascade     =dict(on=False, delta_Lambda=2.0),
    ),
    "Combined": dict(
        kappa_mult=3.0,
        chirp       =dict(on=True,  rate=1.2),
        antiapo     =dict(on=True,  center_dip=0.90, edge_boost=2.0),
        sampled     =dict(on=True,  period=15.,  depth=1.0),
        sampled_pitch=dict(on=False),
        phase_shifts =dict(on=True,  n=4),
        cascade      =dict(on=False, delta_Lambda=2.5),
    ),
}

COLORS = ["#7f8c8d", "#ff8844", "#88aaff", "#ff44aa", "#b565d8", "#c0392b"]


# ── Process-variation parameters ─────────────────────────────────────────────
# Physical spread values calibrated to a typical SiPh foundry run:
#   sigma_Lambda_nm : grating pitch  (±0.5 nm  → ±0.17%  of 300 nm)
#   sigma_kappa_rel : coupling κ₁₂   (±12%  relative)
#   sigma_n         : waveguide n_eff (±0.003)
SIGMA_LAMBDA_NM = 0.1   # ±0.5–1 nm waveguide width → ~0.1 nm effective pitch shift
SIGMA_KAPPA_REL = 0.12
SIGMA_N         = 0.001   # ±1 nm width tolerance → ~0.001 n_eff shift


# ── Core helpers ─────────────────────────────────────────────────────────────

def _fingerprint_from_h(h_grid, wl_grid_m, wl_nm_array):
    """WDM fingerprint bits for one device H_drop and one carrier comb."""
    wl_m = np.asarray(wl_nm_array) * 1e-9
    responses = [
        oc.apply_puf(_waveforms[ci], wl_m[ci], BIT_RATE, SPS, wl_grid_m, h_grid)
        for ci in range(N_CHANNELS)
    ]
    _key, fp = oc.make_key(responses, N_SAMP_CH, N_BITS_QUANT)
    return fp


def hamming_distance(bits_a: np.ndarray, bits_b: np.ndarray) -> int:
    """Bit-wise Hamming distance between two equal-length bit arrays."""
    n = min(len(bits_a), len(bits_b))
    return int(np.sum(bits_a[:n] != bits_b[:n]))


def _make_variation_device(tech: dict, n_devices: int, rng) -> list:
    """
    Return n_devices complex H_drop arrays simulated with independently drawn
    physical parameter perturbations around the nominal design:

      Lambda0  ← Lambda0_nom + N(0, sigma_Lambda)      [grating pitch shift]
      kappa12  ← kappa12_nom × (1 + N(0, sigma_kappa)) [coupling spread]
      n1_0,n2_0 ← nom + N(0, sigma_n)                  [index offset]

    Temporarily patches the tb.P global, re-runs the full transfer-matrix
    simulation for each device, then restores tb.P.  This gives genuine
    spectral shifts rather than post-hoc noise on H_drop.

    Returns list of n_devices complex ndarrays on tb.WL_M.
    """
    # Save nominal params we will perturb
    nom = {k: tb.P[k] for k in ("Lambda0", "kappa12", "n1_0", "n2_0")}
    variants = []
    try:
        for _ in range(n_devices):
            tb.P["Lambda0"] = nom["Lambda0"] + rng.normal(0, SIGMA_LAMBDA_NM * 1e-9)
            tb.P["kappa12"] = nom["kappa12"] * (1.0 + rng.normal(0, SIGMA_KAPPA_REL))
            tb.P["n1_0"]    = nom["n1_0"] + rng.normal(0, SIGMA_N)
            tb.P["n2_0"]    = nom["n2_0"] + rng.normal(0, SIGMA_N)
            _, h_var, *_ = tb.simulate(tech)
            mx = np.max(np.abs(h_var))
            if mx > 1e-9:
                h_var = h_var / mx
            variants.append(h_var)
    finally:
        # Always restore, even if simulate() raises
        tb.P.update(nom)
    return variants


def _make_defect_devices(n_devices: int) -> list:
    """
    n_devices fabrication-defect variants via piecewise CMT with distinct
    chip_seeds — true physics-level process variation, no ad-hoc noise.
    Returns list of complex H_drop arrays on tb.WL_M.
    """
    device_seeds = [1001, 2002, 3003, 4004, 5005, 6006, 7007, 8008, 9009, 1010]
    hole_mask = tb._puf_make_hole_mask(tb.N_SECT, 0.12, global_seed=0xF1ED)

    puf_kw_base = dict(
        ng1=tb.P["ng1"],   ng2=tb.P["ng2"],   wl0=tb.P["wl0"],
        kappa11=tb.P["kappa11"], kappa12=tb.P["kappa12"], kappa22=tb.P["kappa22"],
        loss_dBcm=tb.P["loss_dBcm"],
        Lambda=float(tb.P["Lambda0"]),
        L=float(tb.P["L"]),
        ka1=tb.P["ka1"],   ka2=tb.P["ka2"],
    )

    variants = []
    for seed in device_seeds[:n_devices]:
        ks, dn, dn1g, dn2g = tb._puf_make_defect_profile(
            seed, hole_mask,
            sigma_dw=0.052,
            delta_n_hole_min=-0.001,
            delta_n_hole_max=-0.086,
            sigma_neff=0.019,
            corr_len=3,
        )
        puf_kw = {**puf_kw_base,
                  "n1_0": float(tb.P["n1_0"] + dn1g),
                  "n2_0": float(tb.P["n2_0"] + dn2g)}
        H = np.zeros(len(tb.WL_M), dtype=complex)
        for wi, wl in enumerate(tb.WL_M):
            H[wi] = tb._h_drop_cmt_piecewise_one_wl(wl, puf_kw, ks, dn)
        mx = np.max(np.abs(H))
        if mx > 1e-9:
            H = H / mx
        variants.append(H)
    return variants


def pairwise_inter_hd(h_variants: list) -> list:
    """
    All C(n,2) pairwise inter-device Hamming distances (%) for a list of
    H_drop variants.  Both chip-A and chip-B carrier combs are used and
    their fingerprints concatenated before comparison (richer bit vector).

    Returns list of HD fractions in %.
    """
    wl_grid_m = tb.WL_M
    fps = []
    for h in h_variants:
        fp_a = _fingerprint_from_h(h, wl_grid_m, wl_a_nm)
        fp_b = _fingerprint_from_h(h, wl_grid_m, wl_b_nm)
        fps.append(np.concatenate([fp_a, fp_b]))

    hds = []
    n_bits_total = len(fps[0])
    for i, j in combinations(range(len(fps)), 2):
        hd = hamming_distance(fps[i], fps[j])
        hds.append(hd / n_bits_total * 100.0)
    return hds


# ── Simulation ────────────────────────────────────────────────────────────────

def run_all(n_devices=N_DEVICES):
    rng = np.random.default_rng(0xDEAD_BEEF)
    results = {}

    for name, tech in TECHNIQUES.items():
        print(f"[{name}] simulating {n_devices} variants …", flush=True)
        variants = _make_variation_device(tech, n_devices, rng)
        hds = pairwise_inter_hd(variants)
        results[name] = hds
        print(f"  inter-HD: {np.mean(hds):.1f}% ± {np.std(hds):.1f}%  "
              f"(range {min(hds):.1f}–{max(hds):.1f}%)", flush=True)

    print(f"[Fab Defects] simulating {n_devices} devices (piecewise CMT) …", flush=True)
    variants_def = _make_defect_devices(n_devices)
    hds_def = pairwise_inter_hd(variants_def)
    results["Fab Defects"] = hds_def
    print(f"  inter-HD: {np.mean(hds_def):.1f}% ± {np.std(hds_def):.1f}%  "
          f"(range {min(hds_def):.1f}–{max(hds_def):.1f}%)", flush=True)

    return results


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_inter_hd(results: dict, out_path=None):
    if out_path is None:
        out_path = _HERE / "inter_hd_comparison.png"

    names  = list(results.keys())
    values = [results[n] for n in names]
    n_pairs = len(values[0])

    fig, ax = plt.subplots(figsize=(12, 5.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    rng_jit = np.random.default_rng(7)
    for xi, (name, hds, col) in enumerate(zip(names, values, COLORS)):
        jitter = rng_jit.uniform(-0.18, 0.18, len(hds))
        ax.scatter(xi + jitter, hds, s=70, color=col, alpha=0.70,
                   zorder=4, edgecolors="0.25", linewidths=0.6)
        mean = np.mean(hds)
        std  = np.std(hds)
        ax.errorbar(xi, mean, yerr=std, fmt="D", color=col, ms=10,
                    capsize=7, capthick=2.0, lw=2.4, zorder=5,
                    ecolor="0.20", markeredgecolor="0.15", markeredgewidth=0.8)

    ax.axhline(50, color="k", lw=1.3, ls="--", alpha=0.55, label="Ideal 50 %")
    ax.fill_between([-0.5, len(names) - 0.5], 45, 55,
                    alpha=0.07, color="k", label="±5 % band")

    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=10.5, rotation=12, ha="right")
    ax.set_ylabel("Inter-device Hamming Distance (%)", fontsize=11)
    ax.set_title(
        f"PUF Inter-HD Comparison — {N_DEVICES} devices per technique  "
        f"(C({N_DEVICES},2)={n_pairs} pairs)\n"
        f"WDM: {N_CHANNELS} ch · {N_SAMP_CH} samp/ch · {N_BITS_QUANT}-bit quant  "
        f"(variation: σ_Λ={SIGMA_LAMBDA_NM} nm · σ_κ={SIGMA_KAPPA_REL:.0%} · σ_n={SIGMA_N})  "
        f"(diamonds = mean ± σ)",
        fontsize=9.5, fontweight="bold",
    )
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(0, 85)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=9, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\nSaved → {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = run_all()
    plot_inter_hd(results)
