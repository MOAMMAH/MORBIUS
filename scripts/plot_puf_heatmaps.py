#!/usr/bin/env python3
"""
PUF physical-layer heatmaps.

Panel 1 — H_drop spectrum vs kappa_mult
  X: wavelength (nm), Y: kappa_mult, Z (color): |H_drop|² (dB)
  Shows how coupling strength shapes the PUF response landscape.

Panel 2 — Fingerprint bit matrix (chip A vs chip B)
  Rows: WDM channels, Cols: quantised bit positions
  Side-by-side comparison; difference mask overlay.

Panel 3 — Inter-chip Hamming distance heatmap (seed grid)
  X: chip-A RNG seed index, Y: chip-B RNG seed index
  Color: Hamming fraction → reveals how much key diversity the PUF produces.

Panel 4 — |H_drop| at WDM carrier wavelengths (chip A & B)
  X: channel index, Y: wavelength offset from λ₀
  Color: |H_drop|  — shows which carriers sit on peaks vs nulls.

Output: outputs/puf_heatmaps.png
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEV_DIR   = _REPO_ROOT / "siph_modles" / "dev"
for p in [str(_REPO_ROOT), str(_DEV_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

import one_puf_two_chiplet as dev

# ── Sweep parameters ─────────────────────────────────────────────────────────
KAPPA_MULTS   = np.linspace(0.5, 5.0, 30)
N_SEEDS       = 16          # grid size for Hamming heatmap
N_CHANNELS    = 4
BIT_RATE      = 25e9
SPS           = 32
N_BITS        = 128
N_SAMPLES_PCH = 128
N_BITS_QUANT  = 4
SEED_BASE     = 42


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_tech(kappa_mult):
    t = copy.deepcopy(dev.TECH_COMBINED)
    t["kappa_mult"] = float(kappa_mult)
    return t


def spectrum_db(kappa_mult):
    hd_db, _, _, _, _ = dev.simulate(make_tech(kappa_mult))
    return hd_db


def get_h_grid(kappa_mult=3.0):
    _, h, _, _, _ = dev.simulate(make_tech(kappa_mult))
    return h


def chip_fingerprint(h_grid, wl_nm_array, seeds_per_ch):
    waveforms = [dev.nrz(dev.make_challenge(N_BITS, s), SPS) for s in seeds_per_ch]
    fp_parts  = []
    for ch_i, wl_nm in enumerate(wl_nm_array):
        r = dev.apply_puf(waveforms[ch_i], wl_nm * 1e-9, BIT_RATE, SPS, dev.WL_M, h_grid)
        samples = dev.extract_fingerprint(r, N_SAMPLES_PCH)
        fp_parts.append(dev.quantize(samples, N_BITS_QUANT))
    return np.array(fp_parts)   # shape (N_CHANNELS, N_SAMPLES_PCH * N_BITS_QUANT)


def hamming_frac(fp_a, fp_b):
    flat_a = fp_a.ravel()
    flat_b = fp_b.ravel()
    n = min(len(flat_a), len(flat_b))
    return np.sum(flat_a[:n] != flat_b[:n]) / n


# ── Panel 1: H_drop spectrum vs kappa_mult ───────────────────────────────────

def panel1_spectrum_heatmap(ax):
    print("  Panel 1: spectrum vs kappa_mult sweep...")
    Z = np.array([spectrum_db(km) for km in KAPPA_MULTS])   # (30, 300)
    im = ax.imshow(
        Z,
        aspect="auto",
        origin="lower",
        extent=[dev.WL_NM[0], dev.WL_NM[-1], KAPPA_MULTS[0], KAPPA_MULTS[-1]],
        cmap="inferno",
        vmin=-35, vmax=0,
    )
    ax.set_xlabel("Wavelength (nm)", fontsize=9)
    ax.set_ylabel("κ multiplier", fontsize=9)
    ax.set_title("H_drop (dB) vs wavelength & coupling strength", fontsize=9, fontweight="bold")
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="4%", pad=0.05)
    plt.colorbar(im, cax=cax, label="|H_drop|² (dB)")
    # Mark WDM carrier positions
    for wl in np.concatenate([dev.WL_CHIP_A_NM, dev.WL_CHIP_B_NM]):
        ax.axvline(wl, color="cyan", lw=0.6, alpha=0.5)


# ── Panel 2: Fingerprint bit matrix chip A vs chip B ─────────────────────────

def panel2_fingerprint(ax_a, ax_b, ax_diff):
    print("  Panel 2: fingerprint bit matrices...")
    h_grid = get_h_grid()
    rng    = np.random.default_rng(SEED_BASE)
    seeds  = [int(rng.integers(0, 2**31)) for _ in range(N_CHANNELS)]

    fp_a = chip_fingerprint(h_grid, dev.WL_CHIP_A_NM, seeds)
    fp_b = chip_fingerprint(h_grid, dev.WL_CHIP_B_NM, seeds)
    diff  = (fp_a != fp_b).astype(float)

    kw = dict(aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1,
              interpolation="nearest")

    ax_a.imshow(fp_a, **kw)
    ax_a.set_title("Chip A fingerprint", fontsize=9, fontweight="bold")
    ax_a.set_xlabel("Bit index", fontsize=8)
    ax_a.set_ylabel("WDM channel", fontsize=8)
    ax_a.set_yticks(range(N_CHANNELS))

    ax_b.imshow(fp_b, **kw)
    ax_b.set_title("Chip B fingerprint", fontsize=9, fontweight="bold")
    ax_b.set_xlabel("Bit index", fontsize=8)
    ax_b.set_yticks(range(N_CHANNELS))

    im_d = ax_diff.imshow(diff, aspect="auto", origin="lower",
                           cmap="RdYlGn_r", vmin=0, vmax=1,
                           interpolation="nearest")
    ax_diff.set_title(f"Bit difference  (HD={diff.mean():.3f})", fontsize=9, fontweight="bold")
    ax_diff.set_xlabel("Bit index", fontsize=8)
    ax_diff.set_yticks(range(N_CHANNELS))
    div = make_axes_locatable(ax_diff)
    cax = div.append_axes("right", size="4%", pad=0.05)
    plt.colorbar(im_d, cax=cax, label="mismatch")


# ── Panel 3: Hamming heatmap over seed grid ───────────────────────────────────

def panel3_hamming_heatmap(ax):
    print(f"  Panel 3: {N_SEEDS}×{N_SEEDS} Hamming heatmap...")
    h_grid  = get_h_grid()
    rng     = np.random.default_rng(SEED_BASE)
    seed_sets = [
        [int(rng.integers(0, 2**31)) for _ in range(N_CHANNELS)]
        for _ in range(N_SEEDS)
    ]

    HD = np.zeros((N_SEEDS, N_SEEDS))
    for i, sa in enumerate(seed_sets):
        fp_a = chip_fingerprint(h_grid, dev.WL_CHIP_A_NM, sa)
        for j, sb in enumerate(seed_sets):
            fp_b = chip_fingerprint(h_grid, dev.WL_CHIP_B_NM, sb)
            HD[i, j] = hamming_frac(fp_a, fp_b)

    im = ax.imshow(HD, aspect="auto", origin="lower",
                   cmap="coolwarm", vmin=0.3, vmax=0.7, interpolation="nearest")
    ax.set_xlabel("Chip-B challenge seed index", fontsize=9)
    ax.set_ylabel("Chip-A challenge seed index", fontsize=9)
    ax.set_title("Inter-chip Hamming fraction (ideal ≈ 0.5)", fontsize=9, fontweight="bold")
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="4%", pad=0.05)
    plt.colorbar(im, cax=cax, label="HD fraction")


# ── Panel 4: |H_drop| at WDM carriers ────────────────────────────────────────

def panel4_wdm_response(ax):
    print("  Panel 4: |H_drop| at WDM carriers vs kappa_mult...")
    kappa_vals = np.linspace(0.5, 5.0, 40)
    all_wl     = np.concatenate([dev.WL_CHIP_A_NM, dev.WL_CHIP_B_NM])   # 8 carriers
    labels     = (
        [f"A{i}" for i in range(N_CHANNELS)] +
        [f"B{i}" for i in range(N_CHANNELS)]
    )

    H_at_carriers = np.zeros((len(kappa_vals), len(all_wl)))
    for ki, km in enumerate(kappa_vals):
        h = get_h_grid(km)
        for ci, wl_nm in enumerate(all_wl):
            wl_m = wl_nm * 1e-9
            h_re = float(np.interp(wl_m, dev.WL_M, np.real(h)))
            h_im = float(np.interp(wl_m, dev.WL_M, np.imag(h)))
            H_at_carriers[ki, ci] = abs(complex(h_re, h_im))

    im = ax.imshow(
        H_at_carriers.T,
        aspect="auto", origin="lower",
        extent=[kappa_vals[0], kappa_vals[-1], 0, len(all_wl)],
        cmap="viridis", vmin=0, vmax=1,
    )
    ax.set_yticks(np.arange(len(all_wl)) + 0.5)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("κ multiplier", fontsize=9)
    ax.set_title("|H_drop| at WDM carriers vs coupling strength", fontsize=9, fontweight="bold")
    ax.axhline(N_CHANNELS, color="white", lw=1.2, ls="--", alpha=0.7)
    ax.text(0.98, 0.73, "Chip A", transform=ax.transAxes, color="white",
            fontsize=8, ha="right", va="bottom")
    ax.text(0.98, 0.18, "Chip B", transform=ax.transAxes, color="white",
            fontsize=8, ha="right", va="bottom")
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="4%", pad=0.05)
    plt.colorbar(im, cax=cax, label="|H_drop|")


# ── Compose figure ────────────────────────────────────────────────────────────

def main():
    print("Generating PUF heatmaps...")

    fig = plt.figure(figsize=(16, 14))
    fig.patch.set_facecolor("white")

    # Layout: 3 rows
    #   row 0: panel 1 (full width)
    #   row 1: panel 2 (three side-by-side sub-panels)
    #   row 2: panel 3 | panel 4

    gs  = fig.add_gridspec(3, 6, hspace=0.48, wspace=0.55)

    ax1      = fig.add_subplot(gs[0, :])
    ax2a     = fig.add_subplot(gs[1, 0:2])
    ax2b     = fig.add_subplot(gs[1, 2:4])
    ax2diff  = fig.add_subplot(gs[1, 4:6])
    ax3      = fig.add_subplot(gs[2, 0:3])
    ax4      = fig.add_subplot(gs[2, 3:6])

    panel1_spectrum_heatmap(ax1)
    panel2_fingerprint(ax2a, ax2b, ax2diff)
    panel3_hamming_heatmap(ax3)
    panel4_wdm_response(ax4)

    fig.suptitle(
        "Contra-DC SiPh PUF — Physical-Layer Analysis",
        fontsize=13, fontweight="bold", y=0.995,
    )

    out = _REPO_ROOT / "outputs" / "puf_heatmaps.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
