#!/usr/bin/env python3
"""
CDC design-parameter heatmaps  (paper figure)
=============================================

Sweeps the primary design knobs of the silicon-photonic contra-directional
coupler model in ``siph_modles/CDC.py`` (Shi et al., Opt. Express 2013) and
produces a 2x2 paper-quality figure summarising how the filter response
depends on each parameter.

Panels
------
(a) Drop peak transmission [dB]    over (kappa12, L)   at fixed Lambda
(b) 3-dB drop bandwidth   [nm]     over (kappa12, L)   at fixed Lambda
(c) Through extinction at lambda_D over (kappa12, L)   at fixed Lambda
(d) Drop centre wavelength lambda_D [nm] over (Lambda, n_avg)

The (kappa12, L) panels share the same axes and the same fiducial design
marker (the Shi 2013 fit values: kappa12 = 16300 /m, L = 210 um), which
makes the design trade-offs across drop strength, bandwidth, and through
extinction directly comparable.  Panel (d) maps the Bragg condition
``lambda_D ~= Lambda * (n1 + n2)`` and shows the locus of (Lambda, n_avg)
that places the drop at 1550 nm.

Outputs (in ``outputs/``)
-------------------------
- ``cdc_design_heatmaps.png``    — figure (paper-ready, 300 dpi)
- ``cdc_design_heatmaps.npz``    — cached sweep data (re-used unless
  ``--recompute`` is passed)

Run from repo root:
    python scripts/run_cdc_design_heatmap.py
    python scripts/run_cdc_design_heatmap.py --recompute --n-grid 32
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from siph_modles.CDC import make_transfer_matrix, solve_ports  # noqa: E402

FONT_DELTA = 5


# ─────────────────────────────────────────────────────────────────────────────
# Reference (paper) design point  (Shi et al. 2013, Table 1 fit)
# ─────────────────────────────────────────────────────────────────────────────

WL0_REF       = 1.550e-6        # design wavelength (m)
N1_REF        = 2.580
N2_REF        = 2.490
NG1_REF       = 3.65
NG2_REF       = 3.55
KAPPA12_REF   = 16300.0         # /m, contra-DC inter-waveguide coupling
L_REF         = 210e-6          # device length, m
LOSS_DBCM_REF = 5.0
KAPPA_INTRA   = 0.0             # kappa11 = kappa22 set to zero for the
                                # design heatmaps.  Intra-waveguide back-
                                # reflection adds passband ripple but does
                                # not change peak/BW qualitatively.

# Sweep ranges
KAPPA_LO, KAPPA_HI = 4_000.0, 30_000.0      # /m
L_LO_UM,  L_HI_UM  = 60.0, 400.0            # um

N_AVG_LO, N_AVG_HI = 2.40, 2.70             # average effective index
DELTA_N            = N1_REF - N2_REF        # held fixed across the (Lambda, n_avg) map
LAMBDA_LO_NM, LAMBDA_HI_NM = 280.0, 320.0   # grating pitch, nm


# ─────────────────────────────────────────────────────────────────────────────
# Per-design metric evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _design_metrics(
    *,
    kappa12: float,
    L: float,
    Lambda: float,
    n1_0: float = N1_REF,
    n2_0: float = N2_REF,
    kappa11: float = KAPPA_INTRA,
    kappa22: float = KAPPA_INTRA,
    loss_dBcm: float = LOSS_DBCM_REF,
    wl_lo_nm: float = 1525.0,
    wl_hi_nm: float = 1575.0,
    n_wl: int = 251,
) -> tuple[float, float, float, float]:
    """Return (drop_peak_dB, bw_3dB_nm, through_ER_dB, lambdaD_nm)."""
    wl_nm = np.linspace(wl_lo_nm, wl_hi_nm, n_wl)
    Td = np.empty(n_wl)
    Tt = np.empty(n_wl)
    for i, w_nm in enumerate(wl_nm):
        C = make_transfer_matrix(
            wl=w_nm * 1e-9,
            n1_0=n1_0, n2_0=n2_0,
            ng1=NG1_REF, ng2=NG2_REF,
            wl0=WL0_REF,
            kappa11=kappa11, kappa12=kappa12, kappa22=kappa22,
            loss_dBcm=loss_dBcm, Lambda=Lambda, L=L,
        )
        Tt[i], Td[i] = solve_ports(C)

    Td_dB = 10.0 * np.log10(np.clip(Td, 1e-12, 1.0))
    Tt_dB = 10.0 * np.log10(np.clip(Tt, 1e-12, 1.0))

    ipeak = int(np.argmax(Td))
    drop_peak_dB = float(Td_dB[ipeak])
    lambdaD_nm   = float(wl_nm[ipeak])
    through_ER_dB = float(Tt_dB[ipeak])

    # 3-dB BW: contiguous run around the peak
    above = Td_dB > (drop_peak_dB - 3.0)
    if above.sum() < 2:
        bw_3dB = 0.0
    else:
        i_lo = ipeak
        while i_lo > 0 and above[i_lo - 1]:
            i_lo -= 1
        i_hi = ipeak
        while i_hi < n_wl - 1 and above[i_hi + 1]:
            i_hi += 1
        bw_3dB = float(wl_nm[i_hi] - wl_nm[i_lo])

    return drop_peak_dB, bw_3dB, through_ER_dB, lambdaD_nm


def _eval_kL(args):
    kappa12, L, Lambda, n_wl = args
    return _design_metrics(kappa12=kappa12, L=L, Lambda=Lambda, n_wl=n_wl)


def _eval_lambda_navg(args):
    Lambda, n_avg, n_wl = args
    n1 = n_avg + DELTA_N / 2.0
    n2 = n_avg - DELTA_N / 2.0
    # Wide window: lambda_D drifts substantially across the Lambda x n_avg map.
    return _design_metrics(
        kappa12=KAPPA12_REF, L=L_REF, Lambda=Lambda,
        n1_0=n1, n2_0=n2,
        wl_lo_nm=1450.0, wl_hi_nm=1650.0,
        n_wl=n_wl,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Lambda calibration for the (kappa12, L) panels
# ─────────────────────────────────────────────────────────────────────────────

def _calibrate_lambda_for_1550(target_nm: float = 1550.0) -> float:
    """Two-point secant on Lambda so the drop peak lands at *target_nm*."""
    def peak_nm(Lambda: float) -> float:
        _, _, _, lD = _design_metrics(
            kappa12=KAPPA12_REF, L=L_REF, Lambda=Lambda,
            wl_lo_nm=1530.0, wl_hi_nm=1570.0, n_wl=401,
        )
        return lD

    Λa = WL0_REF / (N1_REF + N2_REF)        # ~ 305.7 nm (Bragg)
    Λb = Λa * 1.003
    pa = peak_nm(Λa)
    pb = peak_nm(Λb)
    slope = (Λb - Λa) / (pb - pa)
    return Λb + slope * (target_nm - pb)


# ─────────────────────────────────────────────────────────────────────────────
# Sweep drivers
# ─────────────────────────────────────────────────────────────────────────────

def _run_pool(fn, jobs, n_workers: int, label: str):
    """Map *fn* over *jobs* with a process pool and a coarse progress print."""
    out = [None] * len(jobs)
    t0 = time.perf_counter()
    n_done = 0
    print_every = max(1, len(jobs) // 20)
    if n_workers <= 1:
        for i, job in enumerate(jobs):
            out[i] = fn(job)
            n_done += 1
            if n_done % print_every == 0 or n_done == len(jobs):
                print(f"    {label}: {n_done}/{len(jobs)}  "
                      f"({time.perf_counter()-t0:.1f}s)")
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for i, res in enumerate(ex.map(fn, jobs, chunksize=1)):
                out[i] = res
                n_done += 1
                if n_done % print_every == 0 or n_done == len(jobs):
                    print(f"    {label}: {n_done}/{len(jobs)}  "
                          f"({time.perf_counter()-t0:.1f}s)")
    return out


def compute_sweeps(n_grid: int, n_wl: int, n_jobs: int) -> dict:
    print(f"\nCalibrating Lambda for drop peak at 1550 nm "
          f"(kappa12={KAPPA12_REF:.0f}/m, L={L_REF*1e6:.0f} um)...")
    Lambda_cal = _calibrate_lambda_for_1550()
    print(f"  Lambda = {Lambda_cal*1e9:.3f} nm")

    kappa_grid = np.linspace(KAPPA_LO, KAPPA_HI, n_grid)
    L_grid_um  = np.linspace(L_LO_UM,  L_HI_UM,  n_grid)
    L_grid     = L_grid_um * 1e-6

    # (kappa12, L) panels
    print(f"\nSweep 1/2: drop / BW / through over (kappa12, L)  "
          f"-> {n_grid}x{n_grid} grid, {n_wl} wl pts, {n_jobs} workers")
    jobs_kL = [(k, L, Lambda_cal, n_wl)
               for k in kappa_grid for L in L_grid]
    raw_kL = _run_pool(_eval_kL, jobs_kL, n_jobs, "(kappa12, L)")
    arr_kL = np.array(raw_kL).reshape(n_grid, n_grid, 4)
    drop_peak  = arr_kL[..., 0]
    bw_3dB     = arr_kL[..., 1]
    through_ER = arr_kL[..., 2]
    lambdaD_kL = arr_kL[..., 3]

    # (Lambda, n_avg) panel
    Lambda_grid = np.linspace(LAMBDA_LO_NM, LAMBDA_HI_NM, n_grid) * 1e-9
    n_avg_grid  = np.linspace(N_AVG_LO, N_AVG_HI, n_grid)
    print(f"\nSweep 2/2: lambda_D over (Lambda, n_avg)  "
          f"-> {n_grid}x{n_grid} grid, {n_wl} wl pts, {n_jobs} workers")
    jobs_Λn = [(Λ, n_avg, n_wl)
               for Λ in Lambda_grid for n_avg in n_avg_grid]
    raw_Λn = _run_pool(_eval_lambda_navg, jobs_Λn, n_jobs, "(Lambda, n_avg)")
    arr_Λn = np.array(raw_Λn).reshape(n_grid, n_grid, 4)
    lambdaD_Λn = arr_Λn[..., 3]

    return {
        "kappa_grid":  kappa_grid,
        "L_grid_um":   L_grid_um,
        "Lambda_cal":  Lambda_cal,
        "drop_peak":   drop_peak,
        "bw_3dB":      bw_3dB,
        "through_ER":  through_ER,
        "lambdaD_kL":  lambdaD_kL,
        "Lambda_grid_nm": Lambda_grid * 1e9,
        "n_avg_grid":  n_avg_grid,
        "lambdaD_Λn":  lambdaD_Λn,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def _heatmap(
    ax, X, Y, Z, *,
    xlabel: str, ylabel: str, title: str, cbar_label: str,
    cmap: str, vmin=None, vmax=None,
    contour_levels=None, contour_fmt="%g",
    fiducial_xy=None, fiducial_label=None,
):
    """Pcolormesh + contour overlay + fiducial marker, returns image."""
    norm = Normalize(vmin=vmin, vmax=vmax)
    pcm = ax.pcolormesh(
        X, Y, Z.T,
        cmap=cmap, norm=norm,
        shading="auto", rasterized=True,
    )

    if contour_levels is not None and len(contour_levels) > 0:
        levels_sorted = sorted(set(float(v) for v in contour_levels))
        cs = ax.contour(
            X, Y, Z.T,
            levels=levels_sorted,
            colors="white", linewidths=0.8, alpha=0.85,
        )
        ax.clabel(cs, fmt=contour_fmt, fontsize=7 + FONT_DELTA, inline=True)

    if fiducial_xy is not None:
        ax.plot(
            fiducial_xy[0], fiducial_xy[1],
            marker="*", markersize=11,
            markerfacecolor="white", markeredgecolor="black",
            linestyle="none", zorder=5,
            label=fiducial_label,
        )
        if fiducial_label:
            ax.legend(
                loc="upper left", fontsize=7 + FONT_DELTA, frameon=True,
                framealpha=0.85, handlelength=0.8, borderpad=0.3,
            )

    ax.set_xlabel(xlabel, fontsize=10 + FONT_DELTA)
    ax.set_ylabel(ylabel, fontsize=10 + FONT_DELTA)
    ax.set_title(title, fontsize=11 + FONT_DELTA, pad=6)
    ax.tick_params(labelsize=8 + FONT_DELTA)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))

    cbar = ax.figure.colorbar(pcm, ax=ax, pad=0.02, fraction=0.05)
    cbar.set_label(cbar_label, fontsize=9 + FONT_DELTA)
    cbar.ax.tick_params(labelsize=8 + FONT_DELTA)
    return pcm


_PAPER_RC = {
    "font.family": "DejaVu Sans",
    "axes.labelsize": 10 + FONT_DELTA,
    "axes.titlesize": 11 + FONT_DELTA,
    "xtick.labelsize": 8 + FONT_DELTA,
    "ytick.labelsize": 8 + FONT_DELTA,
    "axes.linewidth": 0.8,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "savefig.dpi": 300,
}


def make_figure(data: dict, out_path: Path) -> None:
    plt.rcParams.update(_PAPER_RC)

    kappa = data["kappa_grid"] / 1e3       # display in /mm
    L_um  = data["L_grid_um"]
    Λ_nm  = data["Lambda_grid_nm"]
    n_avg = data["n_avg_grid"]

    fid_kL = (KAPPA12_REF / 1e3, L_REF * 1e6)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.4))
    axA, axB, axC, axD = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # ── (a) Drop peak [dB] ─────────────────────────────────────────────
    drop_min = float(np.min(data["drop_peak"]))
    _heatmap(
        axA, kappa, L_um, data["drop_peak"],
        xlabel=r"$\kappa_{12}$  (×10$^{3}$ m$^{-1}$)",
        ylabel=r"Device length  $L$  (µm)",
        title=r"(a) Drop peak transmission  $T_{\mathrm{drop}}(\lambda_D)$",
        cbar_label="dB",
        cmap="viridis",
        vmin=max(drop_min, -8.0), vmax=0.0,
        contour_levels=[-3.0, -1.0, -0.5, -0.2],
        contour_fmt="%.1f dB",
        fiducial_xy=fid_kL,
        fiducial_label="",
    )

    # ── (b) 3-dB BW [nm] ───────────────────────────────────────────────
    bw_max = float(np.max(data["bw_3dB"]))
    _heatmap(
        axB, kappa, L_um, data["bw_3dB"],
        xlabel=r"$\kappa_{12}$  (×10$^{3}$ m$^{-1}$)",
        ylabel=r"Device length  $L$  (µm)",
        title=r"(b) Drop 3-dB bandwidth",
        cbar_label="nm",
        cmap="magma",
        vmin=0.0, vmax=min(bw_max, 25.0),
        contour_levels=[1.0, 2.0, 5.0, 10.0],
        contour_fmt="%.0f nm",
        fiducial_xy=fid_kL,
    )

    # ── (c) Through extinction at lambda_D [dB] ───────────────────────
    er_min = float(np.min(data["through_ER"]))
    _heatmap(
        axC, kappa, L_um, data["through_ER"],
        xlabel=r"$\kappa_{12}$  (×10$^{3}$ m$^{-1}$)",
        ylabel=r"Device length  $L$  (µm)",
        title=r"(c) Through-port extinction at $\lambda_D$",
        cbar_label="dB",
        cmap="cividis",
        vmin=max(er_min, -40.0), vmax=0.0,
        contour_levels=[-3.0, -10.0, -20.0, -30.0],
        contour_fmt="%.0f dB",
        fiducial_xy=fid_kL,
    )

    # ── (d) lambda_D vs (Lambda, n_avg) ───────────────────────────────
    lD = data["lambdaD_Λn"]
    _heatmap(
        axD, Λ_nm, n_avg, lD,
        xlabel=r"Grating pitch  $\Lambda$  (nm)",
        ylabel=r"$\bar{n} = (n_1 + n_2)/2$",
        title=r"(d) Drop centre wavelength  $\lambda_D$",
        cbar_label="nm",
        cmap="plasma",
        vmin=float(np.min(lD)), vmax=float(np.max(lD)),
        contour_levels=[1500.0, 1530.0, 1550.0, 1570.0, 1600.0],
        contour_fmt="%.0f nm",
    )

    # Highlight the 1550 nm Bragg locus on (d)
    try:
        cs1550 = axD.contour(
            Λ_nm, n_avg, lD.T,
            levels=[1550.0],
            colors=["white"],
            linewidths=1.6,
            linestyles="--",
        )
        axD.clabel(cs1550, fmt=r"$\lambda_D$=1550 nm", fontsize=8 + FONT_DELTA)
    except (ValueError, RuntimeError):
        pass

    fig.suptitle(
        "Contra-directional coupler — design parameter sensitivity\n"
        r"(TMM; nominal $\lambda_D = 1550$ nm, "
        r"$\alpha = 5$ dB/cm, $\kappa_{11}=\kappa_{22}=0$)",
        fontsize=12.5 + FONT_DELTA, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_panel_d_figure(data: dict, out_path: Path) -> None:
    """Single-panel paper figure: drop centre wavelength over (Lambda, n_avg).

    Contour labels are placed manually along distinct Lambda positions so the
    diagonal Bragg-locus labels don't overlap.
    """
    plt.rcParams.update(_PAPER_RC)

    Λ_nm  = data["Lambda_grid_nm"]
    n_avg = data["n_avg_grid"]
    lD    = data["lambdaD_Λn"]

    Λ_lo = float(Λ_nm[0])
    Λ_hi = float(Λ_nm[-1])
    n_lo = float(n_avg[0])
    n_hi = float(n_avg[-1])

    # Background contours: sparse and offset from 1550 so the highlight stands
    # alone. Six levels at 30 nm steps, skipping +/-20 nm around the 1550 nm
    # locus so labels never collide with the highlighted contour.
    bg_levels = [1480.0, 1510.0, 1590.0, 1620.0]
    bg_levels = [lvl for lvl in bg_levels
                 if lD.min() - 1.0 <= lvl <= lD.max() + 1.0]

    fig, ax = plt.subplots(figsize=(7.8, 5.8))

    # Use imshow with interpolation to avoid the visibly blocky cells from
    # pcolormesh at moderate grid sizes (better for paper figures).
    extent = (float(Λ_nm.min()), float(Λ_nm.max()),
              float(n_avg.min()), float(n_avg.max()))
    im = ax.imshow(
        lD.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="plasma",
        vmin=float(lD.min()),
        vmax=float(lD.max()),
        interpolation="bicubic",
    )

    # Place each background label at its own Λ so they spread along the x-axis.
    # Drawing one ContourSet per level guarantees exactly one label per line
    # (a single combined ContourSet can re-bind manual positions to the wrong
    # contour and produce duplicate labels on a single line).
    bg_kwargs = dict(colors="white", linewidths=0.8, alpha=0.55)
    n_lvls = len(bg_levels)
    for i, lvl in enumerate(bg_levels):
        frac = (i + 0.5) / n_lvls
        Λ_lab = Λ_lo + frac * (Λ_hi - Λ_lo)
        # First-order Bragg: lambda_D ≈ 2 * Lambda * n_avg
        n_lab = lvl / (2.0 * Λ_lab)
        if not (n_lo <= n_lab <= n_hi):
            Λ_min_in = lvl / (2.0 * n_hi)
            Λ_max_in = lvl / (2.0 * n_lo)
            Λ_lab = float(np.clip(Λ_lab, Λ_min_in, Λ_max_in))
            n_lab = lvl / (2.0 * Λ_lab)

        cs_i = ax.contour(Λ_nm, n_avg, lD.T, levels=[lvl], **bg_kwargs)
        try:
            ax.clabel(
                cs_i, fmt="%.0f nm", fontsize=8 + FONT_DELTA,
                manual=[(Λ_lab, n_lab)], inline=True, inline_spacing=2,
            )
        except (ValueError, RuntimeError):
            pass

    # Highlight the 1550 nm Bragg locus
    if lD.min() <= 1550.0 <= lD.max():
        cs_main = ax.contour(
            Λ_nm, n_avg, lD.T,
            levels=[1550.0],
            colors="white", linewidths=2.2, linestyles="-",
        )
        # Label off to the upper-left so it doesn't overlap the fiducial star.
        # Clamp Λ_main so the corresponding n_avg stays inside the panel.
        Λ_min_in = 1550.0 / (2.0 * n_hi)
        Λ_max_in = 1550.0 / (2.0 * n_lo)
        Λ_main = float(np.clip(Λ_lo + 0.27 * (Λ_hi - Λ_lo),
                               Λ_min_in + 0.5, Λ_max_in - 0.5))
        n_main = 1550.0 / (2.0 * Λ_main)
        if n_lo <= n_main <= n_hi:
            try:
                ax.clabel(
                    cs_main, fmt=r"$\lambda_D = 1550$ nm",
                    fontsize=9 + FONT_DELTA, manual=[(Λ_main, n_main)], inline=True,
                    inline_spacing=4,
                )
            except (ValueError, RuntimeError):
                pass

    # Mark the nominal design point on the 1550 nm locus
    Λ_shi = float(data["Lambda_cal"]) * 1e9
    n_shi = (N1_REF + N2_REF) / 2.0
    if (Λ_lo <= Λ_shi <= Λ_hi) and (n_lo <= n_shi <= n_hi):
        ax.plot(
            Λ_shi, n_shi,
            marker="*", markersize=14,
            markerfacecolor="white", markeredgecolor="black",
            linestyle="none", zorder=6,
            label=(rf"$\Lambda$ = {Λ_shi:.2f} nm, "
                   rf"$\bar n$ = {n_shi:.3f}"),
        )
        ax.legend(
            loc="lower right", fontsize=8 + FONT_DELTA, frameon=True,
            framealpha=0.92, handlelength=0.8, borderpad=0.4,
        )

    ax.set_xlabel(r"Grating pitch  $\Lambda$  (nm)", fontsize=11 + FONT_DELTA)
    ax.set_ylabel(r"Average effective index  $\bar n = (n_1 + n_2)/2$",
                  fontsize=11 + FONT_DELTA)
    ax.set_title(
        r"Contra-DC drop centre wavelength  $\lambda_D$  vs grating pitch & "
        r"index" "\n"
        r"(first-order Bragg: $\lambda_D \approx 2\,\Lambda\,\bar n$)",
        fontsize=11 + FONT_DELTA, pad=8,
    )
    ax.tick_params(labelsize=9 + FONT_DELTA)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))

    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cbar.set_label(r"$\lambda_D$  (nm)", fontsize=10 + FONT_DELTA)
    cbar.ax.tick_params(labelsize=9 + FONT_DELTA)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def _default_jobs() -> int:
    try:
        import os
        return max(1, (os.cpu_count() or 2) - 1)
    except Exception:
        return 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--n-grid", type=int, default=28,
                    help="grid resolution per axis (default: 28)")
    ap.add_argument("--n-wl", type=int, default=251,
                    help="wavelength sweep points per design (default: 251)")
    ap.add_argument("--n-jobs", type=int, default=_default_jobs(),
                    help="parallel workers (default: cpu_count - 1)")
    ap.add_argument("--recompute", action="store_true",
                    help="ignore cache and re-run the sweeps")
    ap.add_argument("--panel", choices=["all", "d"], default="all",
                    help="render the full 2x2 figure (default) or only "
                         "panel (d): lambda_D over (Lambda, n_avg)")
    ap.add_argument("--pdf", action="store_true",
                    help="also save a vector PDF next to the PNG")
    args = ap.parse_args()

    out_dir = _REPO_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "cdc_design_heatmaps.npz"
    if args.panel == "d":
        fig_path = out_dir / "cdc_lambda_d_design_map.png"
    else:
        fig_path = out_dir / "cdc_design_heatmaps.png"

    use_cache = cache_path.exists() and not args.recompute
    if use_cache:
        print(f"Loading cached sweep -> {cache_path}")
        with np.load(cache_path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        if data["drop_peak"].shape != (args.n_grid, args.n_grid):
            print(f"  Cache grid {data['drop_peak'].shape} != requested "
                  f"({args.n_grid}, {args.n_grid}) — recomputing.")
            use_cache = False

    if not use_cache:
        t0 = time.perf_counter()
        data = compute_sweeps(args.n_grid, args.n_wl, args.n_jobs)
        np.savez_compressed(cache_path, **data)
        print(f"\nSaved sweep cache  -> {cache_path}  "
              f"({time.perf_counter()-t0:.1f}s total)")

    print(f"\nRendering figure   -> {fig_path}")
    if args.panel == "d":
        make_panel_d_figure(data, fig_path)
    else:
        make_figure(data, fig_path)
    print(f"Done.\n")

    if args.pdf:
        pdf_path = fig_path.with_suffix(".pdf")
        print(f"Rendering PDF      -> {pdf_path}")
        if args.panel == "d":
            make_panel_d_figure(data, pdf_path)
        else:
            make_figure(data, pdf_path)
        print("PDF done.\n")

    # Summary
    drop = data["drop_peak"]
    bw   = data["bw_3dB"]
    er   = data["through_ER"]
    print("Sweep ranges:")
    print(f"  drop peak     : {drop.min():+.2f} ... {drop.max():+.2f} dB")
    print(f"  3-dB BW       : {bw.min():.2f} ... {bw.max():.2f} nm")
    print(f"  through ER    : {er.min():+.2f} ... {er.max():+.2f} dB")


if __name__ == "__main__":
    main()
