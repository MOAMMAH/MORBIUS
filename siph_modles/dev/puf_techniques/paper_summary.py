"""
Paper summary figure — single figure showing the six Contra-DC PUF design
variants (exactly those used in the inter-HD evaluation) plus the
inter-device Hamming-distance result.

Panels (in reading order):
  Baseline uniform CDC         — spectrum + flat κ/Λ profile
  Chirp Λ(z)                   — spectrum + Λ(z) profile
  Sampled grating (d=1)        — spectrum + κ envelope (deep nulls)
  Phase shifts ×5              — spectrum + cumulative π/2 slip
  Combined design              — spectrum + κ envelope
  Fabrication defects          — spectrum + κ-scale and Δn_eff(z)
  Inter-device HD comparison   — reproduced from puf_responses.py
                                 (spans 2 cells for readability)

Run:
    python paper_summary.py                  # uses cached HD if present
    python paper_summary.py --refresh-hd     # re-run the HD simulation
    python paper_summary.py --no-hd          # skip HD panel (fast iteration)

Output: paper_summary.png next to this file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

_HERE = Path(__file__).resolve().parent
_DEV = _HERE.parent
for _p in (str(_HERE), str(_DEV)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import techniques_breakdown as tb  # physics + configs

# ── Technique configs ──────────────────────────────────────────────────────
# The six variants match exactly the ones shown in the inter-HD figure
# (puf_responses.py).  Colors likewise match that figure so a reader can
# cross-reference panels ↔ HD bars by colour.
TECHNIQUE_PANELS = [
    dict(
        slug="baseline",
        title="Baseline CDC",
        subtitle=r"uniform $\kappa$, uniform $\Lambda$",
        color="#7f8c8d",
        tech=dict(
            kappa_mult=1.0,
            chirp=dict(on=False, rate=0.8),
            antiapo=dict(on=False, center_dip=0.95, edge_boost=2.0),
            sampled=dict(on=False, period=15.0, depth=1.0),
            sampled_pitch=dict(on=False),
            phase_shifts=dict(on=False, n=5),
            cascade=dict(on=False, delta_Lambda=2.0),
        ),
        profile_kind="flat",
    ),
    dict(
        slug="chirp",
        title=r"Chirp $\Lambda(z)$",
        subtitle="flat passband",
        color="#ff8844",
        tech=dict(
            kappa_mult=3.0,
            chirp=dict(on=True, rate=1.5),
            antiapo=dict(on=False, center_dip=0.95, edge_boost=2.0),
            sampled=dict(on=False, period=15.0, depth=1.0),
            sampled_pitch=dict(on=False),
            phase_shifts=dict(on=False, n=5),
            cascade=dict(on=False, delta_Lambda=2.0),
        ),
        profile_kind="lambda",
    ),
    dict(
        slug="sampled",
        title="Sampled grating (d=1)",
        subtitle=r"coupling zeros $\rightarrow$ deep nulls",
        color="#88aaff",
        tech=dict(
            kappa_mult=3.0,
            chirp=dict(on=False, rate=1.5),
            antiapo=dict(on=False, center_dip=0.95, edge_boost=2.0),
            sampled=dict(on=True, period=12.0, depth=1.0),
            sampled_pitch=dict(on=False),
            phase_shifts=dict(on=False, n=5),
            cascade=dict(on=False, delta_Lambda=2.0),
        ),
        profile_kind="kappa",
    ),
    dict(
        slug="phase_shifts",
        title=r"Phase shifts $\times 5$",
        subtitle="resonances in stopband",
        color="#ff44aa",
        tech=dict(
            kappa_mult=3.0,
            chirp=dict(on=False, rate=1.5),
            antiapo=dict(on=False, center_dip=0.95, edge_boost=2.0),
            sampled=dict(on=False, period=12.0, depth=1.0),
            sampled_pitch=dict(on=False),
            phase_shifts=dict(on=True, n=5),
            cascade=dict(on=False, delta_Lambda=2.0),
        ),
        profile_kind="phase",
    ),
    dict(
        slug="combined",
        title="Combined design",
        subtitle=r"all knobs on ($\kappa\times 3$)",
        color="#b565d8",
        tech=dict(
            kappa_mult=3.0,
            chirp=dict(on=True, rate=1.2),
            antiapo=dict(on=True, center_dip=0.90, edge_boost=2.0),
            sampled=dict(on=True, period=15.0, depth=1.0),
            sampled_pitch=dict(on=False),
            phase_shifts=dict(on=True, n=4),
            cascade=dict(on=False, delta_Lambda=2.5),
        ),
        profile_kind="kappa",
    ),
    dict(
        slug="fab_defects",
        title="Fabrication defects",
        subtitle=r"piecewise CMT, void $\Delta n$",
        color="#c0392b",
        tech=None,                # handled via a dedicated code path
        profile_kind="defect",
    ),
]


# ── Font-size knobs (all plots scale from here) ────────────────────────────
FS_TITLE = 18
FS_AXLAB = 16
FS_TICK = 15
FS_METRIC = 15
FS_LEGEND = 15
FS_HD_TICK = 16


# ── Spectrum + profile panel helper ─────────────────────────────────────────

def _plot_spectrum_panel(fig, subspec, panel):
    """Draw H_drop(λ) (top) and the defining spatial profile (bottom) inside
    a 2-row sub-gridspec so the two axes never collide.
    """
    col = panel["color"]
    kind = panel["profile_kind"]

    if kind == "defect":
        # Piecewise CMT path — no simulate() call, no κ/Λ arrays.
        Hd_dB, z_sec, ks_np, dn_np, _, _ = tb.run_fabrication_defect_breakdown()
        k12_arr = Lam_arr = z = apo = samp = ps_pos = None
    else:
        Hd_dB, _, k12_arr, Lam_arr, z, apo, samp, ps_pos = tb.simulate(panel["tech"])

    peak, floor, er, n_feats, local_er = tb.compute_metrics(Hd_dB)

    inner = subspec.subgridspec(2, 1, height_ratios=[3.0, 1.2], hspace=0.55)
    ax = fig.add_subplot(inner[0, 0])
    axp = fig.add_subplot(inner[1, 0])

    # ── Top: spectrum ──────────────────────────────────────────────────
    ax.plot(tb.WL_NM, Hd_dB, color=col, lw=1.8)
    ax.fill_between(
        tb.WL_NM,
        Hd_dB,
        np.clip(np.min(Hd_dB) - 2, -40, -40),
        alpha=0.12,
        color=col,
    )
    ax.axhline(0, color="gray", lw=0.6, ls="--", alpha=0.4)
    ax.axhline(-15, color="#ff6666", lw=0.7, ls=":", alpha=0.55)
    ax.axhline(-30, color="#ff3333", lw=0.7, ls=":", alpha=0.55)
    ax.set_ylim(-42, 2)
    ax.set_xlim(tb.WL_NM[0], tb.WL_NM[-1])
    ax.set_xlabel("Wavelength (nm)", fontsize=FS_AXLAB, labelpad=2)
    ax.set_ylabel(r"$H_{\mathrm{drop}}$ (dB)", fontsize=FS_AXLAB)
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(True, alpha=0.25)

    # Two-line title keeps long subtitles from overflowing in narrow panels.
    title = f"{panel['title']}\n{panel['subtitle']}"
    ax.set_title(title, fontsize=FS_TITLE, fontweight="bold", color=col, pad=6)

    er_color = (
        "#2a8f2a" if local_er >= 15 else ("#c98a2a" if local_er >= 8 else "#b03030")
    )
    ax.text(
        0.985,
        0.97,
        f"Peak {peak:.1f} dB\nFloor {floor:.1f} dB\nER {local_er:.0f} dB\nfeats {n_feats}",
        transform=ax.transAxes,
        fontsize=FS_METRIC,
        ha="right",
        va="top",
        color=er_color,
        bbox=dict(boxstyle="round", fc="white", ec="#ccc", alpha=0.92, pad=0.35),
    )

    # ── Bottom: spatial profile along the device ───────────────────────
    L_um = tb.P["L"] * 1e6

    if kind == "kappa":
        env = apo * samp
        z_um = z * 1e6
        axp.fill_between(z_um, 0, env, color=col, alpha=0.3)
        axp.plot(z_um, env, color=col, lw=1.6)
        axp.set_ylabel(r"$\kappa_{12}(z)/\kappa_0$", fontsize=FS_AXLAB)
        axp.set_ylim(-0.05, max(1.2, float(np.max(env)) * 1.08))
    elif kind == "lambda":
        z_um = z * 1e6
        axp.plot(z_um, Lam_arr * 1e9, color=col, lw=1.8)
        axp.set_ylabel(r"$\Lambda(z)$ (nm)", fontsize=FS_AXLAB)
        pad = max(0.15, (np.ptp(Lam_arr) * 1e9) * 0.3)
        axp.set_ylim(np.min(Lam_arr) * 1e9 - pad, np.max(Lam_arr) * 1e9 + pad)
    elif kind == "phase":
        z_fine = np.linspace(0.0, tb.P["L"], 400)
        phi_z = tb.cumulative_phase_defect_vs_z(z_fine, ps_pos)
        axp.plot(z_fine * 1e6, phi_z / np.pi, color=col, lw=1.8)
        for p in ps_pos:
            axp.axvline(p * 1e6, color=col, lw=0.7, ls=":", alpha=0.6)
        axp.set_ylabel(r"$\phi(z)/\pi$", fontsize=FS_AXLAB)
    elif kind == "defect":
        # κ-scale envelope (primary) + cumulative Δn (secondary axis).
        z_um = z_sec * 1e6
        axp.plot(z_um, ks_np, color=col, lw=1.6, label=r"$\kappa$-scale")
        axp.axhline(1.0, color="gray", lw=0.6, ls=":", alpha=0.6)
        axp.set_ylabel(r"$\kappa$-scale", fontsize=FS_AXLAB, color=col)
        axp.tick_params(axis="y", labelcolor=col)
        axp.set_ylim(
            min(0.3, float(np.min(ks_np)) - 0.1),
            max(1.5, float(np.max(ks_np)) + 0.1),
        )
        axp2 = axp.twinx()
        axp2.fill_between(z_um, 0, dn_np, color="#6c3483", alpha=0.25)
        axp2.plot(z_um, dn_np, color="#6c3483", lw=1.2, label=r"$\Delta n_{\mathrm{eff}}$")
        axp2.set_ylabel(r"$\Delta n_{\mathrm{eff}}$", fontsize=FS_AXLAB, color="#6c3483")
        axp2.tick_params(axis="y", labelcolor="#6c3483", labelsize=FS_TICK)
    else:  # flat baseline: both κ and Λ uniform — draw both normalized
        z_um = z * 1e6
        env = apo * samp
        axp.plot(z_um, env, color=col, lw=1.8, label=r"$\kappa/\kappa_0$")
        axp.plot(
            z_um,
            Lam_arr * 1e9 / (tb.P["Lambda0"] * 1e9),
            color="#4444aa",
            lw=1.4,
            ls="--",
            label=r"$\Lambda/\Lambda_0$",
        )
        axp.set_ylabel("norm.", fontsize=FS_AXLAB)
        axp.legend(fontsize=FS_LEGEND - 1, loc="center right", frameon=False)
        axp.set_ylim(0.5, 1.3)

    axp.set_xlabel(r"$z$ (μm)", fontsize=FS_AXLAB, labelpad=2)
    axp.set_xlim(0, L_um)
    axp.tick_params(labelsize=FS_TICK)
    axp.grid(True, alpha=0.25)


# ── Inter-HD panel (panel 6) ────────────────────────────────────────────────

_HD_CACHE = _HERE / "paper_summary_hd_cache.json"


def _load_or_run_hd(refresh: bool):
    """Return the ordered dict {technique_name: [pairwise HD %]}.

    Caches the numerical result next to this script so the heavy
    multi-device simulation only runs once.
    """
    if not refresh and _HD_CACHE.exists():
        try:
            data = json.loads(_HD_CACHE.read_text())
            print(f"[HD] loaded cache → {_HD_CACHE}", flush=True)
            return {k: list(v) for k, v in data.items()}
        except Exception as exc:
            print(f"[HD] cache unreadable ({exc}); re-running", flush=True)

    import puf_responses as pr  # heavy; only imported when actually needed

    print("[HD] running multi-device simulation …", flush=True)
    results = pr.run_all()
    try:
        _HD_CACHE.write_text(json.dumps({k: list(v) for k, v in results.items()}))
        print(f"[HD] cached → {_HD_CACHE}", flush=True)
    except Exception as exc:
        print(f"[HD] could not write cache: {exc}", flush=True)
    return results


def _plot_hd_panel(ax, results: dict):
    names = list(results.keys())
    values = [np.asarray(results[n], dtype=float) for n in names]
    n_pairs = len(values[0])
    # Match the colour palette used in puf_responses.py (and the panels above).
    palette = ["#7f8c8d", "#ff8844", "#88aaff", "#ff44aa", "#b565d8", "#c0392b"]

    rng = np.random.default_rng(7)
    for xi, (name, hds) in enumerate(zip(names, values)):
        col = palette[xi % len(palette)]
        jitter = rng.uniform(-0.18, 0.18, len(hds))
        ax.scatter(
            xi + jitter,
            hds,
            s=58,
            color=col,
            alpha=0.75,
            edgecolors="0.25",
            linewidths=0.6,
            zorder=4,
        )
        ax.errorbar(
            xi,
            np.mean(hds),
            yerr=np.std(hds),
            fmt="D",
            color=col,
            ms=11,
            capsize=6,
            capthick=1.9,
            lw=2.2,
            ecolor="0.20",
            markeredgecolor="0.15",
            markeredgewidth=0.8,
            zorder=5,
        )

    ax.axhline(50, color="k", lw=1.4, ls="--", alpha=0.6, label="Ideal 50 %")
    ax.fill_between(
        [-0.5, len(names) - 0.5],
        45,
        55,
        alpha=0.08,
        color="k",
        label=r"$\pm 5\%$ band",
    )

    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=FS_HD_TICK, rotation=18, ha="right")
    ax.set_ylabel("Inter-device HD (%)", fontsize=FS_AXLAB + 1)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(0, 90)
    ax.grid(True, axis="y", alpha=0.25)
    ax.tick_params(axis="y", labelsize=FS_TICK + 1)
    ax.legend(fontsize=FS_LEGEND + 1, loc="upper right", framealpha=0.92)
    ax.set_title(
        f"Inter-device Hamming distance  ({n_pairs} pairs / technique)",
        fontsize=FS_TITLE + 1,
        fontweight="bold",
        pad=6,
    )


# ── Main figure assembly ────────────────────────────────────────────────────

def build_figure(out_path: Path, refresh_hd: bool, include_hd: bool):
    # Wider, slightly taller canvas so larger fonts have room.
    fig = plt.figure(figsize=(22, 11))

    # Layout: 2 rows × 4 cols.
    #   Row 1 (left→right): Baseline, Chirp, Sampled, Phase shifts
    #   Row 2 (left→right): Combined, Fab defects, [ HD scatter spans 2 cells ]
    outer = gridspec.GridSpec(
        2, 4, figure=fig,
        left=0.045, right=0.985, top=0.97, bottom=0.055,
        wspace=0.34, hspace=0.5,
    )

    spectrum_slots = [
        outer[0, 0], outer[0, 1], outer[0, 2], outer[0, 3],
        outer[1, 0], outer[1, 1],
    ]
    for slot, panel in zip(spectrum_slots, TECHNIQUE_PANELS):
        print(f"  panel: {panel['slug']}", flush=True)
        _plot_spectrum_panel(fig, slot, panel)

    hd_slot = outer[1, 2:4]
    if include_hd:
        ax_hd = fig.add_subplot(hd_slot)
        results = _load_or_run_hd(refresh_hd)
        _plot_hd_panel(ax_hd, results)
    else:
        # Without HD we just blank the bottom-right area.
        ax_hd = fig.add_subplot(hd_slot)
        ax_hd.set_axis_off()
        ax_hd.text(
            0.5, 0.5,
            "Inter-HD panel disabled\n(--no-hd)",
            ha="center", va="center",
            fontsize=FS_TITLE, color="#888",
            transform=ax_hd.transAxes,
        )

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved → {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--refresh-hd",
        action="store_true",
        help="Force re-running the inter-HD simulation (ignore cache).",
    )
    ap.add_argument(
        "--no-hd",
        action="store_true",
        help="Skip the HD panel; show the combined-design spectrum instead.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=_HERE / "paper_summary.png",
        help="Output PNG path.",
    )
    args = ap.parse_args()
    build_figure(args.out, refresh_hd=args.refresh_hd, include_hd=not args.no_hd)


if __name__ == "__main__":
    main()
