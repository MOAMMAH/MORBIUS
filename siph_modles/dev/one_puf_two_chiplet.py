"""
Contra-DC drop port — combined-technique spectrum.

Static script: simulates the “all techniques combined” device from the former
6-panel comparison and saves one figure (H_drop vs wavelength + metrics).

Also evaluates WDM-style device keys for two interleaved 4-carrier wavelength
sets on the *same* PUF (same tech / same physics as ``simulate``): NRZ
challenge → frequency-domain H_drop(λ) → fingerprint bits → SHA-256, plus
fingerprint Hamming distance (as in ``puf_no_ber.py``).

Figures (white background, axis style aligned with ``puf_with_defects``):
``one_puf_two_chiplet.png`` (spectrum + metrics) and
``one_puf_two_chiplet_wdm_on_spectrum.png`` (drop response + chip A/B WDM carriers).

Run: ``python one_puf_two_chiplet.py``

Square per-panel exports (same numerics): ``python one_puf_two_chiplet.py --export-panels``
→ ``one_puf_two_chiplet_plots/`` (``01``–``10`` PNGs).
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.signal import lfilter

C_LIGHT = 3e8

# ── Wavelength sweep & device constants ───────────────────────────────────
WL_NM = np.linspace(1490, 1560, 300)
WL_M = WL_NM * 1e-9
N_SECT = 80

P = dict(
    n1_0=2.580,
    n2_0=2.490,
    ng1=3.65,
    ng2=3.55,
    wl0=1.521e-6,
    kappa11=5000.0,
    kappa12=16300.0,
    kappa22=6200.0,
    loss_dBcm=5.0,
    Lambda0=300e-9,
    L=210e-6,
    ka1=0.99,
    ka2=0.14,
)
ALPHA = P["loss_dBcm"] * 100 / (20 * np.log10(np.e))

TECH_COMBINED = dict(
    kappa_mult=3.0,
    chirp=dict(on=True, rate=1.2),
    antiapo=dict(on=True, center_dip=0.90, edge_boost=2.0),
    sampled=dict(on=True, period=15.0, depth=1.0),
    phase_shifts=dict(on=True, n=4),
    cascade=dict(on=True, delta_Lambda=2.5),
)

WDM_LAMBDA0_NM = 1520.0
WDM_CHANNEL_SPACING_NM = 1.2
WDM_N_CHANNELS = 4

# Bar-chart panel: carrier spacings (nm) at which HD is recomputed for the figure.
PANEL_G_CARRIER_SPACINGS_NM = np.array([ 0.8, 1.0, 1.2,1.4,1.6])

PUF_PLOT_LINE_PRIMARY = "#2980b9"
PUF_PLOT_CH_COLORS = ["#e67e00", "#27ae60", "#8e44ad", "#c0392b"]

# Square figures for ``export_all_plots_square`` (inches).
FIGSIZE_SQUARE = (6.0, 6.0)
DEFAULT_EXPORT_PLOTS_DIR = Path(__file__).resolve().parent / "one_puf_two_chiplet_plots"


# ── Coupler physics (section matrices, profiles) ──────────────────────────


def section_C(wl, n1, n2, k12, Lambda, dL, z_c):
    """Transfer matrix for one grating section (Eqs. 8–10)."""
    b1 = 2 * np.pi * n1 / wl - 1j * ALPHA
    b2 = 2 * np.pi * n2 / wl - 1j * ALPHA
    pL = np.pi / Lambda
    d1 = b1 - pL
    d2 = b2 - pL
    r1 = np.real(b1)
    r2 = np.real(b2)
    p11 = np.exp(2j * r1 * z_c)
    p22 = np.exp(2j * r2 * z_c)
    p12 = np.exp(1j * (r1 + r2) * z_c)
    S1 = np.diag([1j * d1, 1j * d2, -1j * d1, -1j * d2])
    S2 = np.array(
        [
            [-1j * d1, 0, -1j * P["kappa11"] * p11, -1j * k12 * p12],
            [0, -1j * d2, -1j * k12 * p12, -1j * P["kappa22"] * p22],
            [1j * P["kappa11"] * np.conj(p11), 1j * k12 * np.conj(p12), 1j * d1, 0],
            [1j * k12 * np.conj(p12), 1j * P["kappa22"] * np.conj(p22), 0, 1j * d2],
        ],
        dtype=complex,
    )
    return expm(S1 * dL) @ expm(S2 * dL)


def phase_shift_mat():
    ph = np.pi / 2
    return np.diag(
        [np.exp(-1j * ph), np.exp(-1j * ph), np.exp(1j * ph), np.exp(1j * ph)]
    ).astype(complex)


def bvp_solve(M):
    ka1 = P["ka1"]
    ka2 = P["ka2"]
    p_in = ka1**2 + ka2**2
    ein = np.array([ka1, ka2], dtype=complex)
    try:
        ef = np.linalg.solve(M[0:2, 0:2], ein)
        eb = M[2:4, 0:2] @ ef
        td = (abs(eb[0]) ** 2 + abs(eb[1]) ** 2) / p_in
        return float(np.clip(td, 0, 1)), float(np.angle(eb[0] + eb[1]))
    except np.linalg.LinAlgError:
        return 0.0, 0.0


def build_profiles(tech):
    n = N_SECT
    l_tot = P["L"]
    d_l = l_tot / n
    z = np.linspace(0, l_tot, n, endpoint=False) + d_l / 2
    z_norm = (z - l_tot / 2) / (l_tot / 2)
    km = tech["kappa_mult"]

    if tech["antiapo"]["on"]:
        cd = tech["antiapo"]["center_dip"]
        eb = tech["antiapo"]["edge_boost"]
        apo = (1 - cd * np.cos(np.pi * z_norm / 2) ** 2) * (
            1 + eb * np.sin(np.pi * z_norm / 2) ** 2
        )
        apo = np.clip(apo, 0.0, 10.0)
    else:
        apo = np.ones(n)

    if tech["sampled"]["on"]:
        period_m = tech["sampled"]["period"] * 1e-6
        depth = tech["sampled"]["depth"]
        samp = np.abs(1.0 + depth * np.cos(2 * np.pi * z / period_m))
    else:
        samp = np.ones(n)

    kappa12_arr = P["kappa12"] * km * apo * samp

    if tech["chirp"]["on"]:
        rate_m = tech["chirp"]["rate"] * 1e-9
        lambda_arr = P["Lambda0"] + np.linspace(-rate_m / 2, rate_m / 2, n)
    else:
        lambda_arr = np.full(n, P["Lambda0"])

    if tech["phase_shifts"]["on"]:
        n_ps = max(1, int(round(tech["phase_shifts"]["n"])))
        ps_positions = list(np.linspace(0, l_tot, n_ps + 2)[1:-1])
    else:
        ps_positions = []

    return kappa12_arr, lambda_arr, ps_positions, z


# ── Drop transfer (sectioned device + optional cascade, normalized) ─────────


def _transfer_sectioned_device(wl, k12_arr, lam_arr, ps_pos, z_c, d_l):
    """Chain N_SECT contra-DC section matrices at one wavelength (unnormalized)."""
    n1 = P["n1_0"] - (P["ng1"] - P["n1_0"]) / P["wl0"] * (wl - P["wl0"])
    n2 = P["n2_0"] - (P["ng2"] - P["n2_0"]) / P["wl0"] * (wl - P["wl0"])
    m = np.eye(4, dtype=complex)
    for i in range(len(z_c)):
        for z_ps in ps_pos:
            if (i == 0 and z_ps <= z_c[0]) or (i > 0 and z_c[i - 1] < z_ps <= z_c[i]):
                m = phase_shift_mat() @ m
        m = section_C(wl, n1, n2, k12_arr[i], lam_arr[i], d_l, z_c[i]) @ m
    td, ph = bvp_solve(m)
    return np.sqrt(td) * np.exp(1j * ph)


def _cascade_uniform_segment_H(wl, tech):
    """Second grating in cascade (uniform κ₁₂ = κ₁₂ × kappa_mult)."""
    d_lam = tech["cascade"]["delta_Lambda"] * 1e-9
    lambda2 = P["Lambda0"] + d_lam
    n1 = P["n1_0"] - (P["ng1"] - P["n1_0"]) / P["wl0"] * (wl - P["wl0"])
    n2 = P["n2_0"] - (P["ng2"] - P["n2_0"]) / P["wl0"] * (wl - P["wl0"])
    b1 = 2 * np.pi * n1 / wl - 1j * ALPHA
    b2 = 2 * np.pi * n2 / wl - 1j * ALPHA
    p_l = np.pi / lambda2
    d1 = b1 - p_l
    d2 = b2 - p_l
    r1 = np.real(b1)
    r2 = np.real(b2)
    l_ = P["L"]
    p11 = np.exp(2j * r1 * l_)
    p22 = np.exp(2j * r2 * l_)
    p12 = np.exp(1j * (r1 + r2) * l_)
    s1 = np.diag([1j * d1, 1j * d2, -1j * d1, -1j * d2])
    k12_ = P["kappa12"] * tech["kappa_mult"]
    s2 = np.array(
        [
            [-1j * d1, 0, -1j * P["kappa11"] * p11, -1j * k12_ * p12],
            [0, -1j * d2, -1j * k12_ * p12, -1j * P["kappa22"] * p22],
            [1j * P["kappa11"] * np.conj(p11), 1j * k12_ * np.conj(p12), 1j * d1, 0],
            [1j * k12_ * np.conj(p12), 1j * P["kappa22"] * np.conj(p22), 0, 1j * d2],
        ],
        dtype=complex,
    )
    c2 = expm(s1 * l_) @ expm(s2 * l_)
    td2, ph2 = bvp_solve(c2)
    return np.sqrt(td2) * np.exp(1j * ph2)


def drop_port_H_unnorm_at_wl(wl, tech, k12_arr, lam_arr, ps_pos, z_c, d_l):
    """Sectioned device × optional cascade, before global |H| normalization."""
    h1 = _transfer_sectioned_device(wl, k12_arr, lam_arr, ps_pos, z_c, d_l)
    if not tech["cascade"]["on"]:
        return h1
    return h1 * _cascade_uniform_segment_H(wl, tech)


def puf_transfer_bundle(tech):
    """Profiles + max |H| on ``WL_M`` for the same normalization as ``simulate``."""
    k12_arr, lam_arr, ps_pos, z = build_profiles(tech)
    d_l = P["L"] / N_SECT
    z_c = z
    amps = [
        np.abs(drop_port_H_unnorm_at_wl(wl, tech, k12_arr, lam_arr, ps_pos, z_c, d_l))
        for wl in WL_M
    ]
    mx = float(np.max(amps)) if amps else 1.0
    if mx < 1e-9:
        mx = 1.0
    return k12_arr, lam_arr, ps_pos, z, d_l, mx


def simulate(tech):
    k12_arr, lam_arr, ps_pos, z, d_l, mx = puf_transfer_bundle(tech)
    z_c = z
    h = np.zeros(len(WL_M), dtype=complex)
    for wi, wl in enumerate(WL_M):
        h[wi] = drop_port_H_unnorm_at_wl(wl, tech, k12_arr, lam_arr, ps_pos, z_c, d_l) / mx
    hd_db = 10 * np.log10(np.clip(np.abs(h) ** 2, 1e-12, 1.0))
    return hd_db, h, k12_arr, lam_arr, z


def compute_metrics(hd_db):
    peak = np.max(hd_db)
    floor = np.min(hd_db)
    er = peak - floor
    n_feats = sum(
        1
        for i in range(1, len(hd_db) - 1)
        if hd_db[i] > hd_db[i - 1]
        and hd_db[i] > hd_db[i + 1]
        and hd_db[i] > -35
    )
    local_ers = []
    for i in range(1, len(hd_db) - 1):
        if hd_db[i] > hd_db[i - 1] and hd_db[i] > hd_db[i + 1]:
            left_null = np.min(hd_db[max(0, i - 20) : i])
            right_null = np.min(hd_db[i : min(len(hd_db), i + 20)])
            local_ers.append(hd_db[i] - min(left_null, right_null))
    local_er = np.mean(local_ers) if local_ers else 0
    return peak, floor, er, n_feats, local_er


# ── WDM wavelength grids ────────────────────────────────────────────────────


def make_interleaved_wavelength_grids_nm(
    lambda0_nm=WDM_LAMBDA0_NM,
    channel_spacing_nm=WDM_CHANNEL_SPACING_NM,
    n_channels=WDM_N_CHANNELS,
):
    """
    Two carrier combs on one grid: chip A uses indices 0…N−1, chip B uses N…2N−1
    (step ``channel_spacing_nm``).
    """
    n = int(n_channels)
    j_a = np.arange(n, dtype=float)
    j_b = np.arange(n, 2 * n, dtype=float)
    wl_a = lambda0_nm + j_a * channel_spacing_nm
    wl_b = lambda0_nm + j_b * channel_spacing_nm
    return wl_a, wl_b


WL_CHIP_A_NM, WL_CHIP_B_NM = make_interleaved_wavelength_grids_nm()


# ── WDM fingerprint / key (``puf_no_ber``-style pipeline) ───────────────────


def make_challenge(n_bits, seed):
    return np.random.default_rng(seed).integers(0, 2, n_bits).astype(float)


def nrz(bits, sps):
    raw = np.repeat(bits * 2 - 1, sps).astype(float)
    span = 6
    beta = 0.3
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    den = 1 - (2 * beta * t) ** 2
    den[np.abs(den) < 1e-6] = 1e-6
    rc = np.sinc(t) * np.cos(np.pi * beta * t) / den
    rc /= rc.sum()
    return lfilter(rc, [1.0], raw)


def apply_puf(baseband_wfm, wl_carrier_m, bit_rate, sps, wl_grid_m, h_drop_grid):
    """
    LTI drop response: FFT(baseband) × H_drop(λ(f)); H interpolated on ``wl_grid_m``.
    """
    n = len(baseband_wfm)
    fs = bit_rate * sps
    f_bb = np.fft.fftfreq(n, d=1.0 / fs)
    wl_optical = C_LIGHT / (C_LIGHT / wl_carrier_m + f_bb)
    wl_lo, wl_hi = float(wl_grid_m[0]), float(wl_grid_m[-1])
    wl_clip = np.clip(wl_optical, wl_lo, wl_hi)
    h_re = np.interp(wl_clip, wl_grid_m, np.real(h_drop_grid))
    h_im = np.interp(wl_clip, wl_grid_m, np.imag(h_drop_grid))
    h = h_re + 1j * h_im
    xf = np.fft.fft(baseband_wfm.astype(float))
    return np.real(np.fft.ifft(xf * h))


def extract_fingerprint(response_wfm, n_samples):
    idx = np.linspace(0, len(response_wfm) - 1, n_samples, dtype=int)
    return response_wfm[idx]


def quantize(samples, n_bits_quant=4):
    lo, hi = samples.min(), samples.max()
    if hi == lo:
        hi = lo + 1e-9
    normalized = (samples - lo) / (hi - lo)
    levels = int(2**n_bits_quant)
    quantized = np.clip(np.floor(normalized * levels), 0, levels - 1).astype(int)
    bits = np.unpackbits(quantized.astype(np.uint8).reshape(-1, 1), axis=1)[:, -n_bits_quant:]
    return bits.flatten()


def make_key(all_channel_responses, n_samples_per_ch=128, n_bits_quant=4):
    parts = []
    for wfm in all_channel_responses:
        samples = extract_fingerprint(wfm, n_samples_per_ch)
        parts.append(quantize(samples, n_bits_quant))
    fingerprint = np.concatenate(parts)
    n_bytes = len(fingerprint) // 8
    fp_bytes = np.packbits(fingerprint[: n_bytes * 8]).tobytes()
    return hashlib.sha256(fp_bytes).hexdigest(), fingerprint


def hamming_distance(bits_a, bits_b):
    n = min(len(bits_a), len(bits_b))
    return int(np.sum(bits_a[:n] != bits_b[:n])), n


def run_interleaved_wavelength_key_comparison(
    tech=None,
    bit_rate=25e9,
    sps=32,
    n_bits=128,
    n_samples_per_ch=128,
    n_bits_quant=4,
    seeds_per_channel=None,
    lambda0_nm=WDM_LAMBDA0_NM,
    channel_spacing_nm=WDM_CHANNEL_SPACING_NM,
    n_channels=WDM_N_CHANNELS,
):
    """
    One PUF (``tech``), two logical chips differing only in carrier grid.

    ``seeds_per_channel`` must have length ``n_channels`` (one RNG seed per WDM tone).
    """
    if tech is None:
        tech = TECH_COMBINED
    n_ch = int(n_channels)
    if seeds_per_channel is None:
        seeds_per_channel = [42, 137, 256, 999]
    seeds_per_channel = list(seeds_per_channel)
    if len(seeds_per_channel) != n_ch:
        raise ValueError(
            f"seeds_per_channel must have length n_channels ({n_ch}), got {len(seeds_per_channel)}"
        )

    wl_a_nm, wl_b_nm = make_interleaved_wavelength_grids_nm(
        lambda0_nm, channel_spacing_nm, n_ch
    )

    _, h_grid, _, _, _ = simulate(tech)
    challenges = [make_challenge(n_bits, s) for s in seeds_per_channel]
    waveforms = [nrz(c, sps) for c in challenges]

    def run_chip(wl_nm_array):
        wl_m = np.asarray(wl_nm_array, dtype=float) * 1e-9
        responses = []
        for ch_i, wl_c in enumerate(wl_m):
            responses.append(apply_puf(waveforms[ch_i], wl_c, bit_rate, sps, WL_M, h_grid))
        return make_key(responses, n_samples_per_ch, n_bits_quant)

    key_a, fp_a = run_chip(wl_a_nm)
    key_b, fp_b = run_chip(wl_b_nm)
    hd, n_cmp = hamming_distance(fp_a, fp_b)

    return {
        "tech": tech,
        "wdm_lambda0_nm": float(lambda0_nm),
        "wdm_channel_spacing_nm": float(channel_spacing_nm),
        "wdm_n_channels": n_ch,
        "wl_chip_a_nm": np.copy(wl_a_nm),
        "wl_chip_b_nm": np.copy(wl_b_nm),
        "bit_rate": bit_rate,
        "sps": sps,
        "n_bits": n_bits,
        "seeds_per_channel": list(seeds_per_channel),
        "key_chip_a": key_a,
        "key_chip_b": key_b,
        "fingerprint_a": fp_a,
        "fingerprint_b": fp_b,
        "fingerprint_hamming_bits": hd,
        "fingerprint_hamming_denominator": n_cmp,
        "fingerprint_hamming_fraction": (hd / n_cmp) if n_cmp else 0.0,
    }


# ── Figures (white style, ``puf_with_defects``-like) ─────────────────────────


def _style_white_spectrum_axes(ax, *, xlabel, ylabel, title=None, xlim, ylim=(-35.0, 3.0)):
    ax.set_facecolor("white")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold", color="black")
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="k", lw=0.5, ls="--", alpha=0.3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def _panel_g_hamming_vs_sweep_bars(ax_hd, spacing_nm, hd_pct):
    """
    Hamming distance (A vs B) vs carrier spacing Δλ — one bar per sample in
    ``PANEL_G_CARRIER_SPACINGS_NM`` (no nominal bar highlight).
    """
    spacing_nm = np.asarray(spacing_nm, dtype=float)
    hd_pct = np.asarray(hd_pct, dtype=float)
    n = len(spacing_nm)
    if n == 0:
        return
    if n > 1:
        width = (float(np.ptp(spacing_nm)) / (n - 1)) * 0.55
    else:
        width = 0.12
    colors = [
        "#27ae60" if 40 <= h <= 60 else ("#e67e22" if 30 <= h <= 70 else "#c0392b")
        for h in hd_pct
    ]
    ax_hd.bar(
        spacing_nm,
        hd_pct,
        width=width,
        color=colors,
        alpha=0.82,
        edgecolor="0.25",
        linewidth=0.6,
        zorder=2,
    )
    ax_hd.axhspan(45, 55, alpha=0.10, color="k", zorder=0)
    ax_hd.axhline(50, color="k", lw=1.2, ls="--", alpha=0.55, label="Ideal 50 %", zorder=1)
    ax_hd.set_ylim(0, 72)
    ax_hd.set_ylabel("Hamming distance (%)", fontsize=8.5)
    ax_hd.set_xlabel("Carrier spacing Δλ (nm)", fontsize=8.5)
    ax_hd.set_title("Hamming distance vs carrier spacing", fontsize=9, fontweight="bold")
    ax_hd.set_xlim(spacing_nm.min() - width, spacing_nm.max() + width)
    ax_hd.legend(fontsize=7, loc="upper right", framealpha=0.95)
    ax_hd.grid(True, alpha=0.20, axis="y")
    ax_hd.set_facecolor("white")


def _draw_fingerprint_heatmap(
    ax,
    fp_a,
    fp_b,
    *,
    n_ch,
    n_samples_per_ch,
    n_bits_quant,
    fonts,
    show_colorbar=True,
    show_channel_banner=True,
):
    """
    Draw the chip-A vs chip-B fingerprint bit-pattern heatmap on ``ax``.

    ``fonts`` keys: ``title``, ``axlab``, ``chip_label`` (Chip A/B y-tick labels),
    ``ch_label`` (per-channel banner). Missing keys fall back to ``axlab`` /
    ``legend`` reasonable defaults so the helper can be reused with different
    font scales by ``export_paper_figure_panels_square`` and
    ``export_combined_paper_row``.

    ``show_channel_banner`` toggles the small "Ch1, Ch2, …" labels above the
    heatmap; the combined-row exporter sets this to ``False`` because in a
    thin-strip aspect those labels collide with the panel title.
    """
    fp_matrix = np.array([fp_a, fp_b], dtype=float)
    im = ax.imshow(
        fp_matrix, aspect="auto", cmap="RdYlGn",
        interpolation="nearest", vmin=0, vmax=1,
    )
    chip_size = fonts.get("chip_label", fonts.get("axlab", 9))
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Chip A", "Chip B"], fontsize=chip_size, fontweight="bold")
    ax.set_xlabel("Fingerprint bit index", fontsize=fonts.get("axlab", 9))
    ax.tick_params(labelsize=fonts.get("tick", fonts.get("axlab", 9)))
    total_bits = len(fp_a)
    ax.set_title(
        f"Fingerprint bit patterns — {n_ch}ch × {n_samples_per_ch}samples × {n_bits_quant}b = {total_bits} bits",
        fontsize=fonts.get("title", 9),
        fontweight="bold",
    )
    boundary_step = n_samples_per_ch * n_bits_quant
    for b in range(1, n_ch):
        ax.axvline(b * boundary_step - 0.5, color="white", lw=1.8)
    if show_channel_banner:
        ch_size = fonts.get("ch_label", fonts.get("legend", 7.5))
        for ch in range(1, n_ch + 1):
            ax.text(
                ch * boundary_step - boundary_step // 2,
                -0.65,
                f"Ch{ch}",
                ha="center",
                fontsize=ch_size,
                color="0.4",
            )
    if show_colorbar:
        plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="bit value")
    ax.set_facecolor("white")
    return im


def plot_combined_panel(save_path="one_puf_two_chiplet.png", figsize=(8.5, 5)):
    """Combined-technique spectrum + metric callouts."""
    title = "All combined κ×3 (maximum PUF entropy)"
    color = PUF_PLOT_LINE_PRIMARY

    print(f"Simulating: {title}...", flush=True)
    hd_db, _, _, _, _ = simulate(TECH_COMBINED)
    peak, floor, _, n_feats, local_er = compute_metrics(hd_db)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    fig.patch.set_facecolor("white")

    ax.plot(WL_NM, hd_db, color=color, lw=1.5, alpha=0.85)
    ax.fill_between(WL_NM, hd_db, np.clip(hd_db.min() - 2, -40, -40), alpha=0.12, color=color)
    ax.axhline(-15, color="0.45", lw=0.6, ls=":", alpha=0.45)
    ax.axhline(-30, color="0.35", lw=0.6, ls=":", alpha=0.45)

    _style_white_spectrum_axes(
        ax,
        xlabel="Wavelength (nm)",
        ylabel="H_drop (dB)",
        title=title,
        xlim=(float(WL_NM[0]), float(WL_NM[-1])),
        ylim=(-35.0, 3.0),
    )

    er_color = "#27ae60" if local_er >= 15 else ("#e67e22" if local_er >= 8 else "#c0392b")
    ax.text(
        0.98,
        0.97,
        f"Peak:  {peak:.1f} dB\n"
        f"Floor: {floor:.1f} dB\n"
        f"Local ER: {local_er:.1f} dB\n"
        f"Features: {n_feats}",
        transform=ax.transAxes,
        color="0.15",
        fontsize=8.5,
        ha="right",
        va="top",
        bbox=dict(fc="#f8f8f8", ec="#cccccc", alpha=0.95, pad=3),
    )
    ax.text(
        0.02,
        0.97,
        f"ER={local_er:.0f}dB",
        transform=ax.transAxes,
        color=er_color,
        fontsize=10,
        fontweight="bold",
        va="top",
        bbox=dict(fc="#f8f8f8", ec="#cccccc", alpha=0.95, pad=2),
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved → {save_path}")


def plot_drop_port_with_wdm_carriers(
    save_path="one_puf_two_chiplet_wdm_on_spectrum.png",
    tech=None,
    lambda0_nm=WDM_LAMBDA0_NM,
    channel_spacing_nm=WDM_CHANNEL_SPACING_NM,
    n_channels=WDM_N_CHANNELS,
    figsize=(9.0, 5.2),
):
    """Drop spectrum with chip A / chip B carrier wavelengths marked."""
    if tech is None:
        tech = TECH_COMBINED

    wl_a_nm, wl_b_nm = make_interleaved_wavelength_grids_nm(
        lambda0_nm, channel_spacing_nm, n_channels
    )

    print(f"Plotting WDM carriers on drop spectrum → {save_path}...", flush=True)
    hd_db, _, _, _, _ = simulate(tech)
    peak, floor, _, n_feats, local_er = compute_metrics(hd_db)

    y_a = np.interp(wl_a_nm, WL_NM, hd_db)
    y_b = np.interp(wl_b_nm, WL_NM, hd_db)

    color_spec = PUF_PLOT_LINE_PRIMARY
    color_a = PUF_PLOT_CH_COLORS[0]
    color_b = PUF_PLOT_CH_COLORS[1]

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    fig.patch.set_facecolor("white")

    ax.plot(WL_NM, hd_db, color=color_spec, lw=1.5, alpha=0.85, label="H_drop (dB)")
    ax.fill_between(WL_NM, hd_db, np.clip(hd_db.min() - 2, -40, -40), alpha=0.12, color=color_spec)

    for w in wl_a_nm:
        ax.axvline(w, color=color_a, lw=1.4, ls=":", alpha=0.75, zorder=2)
    for w in wl_b_nm:
        ax.axvline(w, color=color_b, lw=1.4, ls=":", alpha=0.75, zorder=2)

    ax.scatter(
        wl_a_nm,
        y_a,
        s=52,
        c=color_a,
        edgecolors="0.2",
        linewidths=0.5,
        zorder=5,
        label=f"Chip A carriers ({len(wl_a_nm)}×)",
    )
    ax.scatter(
        wl_b_nm,
        y_b,
        s=52,
        c=color_b,
        edgecolors="0.2",
        linewidths=0.5,
        zorder=5,
        marker="s",
        label=f"Chip B carriers ({len(wl_b_nm)}×)",
    )

    _style_white_spectrum_axes(
        ax,
        xlabel="Wavelength (nm)",
        ylabel="H_drop (dB)",
        title="Contra-DC drop port + interleaved WDM carrier grids",
        xlim=(float(WL_NM[0]), float(WL_NM[-1])),
        ylim=(-35.0, 3.0),
    )
    ax.legend(fontsize=8, loc="lower right", framealpha=0.95)

    ax.text(
        0.98,
        0.97,
        f"λ₀={lambda0_nm} nm  Δλ={channel_spacing_nm} nm  N={int(n_channels)}/comb\n"
        f"Peak: {peak:.1f} dB  Floor: {floor:.1f} dB\n"
        f"Local ER: {local_er:.1f} dB  Features: {n_feats}",
        transform=ax.transAxes,
        color="0.15",
        fontsize=8,
        ha="right",
        va="top",
        bbox=dict(fc="#f8f8f8", ec="#cccccc", alpha=0.95, pad=4),
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved → {save_path}")


def _paper_figure_data(
    tech=None,
    bit_rate=25e9,
    sps=32,
    n_bits=128,
    n_samples_per_ch=128,
    n_bits_quant=4,
    seeds=None,
    lambda0_nm=WDM_LAMBDA0_NM,
    channel_spacing_nm=WDM_CHANNEL_SPACING_NM,
    n_channels=WDM_N_CHANNELS,
    sweep_param="spacing",
    n_sweep=18,
):
    """Shared simulation bundle for ``plot_paper_figure`` and per-panel exports."""
    if tech is None:
        tech = TECH_COMBINED
    if seeds is None:
        seeds = [42, 137, 256, 999]

    n_ch = int(n_channels)
    print("Simulating PUF transfer function …", flush=True)
    hd_db, h_grid, _, _, _ = simulate(tech)

    print("Computing high-res drop spectrum …", flush=True)
    wl_hires_nm = np.linspace(float(WL_NM[0]), float(WL_NM[-1]), 2000)
    wl_hires_m = wl_hires_nm * 1e-9
    k12_arr, lam_arr, ps_pos, z_c, d_l, mx = puf_transfer_bundle(tech)
    h_hires = np.array([
        drop_port_H_unnorm_at_wl(wl, tech, k12_arr, lam_arr, ps_pos, z_c, d_l) / mx
        for wl in wl_hires_m
    ])
    hd_db_hires = 10 * np.log10(np.clip(np.abs(h_hires) ** 2, 1e-12, 1.0))

    wl_a_nm, wl_b_nm = make_interleaved_wavelength_grids_nm(
        lambda0_nm, channel_spacing_nm, n_ch
    )

    challenges = [make_challenge(n_bits, s) for s in seeds]
    waveforms = [nrz(c, sps) for c in challenges]

    def _chip_responses(wl_nm_arr):
        wl_m = np.asarray(wl_nm_arr) * 1e-9
        return [
            apply_puf(waveforms[ci], wl_m[ci], bit_rate, sps, WL_M, h_grid)
            for ci in range(n_ch)
        ]

    print("Computing chip A responses …", flush=True)
    resp_a = _chip_responses(wl_a_nm)
    print("Computing chip B responses …", flush=True)
    resp_b = _chip_responses(wl_b_nm)

    key_a, fp_a = make_key(resp_a, n_samples_per_ch, n_bits_quant)
    key_b, fp_b = make_key(resp_b, n_samples_per_ch, n_bits_quant)
    hd_bits, n_cmp = hamming_distance(fp_a, fp_b)
    hd_frac = hd_bits / n_cmp * 100

    print(f"Running parameter sweep ({sweep_param}, {n_sweep} points) …", flush=True)
    if sweep_param == "spacing":
        sweep_vals = np.linspace(0.3, 5.0, n_sweep)
        sweep_label = "Carrier spacing Δλ (nm)"
        sweep_marker = channel_spacing_nm
    else:
        sweep_vals = np.linspace(1.0, 5.0, n_sweep)
        sweep_label = "κ multiplier"
        sweep_marker = tech["kappa_mult"]

    hd_sweep = []
    for sv in sweep_vals:
        if sweep_param == "spacing":
            wa, wb = make_interleaved_wavelength_grids_nm(lambda0_nm, sv, n_ch)
            ra = _chip_responses(wa)
            rb = _chip_responses(wb)
        else:
            t2 = {**tech, "kappa_mult": sv}
            _, hg2, _, _, _ = simulate(t2)

            def _r(wl_nm_arr, hg):
                wl_m = np.asarray(wl_nm_arr) * 1e-9
                return [
                    apply_puf(waveforms[ci], wl_m[ci], bit_rate, sps, WL_M, hg)
                    for ci in range(n_ch)
                ]

            ra = _r(wl_a_nm, hg2)
            rb = _r(wl_b_nm, hg2)

        _, fpa = make_key(ra, n_samples_per_ch, n_bits_quant)
        _, fpb = make_key(rb, n_samples_per_ch, n_bits_quant)
        hd_sv, nc = hamming_distance(fpa, fpb)
        hd_sweep.append(hd_sv / nc * 100)

    panel_g_spacing_nm = np.asarray(PANEL_G_CARRIER_SPACINGS_NM, dtype=float)
    panel_g_hd_pct = []
    for sv in panel_g_spacing_nm:
        wa, wb = make_interleaved_wavelength_grids_nm(lambda0_nm, sv, n_ch)
        ra = _chip_responses(wa)
        rb = _chip_responses(wb)
        _, fpa = make_key(ra, n_samples_per_ch, n_bits_quant)
        _, fpb = make_key(rb, n_samples_per_ch, n_bits_quant)
        hd_pg, nc_pg = hamming_distance(fpa, fpb)
        panel_g_hd_pct.append(hd_pg / nc_pg * 100)
    panel_g_hd_pct = np.asarray(panel_g_hd_pct, dtype=float)

    color_spec = PUF_PLOT_LINE_PRIMARY
    color_a = PUF_PLOT_CH_COLORS[0]
    color_b = PUF_PLOT_CH_COLORS[1]

    return SimpleNamespace(
        tech=tech,
        bit_rate=bit_rate,
        sps=sps,
        n_bits=n_bits,
        n_ch=n_ch,
        n_samples_per_ch=n_samples_per_ch,
        n_bits_quant=n_bits_quant,
        seeds=seeds,
        lambda0_nm=lambda0_nm,
        channel_spacing_nm=channel_spacing_nm,
        sweep_param=sweep_param,
        hd_db=hd_db,
        h_grid=h_grid,
        wl_hires_nm=wl_hires_nm,
        hd_db_hires=hd_db_hires,
        wl_a_nm=wl_a_nm,
        wl_b_nm=wl_b_nm,
        challenges=challenges,
        waveforms=waveforms,
        resp_a=resp_a,
        resp_b=resp_b,
        key_a=key_a,
        key_b=key_b,
        fp_a=fp_a,
        fp_b=fp_b,
        hd_bits=hd_bits,
        n_cmp=n_cmp,
        hd_frac=hd_frac,
        sweep_vals=sweep_vals,
        hd_sweep=hd_sweep,
        sweep_label=sweep_label,
        sweep_marker=sweep_marker,
        color_spec=color_spec,
        color_a=color_a,
        color_b=color_b,
        panel_g_spacing_nm=panel_g_spacing_nm,
        panel_g_hd_pct=panel_g_hd_pct,
    )


def plot_paper_figure(
    save_path="one_puf_two_chiplet_paper.png",
    tech=None,
    bit_rate=25e9,
    sps=32,
    n_bits=128,
    n_samples_per_ch=128,
    n_bits_quant=4,
    seeds=None,
    lambda0_nm=WDM_LAMBDA0_NM,
    channel_spacing_nm=WDM_CHANNEL_SPACING_NM,
    n_channels=WDM_N_CHANNELS,
    sweep_param="spacing",  # "spacing" | "kappa"
    n_sweep=18,
):
    """
    8-panel paper figure for the one-PUF-two-chiplet concept.

    Panels
    ------
    Drop port H_drop(λ) with both carrier combs marked
    Chip A challenge bit streams (first 2 channels)
    Chip B challenge bit streams (first 2 channels)
    Chip A time-domain drop response (channels 1 & 2)
    Chip B time-domain drop response (channels 1 & 2)
    Fingerprint bit-pattern heatmap — Chip A vs B
    Hamming distance (A vs B) vs carrier spacing — bars at fixed Δλ in
        ``PANEL_G_CARRIER_SPACINGS_NM`` + ideal 50 % band
    Hamming distance vs swept parameter (carrier spacing or kappa_mult)
    """
    import matplotlib.gridspec as gridspec

    d = _paper_figure_data(
        tech=tech,
        bit_rate=bit_rate,
        sps=sps,
        n_bits=n_bits,
        n_samples_per_ch=n_samples_per_ch,
        n_bits_quant=n_bits_quant,
        seeds=seeds,
        lambda0_nm=lambda0_nm,
        channel_spacing_nm=channel_spacing_nm,
        n_channels=n_channels,
        sweep_param=sweep_param,
        n_sweep=n_sweep,
    )

    wl_hires_nm = d.wl_hires_nm
    hd_db_hires = d.hd_db_hires
    wl_a_nm = d.wl_a_nm
    wl_b_nm = d.wl_b_nm
    challenges = d.challenges
    waveforms = d.waveforms
    resp_a = d.resp_a
    resp_b = d.resp_b
    key_a = d.key_a
    key_b = d.key_b
    fp_a = d.fp_a
    fp_b = d.fp_b
    hd_bits = d.hd_bits
    n_cmp = d.n_cmp
    hd_frac = d.hd_frac
    sweep_vals = d.sweep_vals
    hd_sweep = d.hd_sweep
    sweep_label = d.sweep_label
    sweep_marker = d.sweep_marker
    n_ch = d.n_ch
    n_samples_per_ch = d.n_samples_per_ch
    n_bits_quant = d.n_bits_quant
    bit_rate = d.bit_rate
    sps = d.sps
    color_spec = d.color_spec
    color_a = d.color_a
    color_b = d.color_b

    # ── Figure layout ──────────────────────────────────────────────
    fig = plt.figure(figsize=(17, 14))
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(
        4, 4, figure=fig,
        hspace=0.60, wspace=0.42,
        left=0.06, right=0.97, top=0.93, bottom=0.06,
    )

    ax_tf     = fig.add_subplot(gs[0, :])       # (a) full-width spectrum
    ax_bits_a = fig.add_subplot(gs[1, :2])      # (b) chip A bit streams
    ax_bits_b = fig.add_subplot(gs[1, 2:])      # (c) chip B bit streams
    ax_resp_a = fig.add_subplot(gs[2, :2])      # (d) chip A time response
    ax_resp_b = fig.add_subplot(gs[2, 2:])      # (e) chip B time response
    ax_fp     = fig.add_subplot(gs[3, :2])      # (f) fingerprint heatmap
    ax_hd     = fig.add_subplot(gs[3, 2])       # (g) HD bar
    ax_sweep  = fig.add_subplot(gs[3, 3])       # (h) HD sweep

    # ── (a) Drop port spectrum ─────────────────────────────────────
    ax_tf.plot(wl_hires_nm, hd_db_hires, color=color_spec, lw=1.6, alpha=0.88, label="Drop Port Amplitude (dB)")
    ax_tf.fill_between(wl_hires_nm, hd_db_hires, -40, alpha=0.10, color=color_spec)

    y_a = np.interp(wl_a_nm, wl_hires_nm, hd_db_hires)
    y_b = np.interp(wl_b_nm, wl_hires_nm, hd_db_hires)
    for i, (w, y) in enumerate(zip(wl_a_nm, y_a)):
        ax_tf.axvline(w, color=color_a, lw=1.2, ls=":", alpha=0.75,
                      label="Chip A carriers" if i == 0 else "")
        ax_tf.scatter([w], [y], s=55, c=color_a, edgecolors="0.2", lw=0.6, zorder=5)
    for i, (w, y) in enumerate(zip(wl_b_nm, y_b)):
        ax_tf.axvline(w, color=color_b, lw=1.2, ls="--", alpha=0.75,
                      label="Chip B carriers" if i == 0 else "")
        ax_tf.scatter([w], [y], s=55, c=color_b, edgecolors="0.2", lw=0.6,
                      marker="s", zorder=5)

    _style_white_spectrum_axes(
        ax_tf,
        xlabel="Wavelength (nm)",
        ylabel="Drop Port Amplitude (dB)",
        title="Contra-DC drop port — one PUF, two interleaved WDM carrier grids",
        xlim=(float(WL_NM[0]), float(WL_NM[-1])),
    )
    ax_tf.legend(fontsize=8, loc="lower right", framealpha=0.95, ncol=3)

    # Key hashes (truncated) shown on spectrum
    ax_tf.text(
        0.01, 0.97,
        f"K_A = {key_a[:20]}…\nK_B = {key_b[:20]}…",
        transform=ax_tf.transAxes, fontsize=7.5, va="top", family="monospace",
        bbox=dict(fc="#f8f8f8", ec="#cccccc", alpha=0.95, pad=3),
    )

    # ── (b)/(c) Challenge bit streams ─────────────────────────────
    n_show_bits = 40
    t_bits = np.arange(n_show_bits)

    for ax_b, chip_label, chip_color, wl_arr in [
        (ax_bits_a, "Chip A", color_a, wl_a_nm),
        (ax_bits_b, "Chip B", color_b, wl_b_nm),
    ]:
        for ci in range(min(n_ch, 4)):
            bits = challenges[ci][:n_show_bits]
            offset = ci * 1.6
            ax_b.step(t_bits, bits + offset, where="post",
                      color=PUF_PLOT_CH_COLORS[ci], lw=1.3,
                      label=f"Ch{ci+1}  λ={wl_arr[ci]:.1f} nm")
            ax_b.fill_between(t_bits, offset, bits + offset,
                              step="post", alpha=0.12, color=PUF_PLOT_CH_COLORS[ci])
        ax_b.set_xlim(0, n_show_bits - 1)
        ax_b.set_yticks([0.5 + ci * 1.6 for ci in range(min(n_ch, 4))])
        ax_b.set_yticklabels([f"Ch{ci+1}" for ci in range(min(n_ch, 4))], fontsize=8)
        ax_b.set_xlabel("Bit index", fontsize=9)
        ax_b.set_title(f"{chip_label} — challenge bit streams", fontsize=9, fontweight="bold")
        ax_b.legend(fontsize=7, loc="upper right", framealpha=0.9)
        ax_b.grid(True, alpha=0.20)
        ax_b.set_facecolor("white")

    # ── (d)/(e) Time-domain responses ─────────────────────────────
    n_sym_show = 14
    n_t = n_sym_show * sps
    t_ns = np.arange(n_t) / (bit_rate * sps) * 1e9

    for ax_r, chip_label, chip_color, resp_list, wl_arr in [
        (ax_resp_a, "Chip A", color_a, resp_a, wl_a_nm),
        (ax_resp_b, "Chip B", color_b, resp_b, wl_b_nm),
    ]:
        # TX input (gray reference)
        wfm_in = waveforms[0][:n_t]
        ax_r.plot(t_ns, wfm_in / (np.max(np.abs(wfm_in)) + 1e-9),
                  color="gray", lw=0.9, alpha=0.35, ls="--", label="TX (ref)")
        for ci in range(min(n_ch, 4)):
            resp = resp_list[ci][:n_t]
            norm = np.max(np.abs(resp)) + 1e-9
            ax_r.plot(t_ns, resp / norm,
                      color=PUF_PLOT_CH_COLORS[ci], lw=1.2, alpha=0.85,
                      label=f"Ch{ci+1}  λ={wl_arr[ci]:.1f} nm")
        ax_r.set_xlabel("Time (ns)", fontsize=9)
        ax_r.set_ylabel("Norm. amplitude", fontsize=9)
        ax_r.set_title(f"{chip_label} — drop port response waveforms", fontsize=9, fontweight="bold")
        ax_r.legend(fontsize=7, loc="upper right", framealpha=0.9)
        ax_r.grid(True, alpha=0.20)
        ax_r.set_facecolor("white")

    # ── (f) Fingerprint heatmap ────────────────────────────────────
    fp_matrix = np.array([fp_a, fp_b], dtype=float)
    im = ax_fp.imshow(fp_matrix, aspect="auto", cmap="RdYlGn",
                      interpolation="nearest", vmin=0, vmax=1)
    ax_fp.set_yticks([0, 1])
    ax_fp.set_yticklabels(["Chip A", "Chip B"], fontsize=9, fontweight="bold")
    ax_fp.set_xlabel("Fingerprint bit index", fontsize=9)
    total_bits = len(fp_a)
    ax_fp.set_title(
        f"Fingerprint bit patterns — {n_ch}ch × {n_samples_per_ch}samples × {n_bits_quant}b = {total_bits} bits",
        fontsize=9,
        fontweight="bold",
    )
    boundary_step = n_samples_per_ch * n_bits_quant
    for b in range(1, n_ch):
        ax_fp.axvline(b * boundary_step - 0.5, color="white", lw=1.8)
    for ch in range(1, n_ch + 1):
        ax_fp.text(
            ch * boundary_step - boundary_step // 2,
            -0.65,
            f"Ch{ch}",
            ha="center",
            fontsize=7.5,
            color="0.4",
        )
    plt.colorbar(im, ax=ax_fp, fraction=0.018, pad=0.01, label="bit value")
    ax_fp.set_facecolor("white")

    # ── (g) Hamming distance vs carrier spacing (or sweep param) ──
    _panel_g_hamming_vs_sweep_bars(ax_hd, d.panel_g_spacing_nm, d.panel_g_hd_pct)

    # ── (h) HD vs swept parameter ──────────────────────────────────
    sweep_arr = np.array(hd_sweep)
    good_band = (sweep_arr >= 45) & (sweep_arr <= 55)
    ax_sweep.plot(sweep_vals, sweep_arr, "o-",
                  color=PUF_PLOT_CH_COLORS[2], lw=1.5, ms=4.5, alpha=0.88,
                  label="HD (A vs B)")
    ax_sweep.fill_between(sweep_vals, 45, 55, alpha=0.10, color="k", label="±5 % of 50 %")
    ax_sweep.axhline(50, color="k", lw=1.0, ls="--", alpha=0.5)
    ax_sweep.axvline(sweep_marker, color="0.5", lw=1.1, ls=":", alpha=0.75,
                     label=f"current = {sweep_marker}")
    ax_sweep.scatter(
        sweep_vals[good_band], sweep_arr[good_band],
        s=30, color="#27ae60", zorder=5, label="≈ 50 %",
    )
    ax_sweep.set_xlabel(sweep_label, fontsize=8.5)
    ax_sweep.set_ylabel("HD (%)", fontsize=8.5)
    ax_sweep.set_title(f"Hamming distance vs {sweep_label}", fontsize=9, fontweight="bold")
    ax_sweep.set_ylim(0, 72)
    ax_sweep.legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax_sweep.grid(True, alpha=0.20)
    ax_sweep.set_facecolor("white")

    fig.suptitle(
        "One PUF — Two Chiplets: Interleaved WDM Fingerprinting via Contra-DC Drop Port",
        fontsize=12.5,
        fontweight="bold",
        color="0.10",
    )

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved → {save_path}")
    return {
        "key_a": key_a, "key_b": key_b,
        "hd_bits": hd_bits, "n_cmp": n_cmp, "hd_frac": hd_frac,
        "sweep_vals": sweep_vals, "hd_sweep": hd_sweep,
    }


def _quantization_illustration_data(
    *,
    tech=None,
    bit_rate=25e9,
    sps=32,
    n_bits=128,
    seeds=None,
    channel_index=0,
    lambda0_nm=WDM_LAMBDA0_NM,
    channel_spacing_nm=WDM_CHANNEL_SPACING_NM,
    n_bits_quant_illustrative=2,
    n_samples_illustrative=16,
    h_grid=None,
):
    """
    Compute the one-channel response + min–max quantization grid used by the
    paper-style quantization illustration.

    If ``h_grid`` is supplied the simulate(tech) call is skipped — useful when
    a caller already has the drop-port transfer function from another data
    bundle (e.g. ``_paper_figure_data.h_grid``).
    """
    if tech is None:
        tech = TECH_COMBINED
    if seeds is None:
        seeds = [42, 137, 256, 999]

    wl_carrier_nm = lambda0_nm + channel_index * channel_spacing_nm
    wl_carrier_m = wl_carrier_nm * 1e-9

    if h_grid is None:
        print(
            f"Simulating quantization illustration (Ch{channel_index+1}, λ={wl_carrier_nm:.1f} nm) …",
            flush=True,
        )
        _, h_grid, _, _, _ = simulate(tech)

    challenge = make_challenge(n_bits, seeds[channel_index])
    waveform = nrz(challenge, sps)
    response = apply_puf(waveform, wl_carrier_m, bit_rate, sps, WL_M, h_grid)

    n_samples = int(n_samples_illustrative)
    n_bq = int(n_bits_quant_illustrative)
    levels = int(2**n_bq)

    # same sampling + min–max normalization as ``extract_fingerprint`` / ``quantize``
    idx = np.linspace(0, len(response) - 1, n_samples, dtype=int)
    samples = response[idx]
    lo = float(samples.min())
    hi = float(samples.max())
    if hi == lo:
        hi = lo + 1e-9
    samples_norm = (samples - lo) / (hi - lo)
    q_idx = np.clip(np.floor(samples_norm * levels), 0, levels - 1).astype(int)
    bit_fmt = f"0{n_bq}b"
    bit_strs = [format(int(q), bit_fmt) for q in q_idx]

    # full waveform in the same normalized space (may exceed [0,1] outside samples)
    t_full_ns = np.arange(len(response)) / (bit_rate * sps) * 1e9
    response_norm = (response - lo) / (hi - lo)
    t_sample_ns = idx / (bit_rate * sps) * 1e9
    t_window_ns = float(t_full_ns[-1])

    level_edges = np.linspace(0.0, 1.0, levels + 1)
    level_centers = 0.5 * (level_edges[:-1] + level_edges[1:])
    ch_color = PUF_PLOT_CH_COLORS[channel_index % len(PUF_PLOT_CH_COLORS)]

    return SimpleNamespace(
        t_full_ns=t_full_ns,
        response_norm=response_norm,
        t_sample_ns=t_sample_ns,
        samples_norm=samples_norm,
        q_idx=q_idx,
        bit_strs=bit_strs,
        bit_fmt=bit_fmt,
        level_edges=level_edges,
        level_centers=level_centers,
        t_window_ns=t_window_ns,
        ch_color=ch_color,
        wl_carrier_nm=float(wl_carrier_nm),
        levels=levels,
        n_bq=n_bq,
        channel_index=int(channel_index),
    )


def _draw_quantization_panel(ax, ax_bits, data, *, fonts, show_window_annotation=True):
    """
    Render the quantization waveform + bit strip into ``ax`` and ``ax_bits``.

    ``fonts`` keys: ``title``, ``axlab``, ``bits_axlab``, ``tick``, ``legend``,
    ``level``, ``bits``. Missing keys fall back to ``axlab`` / ``legend``.

    ``show_window_annotation`` toggles the small "bits (window) = …" footer
    that the standalone figure shows below the bit strip; the combined-row
    exporter sets this to ``False`` so the footer does not collide with the
    fingerprint heatmap drawn directly underneath.
    """
    levels = data.levels
    level_edges = data.level_edges
    level_centers = data.level_centers
    t_full_ns = data.t_full_ns
    response_norm = data.response_norm
    t_sample_ns = data.t_sample_ns
    samples_norm = data.samples_norm
    bit_strs = data.bit_strs
    bit_fmt = data.bit_fmt
    t_window_ns = data.t_window_ns
    ch_color = data.ch_color

    axlab_size = fonts.get("axlab", 11)
    bits_axlab_size = fonts.get("bits_axlab", axlab_size)

    band_colors = ["#f4f6f8", "#e8ecef"]
    for li in range(levels):
        ax.axhspan(
            level_edges[li], level_edges[li + 1],
            color=band_colors[li % 2], alpha=0.9, zorder=0,
        )
    for edge in level_edges:
        ax.axhline(edge, color="0.55", lw=0.8, ls="--", alpha=0.7, zorder=1)

    ax.plot(
        t_full_ns, response_norm,
        color=ch_color, lw=1.6, alpha=0.95, zorder=3,
        label=f"Ch{data.channel_index+1} response λ={data.wl_carrier_nm:.1f} nm",
    )

    for ts, ns_v in zip(t_sample_ns, samples_norm):
        ax.vlines(ts, 0.0, ns_v, color="0.45", lw=0.6, ls=":", alpha=0.7, zorder=2)
    ax.scatter(
        t_sample_ns, samples_norm,
        s=55, facecolor="white", edgecolors="0.1", linewidths=1.2, zorder=5,
        label=f"{len(t_sample_ns)} samples",
    )

    x_label = t_window_ns * 1.005
    for li in range(levels):
        ax.text(
            x_label, level_centers[li],
            f"L{li} = {format(li, bit_fmt)}",
            va="center", ha="left",
            fontsize=fonts.get("level", 14), family="monospace", color="0.15",
            bbox=dict(fc="white", ec="0.5", lw=0.5, alpha=0.9, pad=1.5),
        )

    ax.set_xlim(0.0, t_window_ns * 1.09)
    ax.set_ylim(-0.08, 1.08)
    ax.set_ylabel("Normalized amplitude", fontsize=axlab_size)
    ax.set_title(
        f"Drop-port response quantization — Ch{data.channel_index+1}  "
        f"({levels} levels / {data.n_bq} bits per sample)",
        fontsize=fonts.get("title", 13), fontweight="bold",
    )
    ax.tick_params(labelbottom=False, labelsize=fonts.get("tick", 10))
    ax.grid(True, alpha=0.20, axis="x", zorder=0)
    ax.legend(fontsize=fonts.get("legend", 10), loc="upper left", framealpha=0.95)
    ax.set_facecolor("white")

    # Bottom: bit strip aligned with samples
    ax_bits.set_facecolor("white")
    ax_bits.set_ylim(0, 1)
    ax_bits.set_yticks([])
    for ts, bstr in zip(t_sample_ns, bit_strs):
        ax_bits.vlines(ts, 0.05, 0.95, color="0.75", lw=0.5, alpha=0.6)
        ax_bits.text(
            ts, 0.5, bstr,
            ha="center", va="center",
            fontsize=fonts.get("bits", 14), family="monospace", fontweight="bold", color="0.1",
            bbox=dict(fc=ch_color, ec="0.2", lw=0.5, alpha=0.22, pad=1.8),
        )
    ax_bits.set_xlabel("Time (ns)", fontsize=axlab_size)
    ax_bits.set_ylabel("bits", fontsize=bits_axlab_size)
    ax_bits.tick_params(labelsize=fonts.get("tick", 10))
    ax_bits.grid(False)

    full_bits = "".join(bit_strs)
    if show_window_annotation:
        ax_bits.text(
            0.99, -0.55,
            f"bits (window) = {full_bits}",
            transform=ax_bits.transAxes,
            ha="right", va="top",
            fontsize=fonts.get("legend", 10), family="monospace", color="0.2",
        )
    return full_bits


def plot_quantization_illustration(
    save_path="one_puf_two_chiplet_quantization.png",
    *,
    tech=None,
    bit_rate=25e9,
    sps=32,
    n_bits=128,
    seeds=None,
    channel_index=0,
    lambda0_nm=WDM_LAMBDA0_NM,
    channel_spacing_nm=WDM_CHANNEL_SPACING_NM,
    n_bits_quant_illustrative=2,
    n_samples_illustrative=16,
    figsize=(10.0, 6.5),
):
    """
    Paper panel: one channel's drop-port response with the quantization levels
    overlaid and the resulting bits per sample shown below.

    ``n_bits_quant_illustrative`` controls the number of levels shown
    (2 bits → 4 levels — intentionally small for readability in a paper figure).
    The sample selection / min–max normalization mirrors ``extract_fingerprint``
    and ``quantize`` exactly, so this is a faithful illustration of the pipeline
    (just at coarser granularity than the 4-bit default used for key generation).
    """
    data = _quantization_illustration_data(
        tech=tech,
        bit_rate=bit_rate,
        sps=sps,
        n_bits=n_bits,
        seeds=seeds,
        channel_index=channel_index,
        lambda0_nm=lambda0_nm,
        channel_spacing_nm=channel_spacing_nm,
        n_bits_quant_illustrative=n_bits_quant_illustrative,
        n_samples_illustrative=n_samples_illustrative,
    )

    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[4.2, 1.0], hspace=0.12,
        left=0.09, right=0.97, top=0.92, bottom=0.10,
    )
    ax = fig.add_subplot(gs[0, 0])
    ax_bits = fig.add_subplot(gs[1, 0], sharex=ax)

    fonts_legacy = dict(
        title=15.5,
        axlab=15,
        bits_axlab=14,
        tick=14,
        legend=13,
        level=14,
        bits=14,
    )
    full_bits = _draw_quantization_panel(ax, ax_bits, data, fonts=fonts_legacy)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved → {save_path}")
    return {
        "wl_carrier_nm": data.wl_carrier_nm,
        "n_bits_quant": data.n_bq,
        "levels": data.levels,
        "sample_times_ns": data.t_sample_ns.tolist(),
        "sample_level_indices": data.q_idx.tolist(),
        "sample_bits": list(data.bit_strs),
        "bit_string": full_bits,
    }


def export_paper_figure_panels_square(
    output_dir,
    *,
    figsize=FIGSIZE_SQUARE,
    dpi=150,
    tech=None,
    bit_rate=25e9,
    sps=32,
    n_bits=128,
    n_samples_per_ch=128,
    n_bits_quant=4,
    seeds=None,
    lambda0_nm=WDM_LAMBDA0_NM,
    channel_spacing_nm=WDM_CHANNEL_SPACING_NM,
    n_channels=WDM_N_CHANNELS,
    sweep_param="spacing",
    n_sweep=18,
):
    """
    Save paper figure panels as separate PNGs with square figure size.

    Reuses one ``_paper_figure_data`` run (same numerics as ``plot_paper_figure``).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = _paper_figure_data(
        tech=tech,
        bit_rate=bit_rate,
        sps=sps,
        n_bits=n_bits,
        n_samples_per_ch=n_samples_per_ch,
        n_bits_quant=n_bits_quant,
        seeds=seeds,
        lambda0_nm=lambda0_nm,
        channel_spacing_nm=channel_spacing_nm,
        n_channels=n_channels,
        sweep_param=sweep_param,
        n_sweep=n_sweep,
    )

    wl_hires_nm = d.wl_hires_nm
    hd_db_hires = d.hd_db_hires
    wl_a_nm = d.wl_a_nm
    wl_b_nm = d.wl_b_nm
    challenges = d.challenges
    waveforms = d.waveforms
    resp_a = d.resp_a
    resp_b = d.resp_b
    key_a = d.key_a
    key_b = d.key_b
    fp_a = d.fp_a
    fp_b = d.fp_b
    hd_bits = d.hd_bits
    n_cmp = d.n_cmp
    hd_frac = d.hd_frac
    sweep_vals = d.sweep_vals
    hd_sweep = d.hd_sweep
    sweep_label = d.sweep_label
    sweep_marker = d.sweep_marker
    n_ch = d.n_ch
    n_samples_per_ch = d.n_samples_per_ch
    n_bits_quant = d.n_bits_quant
    bit_rate = d.bit_rate
    sps = d.sps
    color_spec = d.color_spec
    color_a = d.color_a
    color_b = d.color_b

    # ── (a) spectrum ─────────────────────────────────────────────
    fig, ax_tf = plt.subplots(1, 1, figsize=figsize)
    fig.patch.set_facecolor("white")
    ax_tf.plot(wl_hires_nm, hd_db_hires, color=color_spec, lw=1.6, alpha=0.88, label="H_drop (dB)")
    ax_tf.fill_between(wl_hires_nm, hd_db_hires, -40, alpha=0.10, color=color_spec)
    y_a = np.interp(wl_a_nm, wl_hires_nm, hd_db_hires)
    y_b = np.interp(wl_b_nm, wl_hires_nm, hd_db_hires)
    for i, (w, y) in enumerate(zip(wl_a_nm, y_a)):
        ax_tf.axvline(w, color=color_a, lw=1.2, ls=":", alpha=0.75,
                      label="Chip A carriers" if i == 0 else "")
        ax_tf.scatter([w], [y], s=55, c=color_a, edgecolors="0.2", lw=0.6, zorder=5)
    for i, (w, y) in enumerate(zip(wl_b_nm, y_b)):
        ax_tf.axvline(w, color=color_b, lw=1.2, ls="--", alpha=0.75,
                      label="Chip B carriers" if i == 0 else "")
        ax_tf.scatter([w], [y], s=55, c=color_b, edgecolors="0.2", lw=0.6,
                      marker="s", zorder=5)
    _style_white_spectrum_axes(
        ax_tf,
        xlabel="Wavelength (nm)",
        ylabel="H_drop (dB)",
        title="Contra-DC drop port — one PUF, two interleaved WDM carrier grids",
        xlim=(float(WL_NM[0]), float(WL_NM[-1])),
    )
    ax_tf.legend(fontsize=8, loc="lower right", framealpha=0.95, ncol=2)
    ax_tf.text(
        0.01, 0.97,
        f"K_A = {key_a[:20]}…\nK_B = {key_b[:20]}…",
        transform=ax_tf.transAxes, fontsize=7.5, va="top", family="monospace",
        bbox=dict(fc="#f8f8f8", ec="#cccccc", alpha=0.95, pad=3),
    )
    plt.tight_layout()
    plt.savefig(out / "03_paper_a_drop_spectrum.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()

    # ── (b) / (c) bit streams ─────────────────────────────────────
    n_show_bits = 40
    t_bits = np.arange(n_show_bits)

    for fname, chip_label, wl_arr in [
        ("04_paper_b_bits_chip_a.png", "Chip A", wl_a_nm),
        ("05_paper_c_bits_chip_b.png", "Chip B", wl_b_nm),
    ]:
        fig, ax_b = plt.subplots(1, 1, figsize=figsize)
        fig.patch.set_facecolor("white")
        for ci in range(min(n_ch, 4)):
            bits = challenges[ci][:n_show_bits]
            offset = ci * 1.6
            ax_b.step(t_bits, bits + offset, where="post",
                      color=PUF_PLOT_CH_COLORS[ci], lw=1.3,
                      label=f"Ch{ci+1}  λ={wl_arr[ci]:.1f} nm")
            ax_b.fill_between(t_bits, offset, bits + offset,
                              step="post", alpha=0.12, color=PUF_PLOT_CH_COLORS[ci])
        ax_b.set_xlim(0, n_show_bits - 1)
        ax_b.set_yticks([0.5 + ci * 1.6 for ci in range(min(n_ch, 4))])
        ax_b.set_yticklabels([f"Ch{ci+1}" for ci in range(min(n_ch, 4))], fontsize=8)
        ax_b.set_xlabel("Bit index", fontsize=9)
        ax_b.set_title(f"{chip_label} — challenge bit streams", fontsize=9, fontweight="bold")
        ax_b.legend(fontsize=7, loc="upper right", framealpha=0.9)
        ax_b.grid(True, alpha=0.20)
        ax_b.set_facecolor("white")
        plt.tight_layout()
        plt.savefig(out / fname, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close()

    # ── (d) / (e) time responses ─────────────────────────────────
    n_sym_show = 14
    n_t = n_sym_show * sps
    t_ns = np.arange(n_t) / (bit_rate * sps) * 1e9

    for fname, resp_list, wl_arr, chip_label in [
        ("06_paper_d_response_chip_a.png", resp_a, wl_a_nm, "Chip A"),
        ("07_paper_e_response_chip_b.png", resp_b, wl_b_nm, "Chip B"),
    ]:
        fig, ax_r = plt.subplots(1, 1, figsize=figsize)
        fig.patch.set_facecolor("white")
        wfm_in = waveforms[0][:n_t]
        ax_r.plot(t_ns, wfm_in / (np.max(np.abs(wfm_in)) + 1e-9),
                  color="gray", lw=0.9, alpha=0.35, ls="--", label="TX (ref)")
        for ci in range(min(n_ch, 4)):
            resp = resp_list[ci][:n_t]
            norm = np.max(np.abs(resp)) + 1e-9
            ax_r.plot(t_ns, resp / norm,
                      color=PUF_PLOT_CH_COLORS[ci], lw=1.2, alpha=0.85,
                      label=f"Ch{ci+1}  λ={wl_arr[ci]:.1f} nm")
        ax_r.set_xlabel("Time (ns)", fontsize=9)
        ax_r.set_ylabel("Norm. amplitude", fontsize=9)
        ax_r.set_title(f"{chip_label} — drop port response waveforms", fontsize=9, fontweight="bold")
        ax_r.legend(fontsize=7, loc="upper right", framealpha=0.9)
        ax_r.grid(True, alpha=0.20)
        ax_r.set_facecolor("white")
        plt.tight_layout()
        plt.savefig(out / fname, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close()

    # ── (f) fingerprint heatmap ───────────────────────────────────
    fig, ax_fp = plt.subplots(1, 1, figsize=figsize)
    fig.patch.set_facecolor("white")
    _draw_fingerprint_heatmap(
        ax_fp, fp_a, fp_b,
        n_ch=n_ch,
        n_samples_per_ch=n_samples_per_ch,
        n_bits_quant=n_bits_quant,
        fonts=dict(title=9, axlab=9, tick=9, chip_label=9, ch_label=7.5),
        show_colorbar=True,
    )
    plt.tight_layout()
    plt.savefig(out / "08_paper_f_fingerprint_heatmap.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()

    # ── (g) HD vs carrier spacing (bars) ──────────────────────────
    fig, ax_hd = plt.subplots(1, 1, figsize=figsize)
    fig.patch.set_facecolor("white")
    _panel_g_hamming_vs_sweep_bars(ax_hd, d.panel_g_spacing_nm, d.panel_g_hd_pct)
    plt.tight_layout()
    plt.savefig(out / "09_paper_g_hamming_bar.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()

    # ── (h) HD sweep ──────────────────────────────────────────────
    fig, ax_sweep = plt.subplots(1, 1, figsize=figsize)
    fig.patch.set_facecolor("white")
    sweep_arr = np.array(hd_sweep)
    good_band = (sweep_arr >= 45) & (sweep_arr <= 55)
    ax_sweep.plot(sweep_vals, sweep_arr, "o-",
                  color=PUF_PLOT_CH_COLORS[2], lw=1.5, ms=4.5, alpha=0.88,
                  label="HD (A vs B)")
    ax_sweep.fill_between(sweep_vals, 45, 55, alpha=0.10, color="k", label="±5 % of 50 %")
    ax_sweep.axhline(50, color="k", lw=1.0, ls="--", alpha=0.5)
    ax_sweep.axvline(sweep_marker, color="0.5", lw=1.1, ls=":", alpha=0.75,
                     label=f"current = {sweep_marker}")
    ax_sweep.scatter(
        sweep_vals[good_band], sweep_arr[good_band],
        s=30, color="#27ae60", zorder=5, label="≈ 50 %",
    )
    ax_sweep.set_xlabel(sweep_label, fontsize=8.5)
    ax_sweep.set_ylabel("HD (%)", fontsize=8.5)
    ax_sweep.set_title(f"Hamming distance vs {sweep_label}", fontsize=9, fontweight="bold")
    ax_sweep.set_ylim(0, 72)
    ax_sweep.legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax_sweep.grid(True, alpha=0.20)
    ax_sweep.set_facecolor("white")
    plt.tight_layout()
    plt.savefig(out / "10_paper_h_hd_sweep.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()

    paper_names = [
        "03_paper_a_drop_spectrum.png",
        "04_paper_b_bits_chip_a.png",
        "05_paper_c_bits_chip_b.png",
        "06_paper_d_response_chip_a.png",
        "07_paper_e_response_chip_b.png",
        "08_paper_f_fingerprint_heatmap.png",
        "09_paper_g_hamming_bar.png",
        "10_paper_h_hd_sweep.png",
    ]
    print(f"Exported {len(paper_names)} paper panels → {out.resolve()}", flush=True)
    return [str(out / n) for n in paper_names]


def export_all_plots_square(
    output_dir=None,
    *,
    dpi=150,
    figsize=FIGSIZE_SQUARE,
    paper_figure_kwargs=None,
):
    """
    Write all figures from this module into ``output_dir`` as separate square PNGs:

    ``01_combined_spectrum_metrics``, ``02_drop_wdm_carriers``, and
    ``03``–``10`` paper panel PNGs.
    """
    if output_dir is None:
        output_dir = DEFAULT_EXPORT_PLOTS_DIR
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_combined_panel(out / "01_combined_spectrum_metrics.png", figsize=figsize)
    plot_drop_port_with_wdm_carriers(out / "02_drop_wdm_carriers.png", figsize=figsize)

    pkw = dict(paper_figure_kwargs or {})
    pkw.setdefault("dpi", dpi)
    pkw.setdefault("figsize", figsize)
    export_paper_figure_panels_square(out, **pkw)

    plot_quantization_illustration(
        save_path=out / "11_paper_quantization_levels.png",
        figsize=(figsize[0] * 1.5, figsize[1] * 1.08),
    )

    export_combined_paper_row(save_path=out / "12_paper_combined_row.png")

    return out.resolve()


def export_combined_paper_row(
    save_path=None,
    *,
    tech=None,
    figsize=(15.0, 7.5),
    dpi=160,
    font_scale_extra=5,
    font_family="DejaVu Sans",
    quant_channel_index=0,
    quant_n_bits_quant=2,
    quant_n_samples=16,
    paper_kwargs=None,
):
    """
    Single 1×2 paper figure for the one-PUF / two-chiplet section:

    * Column A — quantization waveform + bit strip on top, fingerprint
      heatmap underneath (column-internal 3-row gridspec).
    * Column B — Hamming distance vs carrier spacing (bars).

    Fonts across both panels are bumped by ``font_scale_extra`` and
    forced to ``font_family`` via ``plt.rc_context`` for visual
    consistency. All legends are drawn frameless (no background box).
    """
    import matplotlib.gridspec as gridspec

    if save_path is None:
        save_path = DEFAULT_EXPORT_PLOTS_DIR / "12_paper_combined_row.png"
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    BASE_FONTS = dict(
        title=13, axlab=11, bits_axlab=10, tick=10,
        metric=10, legend=10, level=14, bits=14,
        chip_label=11, ch_label=10,
    )
    fonts = {k: v + font_scale_extra for k, v in BASE_FONTS.items()}

    paper_kwargs = dict(paper_kwargs or {})
    print("[combined-row] running paper-figure data sweep …", flush=True)
    d = _paper_figure_data(tech=tech, **paper_kwargs)

    print("[combined-row] computing quantization illustration …", flush=True)
    qd = _quantization_illustration_data(
        tech=tech if tech is not None else d.tech,
        bit_rate=d.bit_rate,
        sps=d.sps,
        n_bits=d.n_bits,
        seeds=d.seeds,
        channel_index=quant_channel_index,
        lambda0_nm=d.lambda0_nm,
        channel_spacing_nm=d.channel_spacing_nm,
        n_bits_quant_illustrative=quant_n_bits_quant,
        n_samples_illustrative=quant_n_samples,
        h_grid=d.h_grid,                       # reuse the simulation already done by _paper_figure_data
    )

    rc_overrides = {
        "font.family": "sans-serif",
        "font.sans-serif": [font_family, "Arial", "Helvetica", "Liberation Sans"],
        "font.size": 13 + font_scale_extra,
    }

    with plt.rc_context(rc_overrides):
        fig = plt.figure(figsize=figsize)
        fig.patch.set_facecolor("white")
        outer = gridspec.GridSpec(
            1, 2, figure=fig,
            width_ratios=[1.15, 1.0],
            wspace=0.30,
            left=0.05, right=0.985, top=0.94, bottom=0.09,
        )

        # ── Column A: quantization (top) + fingerprint heatmap (bottom) ─
        inner_a = outer[0, 0].subgridspec(
            3, 1,
            height_ratios=[3.6, 0.7, 1.4],
            hspace=0.85,
        )
        axA_main = fig.add_subplot(inner_a[0, 0])
        axA_bits = fig.add_subplot(inner_a[1, 0], sharex=axA_main)
        axA_fp   = fig.add_subplot(inner_a[2, 0])

        _draw_quantization_panel(
            axA_main, axA_bits, qd,
            fonts=fonts,
            show_window_annotation=False,
        )
        leg_a = axA_main.get_legend()
        if leg_a is not None:
            leg_a.set_frame_on(False)

        _draw_fingerprint_heatmap(
            axA_fp, d.fp_a, d.fp_b,
            n_ch=d.n_ch,
            n_samples_per_ch=d.n_samples_per_ch,
            n_bits_quant=d.n_bits_quant,
            fonts=dict(
                title=fonts["title"] - 4,           # the strip is short — keep its title compact
                axlab=fonts["axlab"] - 2,
                tick=fonts["tick"] - 2,
                chip_label=fonts["axlab"] - 1,
                ch_label=fonts["legend"] - 2,
            ),
            show_colorbar=False,
            show_channel_banner=False,
        )
        axA_fp.set_title(axA_fp.get_title(), pad=10)

        # ── Column B: HD vs carrier spacing (bars) ──────────────────────
        axB = fig.add_subplot(outer[0, 1])
        _panel_g_hamming_vs_sweep_bars(axB, d.panel_g_spacing_nm, d.panel_g_hd_pct)
        axB.title.set_fontsize(fonts["title"])
        axB.title.set_fontweight("bold")
        axB.xaxis.label.set_fontsize(fonts["axlab"])
        axB.yaxis.label.set_fontsize(fonts["axlab"])
        axB.tick_params(labelsize=fonts["tick"])
        leg_b = axB.get_legend()
        if leg_b is not None:
            leg_b.set_frame_on(False)
            for txt in leg_b.get_texts():
                txt.set_fontsize(fonts["legend"])

        plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    print(f"Saved → {save_path}")
    return {
        "save_path": str(save_path),
        "fonts": fonts,
        "font_family": font_family,
    }


if __name__ == "__main__":
    import sys

    if "--export-panels" in sys.argv:
        export_all_plots_square()
        sys.exit(0)
    if "--export-combined" in sys.argv:
        export_combined_paper_row()
        sys.exit(0)

    # plot_combined_panel()
    # plot_drop_port_with_wdm_carriers()
    # print()
    # print("=" * 60)
    # print("  Generating paper figure …")
    # print("=" * 60)
    # paper = plot_paper_figure()
    # print()
    # plot_quantization_illustration()
    # print()
    # res = run_interleaved_wavelength_key_comparison()
    # print(
    #     "Interleaved WDM keys (same PUF): "
    #     f"λ₀={res['wdm_lambda0_nm']} nm, Δλ={res['wdm_channel_spacing_nm']} nm, "
    #     f"N={res['wdm_n_channels']} ch / comb",
    #     flush=True,
    # )
    # print(f"  Chip A λ (nm): {np.array2string(res['wl_chip_a_nm'], precision=1)}", flush=True)
    # print(f"  Chip B λ (nm): {np.array2string(res['wl_chip_b_nm'], precision=1)}", flush=True)
    # print(f"  K_chip_A = {res['key_chip_a']}", flush=True)
    # print(f"  K_chip_B = {res['key_chip_b']}", flush=True)
    # hd = res["fingerprint_hamming_bits"]
    # ntot = res["fingerprint_hamming_denominator"]
    # frac = res["fingerprint_hamming_fraction"] * 100
    # print(
    #     f"  Fingerprint Hamming distance (puf_no_ber style): {hd}/{ntot} bits ({frac:.1f}%)",
    #     flush=True,
    # )
