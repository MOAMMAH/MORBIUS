"""
Contra-DC drop port — combined-technique spectrum (panel ⑤ only).

Static script: simulates the “all techniques combined” device from the former
6-panel comparison and saves one figure (H_drop vs wavelength + metrics).

Also evaluates WDM-style device keys for two interleaved 4-carrier wavelength
sets on the *same* PUF (same tech / same physics as ``simulate``): NRZ
challenge → frequency-domain H_drop(λ) → fingerprint bits → SHA-256, plus
fingerprint Hamming distance (as in ``puf_no_ber.py``).

Figures (white background, axis style aligned with ``puf_with_defects``):
``one_puf_two_chiplet.png`` (spectrum + metrics) and
``one_puf_two_chiplet_wdm_on_spectrum.png`` (drop response + chip A/B WDM carriers).

Run: python one_puf_two_chiplet.py
"""

import hashlib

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

PUF_PLOT_LINE_PRIMARY = "#2980b9"
PUF_PLOT_CH_COLORS = ["#e67e00", "#27ae60", "#8e44ad", "#c0392b"]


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


def _style_white_spectrum_axes(ax, *, xlabel, ylabel, title, xlim, ylim=(-35.0, 3.0)):
    ax.set_facecolor("white")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=10, fontweight="bold", color="black")
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="k", lw=0.5, ls="--", alpha=0.3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def plot_combined_panel(save_path="one_puf_two_chiplet.png"):
    """Panel ⑤ spectrum + metric callouts."""
    title = "⑤ All combined κ×3 (maximum PUF entropy)"
    color = PUF_PLOT_LINE_PRIMARY

    print(f"Simulating: {title}...", flush=True)
    hd_db, _, _, _, _ = simulate(TECH_COMBINED)
    peak, floor, _, n_feats, local_er = compute_metrics(hd_db)

    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5))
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

    fig, ax = plt.subplots(1, 1, figsize=(9.0, 5.2))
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
    (a) Drop port H_drop(λ) with both carrier combs marked
    (b) Chip A challenge bit streams (first 2 channels)
    (c) Chip B challenge bit streams (first 2 channels)
    (d) Chip A time-domain drop response (channels 1 & 2)
    (e) Chip B time-domain drop response (channels 1 & 2)
    (f) Fingerprint bit-pattern heatmap — Chip A vs B
    (g) Hamming distance bar (A vs B) + ideal 50 % line
    (h) Hamming distance vs swept parameter (carrier spacing or kappa_mult)
    """
    import matplotlib.gridspec as gridspec

    if tech is None:
        tech = TECH_COMBINED
    if seeds is None:
        seeds = [42, 137, 256, 999]

    n_ch = int(n_channels)
    print("Simulating PUF transfer function …", flush=True)
    hd_db, h_grid, _, _, _ = simulate(tech)

    # High-resolution spectrum for panel (a) plot only
    print("Computing high-res spectrum for panel (a) …", flush=True)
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

    # ── Parameter sweep (reuse precomputed h_grid for speed) ──────
    print(f"Running parameter sweep ({sweep_param}, {n_sweep} points) …", flush=True)
    if sweep_param == "spacing":
        sweep_vals = np.linspace(0.3, 5.0, n_sweep)
        sweep_label = "Carrier spacing Δλ (nm)"
        sweep_marker = channel_spacing_nm
    else:  # kappa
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

    # ── Figure layout ──────────────────────────────────────────────
    color_spec = PUF_PLOT_LINE_PRIMARY
    color_a = PUF_PLOT_CH_COLORS[0]
    color_b = PUF_PLOT_CH_COLORS[1]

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
        title="(a) Contra-DC drop port — one PUF, two interleaved WDM carrier grids",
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

    for ax_b, chip_label, chip_color, wl_arr, panel_letter in [
        (ax_bits_a, "Chip A", color_a, wl_a_nm, "b"),
        (ax_bits_b, "Chip B", color_b, wl_b_nm, "c"),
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
        ax_b.set_title(f"({panel_letter}) {chip_label} — challenge bit streams", fontsize=9, fontweight="bold")
        ax_b.legend(fontsize=7, loc="upper right", framealpha=0.9)
        ax_b.grid(True, alpha=0.20)
        ax_b.set_facecolor("white")

    # ── (d)/(e) Time-domain responses ─────────────────────────────
    n_sym_show = 14
    n_t = n_sym_show * sps
    t_ns = np.arange(n_t) / (bit_rate * sps) * 1e9

    for ax_r, chip_label, chip_color, resp_list, wl_arr, panel_letter in [
        (ax_resp_a, "Chip A", color_a, resp_a, wl_a_nm, "d"),
        (ax_resp_b, "Chip B", color_b, resp_b, wl_b_nm, "e"),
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
        ax_r.set_title(f"({panel_letter}) {chip_label} — drop port response waveforms", fontsize=9, fontweight="bold")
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
        f"(f) Fingerprint bit patterns — {n_ch}ch × {n_samples_per_ch}samples × {n_bits_quant}b = {total_bits} bits",
        fontsize=9, fontweight="bold",
    )
    boundary_step = n_samples_per_ch * n_bits_quant
    for b in range(1, n_ch):
        ax_fp.axvline(b * boundary_step - 0.5, color="white", lw=1.8)
        ax_fp.text(
            b * boundary_step - boundary_step // 2, -0.65,
            f"Ch{b}", ha="center", fontsize=7.5, color="0.4",
        )
    plt.colorbar(im, ax=ax_fp, fraction=0.018, pad=0.01, label="bit value")
    ax_fp.set_facecolor("white")

    # ── (g) Hamming distance bar ───────────────────────────────────
    bar_color = "#27ae60" if 40 <= hd_frac <= 60 else ("#e67e22" if 30 <= hd_frac <= 70 else "#c0392b")
    ax_hd.bar(
        ["A vs B"], [hd_frac],
        color=bar_color, alpha=0.82, edgecolor="0.25", width=0.45,
    )
    ax_hd.axhline(50, color="k", lw=1.2, ls="--", alpha=0.55, label="Ideal 50 %")
    ax_hd.fill_between([-0.5, 0.5], 45, 55, alpha=0.10, color="k")
    ax_hd.set_ylim(0, 72)
    ax_hd.set_ylabel("Hamming distance (%)", fontsize=8.5)
    ax_hd.set_title("(g) HD: Chip A vs B", fontsize=9, fontweight="bold")
    ax_hd.text(
        0, hd_frac + 2.5, f"{hd_frac:.1f}%\n{hd_bits}/{n_cmp} bits",
        ha="center", fontsize=9, fontweight="bold", color="0.15",
    )
    ax_hd.legend(fontsize=7.5, loc="upper right")
    ax_hd.grid(True, alpha=0.20, axis="y")
    ax_hd.set_facecolor("white")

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
    ax_sweep.set_title(f"(h) HD vs {sweep_label.split()[0]}", fontsize=9, fontweight="bold")
    ax_sweep.set_ylim(0, 72)
    ax_sweep.legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax_sweep.grid(True, alpha=0.20)
    ax_sweep.set_facecolor("white")

    # ── Title ──────────────────────────────────────────────────────
    fig.suptitle(
        "One PUF — Two Chiplets: Interleaved WDM Fingerprinting via Contra-DC Drop Port",
        fontsize=12.5, fontweight="bold", color="0.10",
    )

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved → {save_path}")
    return {
        "key_a": key_a, "key_b": key_b,
        "hd_bits": hd_bits, "n_cmp": n_cmp, "hd_frac": hd_frac,
        "sweep_vals": sweep_vals, "hd_sweep": hd_sweep,
    }


if __name__ == "__main__":
    plot_combined_panel()
    plot_drop_port_with_wdm_carriers()
    print()
    print("=" * 60)
    print("  Generating paper figure …")
    print("=" * 60)
    paper = plot_paper_figure()
    print()
    res = run_interleaved_wavelength_key_comparison()
    print(
        "Interleaved WDM keys (same PUF): "
        f"λ₀={res['wdm_lambda0_nm']} nm, Δλ={res['wdm_channel_spacing_nm']} nm, "
        f"N={res['wdm_n_channels']} ch / comb",
        flush=True,
    )
    print(f"  Chip A λ (nm): {np.array2string(res['wl_chip_a_nm'], precision=1)}", flush=True)
    print(f"  Chip B λ (nm): {np.array2string(res['wl_chip_b_nm'], precision=1)}", flush=True)
    print(f"  K_chip_A = {res['key_chip_a']}", flush=True)
    print(f"  K_chip_B = {res['key_chip_b']}", flush=True)
    hd = res["fingerprint_hamming_bits"]
    ntot = res["fingerprint_hamming_denominator"]
    frac = res["fingerprint_hamming_fraction"] * 100
    print(
        f"  Fingerprint Hamming distance (puf_no_ber style): {hd}/{ntot} bits ({frac:.1f}%)",
        flush=True,
    )
