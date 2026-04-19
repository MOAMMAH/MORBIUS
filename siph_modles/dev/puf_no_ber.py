"""
WDM Optical PUF — Fingerprint via Drop Port Response
=====================================================
Concept:
  A fixed challenge pattern is sent into a SiPh contra-DC PUF.
  The DROP PORT output waveform is the fingerprint — we do NOT
  compare it back to the input. The physical transfer function
  H_drop(λ) is unique per chip (due to fabrication variation),
  so the same challenge produces a different response on each chip.

Pipeline:
  1. Fixed challenge pattern  (same every authentication attempt)
  2. NRZ modulation on 4 WDM carriers
  3. Apply H_drop(λ) in frequency domain  (LTI convolution)
  4. Sample output waveform at high rate  (analog capture, not bit decisions)
  5. Quantize samples → binary string
  6. SHA-256 → K_device

Key insight:
  We care about the SHAPE of the response, not whether bits survived.
  The amplitude + group delay distortion per chip IS the fingerprint.

Implementation (aligned with jax_modle_puf.py):
  - jax.scipy.linalg.expm + jnp for the contra-DC transfer matrix
  - jax.vmap + jax.jit over wavelength for H_drop(λ) batches
  - jnp.fft for the frequency-domain PUF convolution
  - NumPy/SciPy unchanged for RNG, lfilter (NRZ), quantize, hash, plots

Requires: numpy scipy matplotlib jax jaxlib
"""

import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp

# Match numpy/scipy double precision for H_drop + FFT (avoids float32/complex64 warnings)
jax.config.update("jax_enable_x64", True)
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from jax.scipy.linalg import expm as jax_expm
from scipy.signal import lfilter

C_LIGHT = 3e8
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"


# ─────────────────────────────────────────────────────────────────
# 1.  Contra-DC drop port: complex H_drop(λ)  (JAX — same physics as before)
# ─────────────────────────────────────────────────────────────────

def H_drop_core(
    wl,
    n1_0,
    n2_0,
    ng1,
    ng2,
    wl0,
    kappa11,
    kappa12,
    kappa22,
    loss_dBcm,
    Lambda,
    L,
    ka1,
    ka2,
):
    """Drop-port complex amplitude at one wavelength (JAX)."""
    alpha = loss_dBcm * 100.0 / (20.0 * jnp.log10(jnp.e))
    n1 = n1_0 - (ng1 - n1_0) / wl0 * (wl - wl0)
    n2 = n2_0 - (ng2 - n2_0) / wl0 * (wl - wl0)
    b1 = 2 * jnp.pi * n1 / wl - 1j * alpha
    b2 = 2 * jnp.pi * n2 / wl - 1j * alpha
    pL = jnp.pi / Lambda
    d1 = b1 - pL
    d2 = b2 - pL
    r1 = jnp.real(b1)
    r2 = jnp.real(b2)
    p11 = jnp.exp(2j * r1 * L)
    p22 = jnp.exp(2j * r2 * L)
    p12 = jnp.exp(1j * (r1 + r2) * L)
    S1 = jnp.diag(jnp.array([1j * d1, 1j * d2, -1j * d1, -1j * d2]))
    S2 = jnp.array(
        [
            [-1j * d1, 0, -1j * kappa11 * p11, -1j * kappa12 * p12],
            [0, -1j * d2, -1j * kappa12 * p12, -1j * kappa22 * p22],
            [
                1j * kappa11 * jnp.conj(p11),
                1j * kappa12 * jnp.conj(p12),
                1j * d1,
                0,
            ],
            [
                1j * kappa12 * jnp.conj(p12),
                1j * kappa22 * jnp.conj(p22),
                0,
                1j * d2,
            ],
        ],
        dtype=jnp.complex128,
    )
    C = jax_expm(S1 * L) @ jax_expm(S2 * L)
    P = ka1**2 + ka2**2
    Ei = jnp.array([ka1, ka2], dtype=jnp.complex128)
    Ef = jnp.linalg.solve(C[0:2, 0:2], Ei)
    Eb = C[2:4, 0:2] @ Ef
    Td = jnp.clip(
        (jnp.abs(Eb[0]) ** 2 + jnp.abs(Eb[1]) ** 2) / P, 0.0, 1.0
    )
    return jnp.sqrt(Td) * jnp.exp(1j * jnp.angle(Eb[0] + Eb[1]))


# vmap over wavelength; physical parameters broadcast (same as jax_modle_puf)
_none_axes = (None,) * 13  # n1_0 … ka2 (13 scalars after wl)
_H_drop_batch = jax.jit(
    jax.vmap(H_drop_core, in_axes=(0,) + _none_axes)
)


def _h_drop_batch_kw(wl_j, kw):
    """Apply vmapped H_drop to wavelength array `wl_j` using merged PUF keyword args."""
    return _H_drop_batch(
        wl_j,
        kw["n1_0"],
        kw["n2_0"],
        kw["ng1"],
        kw["ng2"],
        kw["wl0"],
        kw["kappa11"],
        kw["kappa12"],
        kw["kappa22"],
        kw["loss_dBcm"],
        kw["Lambda"],
        kw["L"],
        kw["ka1"],
        kw["ka2"],
    )


def H_drop_array(wl_arr, **kw):
    """Vectorised H_drop(λ) over `wl_arr` (any array-like, metres)."""
    wl_j = jnp.asarray(wl_arr, dtype=jnp.float64)
    return np.asarray(_h_drop_batch_kw(wl_j, kw))


def H_drop(wl, **kw):
    """Scalar H_drop at one wavelength (m); numpy complex for callers that need a Python scalar."""
    return complex(H_drop_array(np.array([wl], dtype=float), **kw)[0])


# ─────────────────────────────────────────────────────────────────
# 2.  Challenge pattern and NRZ waveform
# ─────────────────────────────────────────────────────────────────

def make_challenge(n_bits, seed):
    """
    Fixed deterministic challenge — same every run.
    Different seeds give different patterns per channel.
    """
    return np.random.default_rng(seed).integers(0, 2, n_bits).astype(float)


def nrz(bits, sps):
    """NRZ with raised-cosine pulse shaping."""
    raw  = np.repeat(bits * 2 - 1, sps).astype(float)
    span = 6; beta = 0.3
    t    = np.arange(-span*sps//2, span*sps//2 + 1) / sps
    den  = 1 - (2*beta*t)**2; den[np.abs(den) < 1e-6] = 1e-6
    rc   = np.sinc(t) * np.cos(np.pi*beta*t) / den; rc /= rc.sum()
    return lfilter(rc, [1.0], raw)


# ─────────────────────────────────────────────────────────────────
# 3.  Apply PUF in frequency domain (LTI convolution)
# ─────────────────────────────────────────────────────────────────

def apply_puf(baseband_wfm, wl_carrier, bit_rate, sps, puf_kw):
    """
    Convolve baseband signal with H_drop(λ) via FFT (JAX FFT + vmapped H_drop).

    Maps each frequency bin to its optical wavelength:
        wl_i = c / (c/wl_carrier + f_bb_i)

    Returns the distorted output waveform — this is the PUF response (numpy float64).
    """
    N = len(baseband_wfm)
    FS = bit_rate * sps
    f_bb = np.fft.fftfreq(N, d=1.0 / FS)
    wl_optical = jnp.asarray(C_LIGHT / (C_LIGHT / wl_carrier + f_bb))
    H = _h_drop_batch_kw(wl_optical, puf_kw)
    Xf = jnp.fft.fft(jnp.asarray(baseband_wfm, dtype=jnp.float64))
    yf = Xf * H
    return np.asarray(jnp.real(jnp.fft.ifft(yf)))


# ─────────────────────────────────────────────────────────────────
# 4.  Fingerprint extraction
# ─────────────────────────────────────────────────────────────────

def extract_fingerprint(response_wfm, n_samples):
    """
    Sample the analog response waveform at n_samples uniformly spaced points.
    These are RAW ANALOG samples — not bit decisions.
    Returns the sample array.
    """
    idx = np.linspace(0, len(response_wfm)-1, n_samples, dtype=int)
    return response_wfm[idx]


def quantize(samples, n_bits_quant=4):
    """
    Quantize analog samples to n_bits_quant bits per sample.
    Maps the full amplitude range to [0, 2^n - 1].
    Returns a binary string (flat bit array).
    """
    lo, hi = samples.min(), samples.max()
    if hi == lo:
        hi = lo + 1e-9
    normalized = (samples - lo) / (hi - lo)
    levels     = int(2**n_bits_quant)
    quantized  = np.clip(np.floor(normalized * levels), 0, levels-1).astype(int)
    # Unpack to bits
    bits = np.unpackbits(
        quantized.astype(np.uint8).reshape(-1, 1), axis=1
    )[:, -n_bits_quant:]
    return bits.flatten()


def make_key(all_channel_responses, n_samples_per_ch=128, n_bits_quant=4):
    """
    Build K_device from all channel response waveforms.

    Steps:
      1. Sample each channel response (analog, not bit decisions)
      2. Quantize to n_bits_quant bits per sample
      3. Concatenate all channel fingerprint bits
      4. SHA-256

    Returns (key_hex, fingerprint_bits)
    """
    fingerprint_parts = []
    for wfm in all_channel_responses:
        samples = extract_fingerprint(wfm, n_samples_per_ch)
        bits    = quantize(samples, n_bits_quant)
        fingerprint_parts.append(bits)

    fingerprint = np.concatenate(fingerprint_parts)

    # Pack to bytes and hash
    n_bytes  = len(fingerprint) // 8
    fp_bytes = np.packbits(fingerprint[:n_bytes*8]).tobytes()
    key_hex  = hashlib.sha256(fp_bytes).hexdigest()

    return key_hex, fingerprint


def hamming_distance(bits_a, bits_b):
    n = min(len(bits_a), len(bits_b))
    return int(np.sum(bits_a[:n] != bits_b[:n])), n


# ─────────────────────────────────────────────────────────────────
# 5.  Main simulation
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Parameters ────────────────────────────────────────────────
    BIT_RATE = 25e9     # 25 Gbps
    SPS      = 32       # samples per symbol (oversampling for analog capture)
    N_BITS   = 128      # challenge length per channel

    # 4 carriers placed at distinct drop-port features
    WDM = np.array([1514e-9, 1518e-9, 1521e-9, 1530e-9])
    CH_LABELS = [
        "λ1=1514nm\n(left sidelobe)",
        "λ2=1518nm\n(left -3dB edge)",
        "λ3=1521nm\n(peak λ_D)",
        "λ4=1530nm\n(right sidelobe)",
    ]
    SEEDS = [42, 137, 256, 999]   # one seed per channel

    # Fingerprint extraction params
    N_SAMPLES_PER_CH = 128   # analog samples captured per channel
    N_BITS_QUANT     = 4     # ADC resolution per sample
    # Total fingerprint bits = 4 ch × 128 samples × 4 bits = 2048 bits → SHA-256

    # ── Chip models (fabrication variation = Δneff) ───────────────
    PUF_COMMON = dict(ng1=3.65, ng2=3.55, wl0=1.521e-6,
                      kappa11=5000., kappa12=16300., kappa22=6200.,
                      loss_dBcm=5.0, Lambda=300e-9, L=210e-6,
                      ka1=0.99, ka2=0.14)

    CHIPS = {
        "Chip A\n(nominal)":   dict(n1_0=2.5800, n2_0=2.4900),
        "Chip B\n(Δw=+1nm)":  dict(n1_0=2.5830, n2_0=2.4930),
        "Chip C\n(Δw=-1nm)":  dict(n1_0=2.5770, n2_0=2.4870),
        "Chip D\n(Δw=+2nm)":  dict(n1_0=2.5860, n2_0=2.4960),
    }

    # ── Generate challenge patterns (fixed, same for all chips) ───
    challenges = [make_challenge(N_BITS, s) for s in SEEDS]
    waveforms  = [nrz(c, SPS) for c in challenges]

    # ── Run each chip ──────────────────────────────────────────────
    print("="*60)
    print("  WDM Optical PUF — Drop Port Fingerprint")
    print("="*60)
    print(f"  Challenge: {N_BITS} bits × {len(WDM)} channels (fixed)")
    print(f"  Capture:   {N_SAMPLES_PER_CH} analog samples × {N_BITS_QUANT}-bit ADC")
    print(f"  Fingerprint: {len(WDM)*N_SAMPLES_PER_CH*N_BITS_QUANT} bits → SHA-256")
    print()

    keys         = {}
    fingerprints = {}
    responses    = {}

    for chip_name, chip_neff in CHIPS.items():
        puf_kw = {**PUF_COMMON, **chip_neff}
        chip_responses = []

        for ch_idx, wl_c in enumerate(WDM):
            resp = apply_puf(waveforms[ch_idx], wl_c, BIT_RATE, SPS, puf_kw)
            chip_responses.append(resp)

        key, fp = make_key(chip_responses, N_SAMPLES_PER_CH, N_BITS_QUANT)
        keys[chip_name]         = key
        fingerprints[chip_name] = fp
        responses[chip_name]    = chip_responses

        label = chip_name.replace('\n', ' ')
        print(f"  {label}")
        print(f"    K_device = {key[:32]}...{key[-8:]}")
        print()

    # ── Inter-chip Hamming distances ───────────────────────────────
    print("  Inter-chip fingerprint Hamming distances:")
    chip_names = list(keys.keys())
    fp_len = len(fingerprints[chip_names[0]])
    for i in range(len(chip_names)):
        for j in range(i+1, len(chip_names)):
            hd, n = hamming_distance(fingerprints[chip_names[i]],
                                     fingerprints[chip_names[j]])
            label_i = chip_names[i].replace('\n',' ')
            label_j = chip_names[j].replace('\n',' ')
            print(f"    {label_i} vs {label_j}: "
                  f"HD={hd}/{n} bits ({hd/n*100:.1f}%)")
    print()

    # ─────────────────────────────────────────────────────────────
    # 6.  Plots
    # ─────────────────────────────────────────────────────────────

    fig = plt.figure(figsize=(17, 13))
    gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.38)
    fig.suptitle(
        "WDM Optical PUF — Drop Port Fingerprint Extraction\n"
        "Challenge → H_drop(λ) → analog response capture → SHA-256 key",
        fontsize=13, fontweight="bold"
    )

    CH_COLORS = ['#e67e00', '#27ae60', '#8e44ad', '#c0392b']
    CHIP_COLORS = ['#2980b9', '#e74c3c', '#27ae60', '#f39c12']
    CHIP_LS     = ['-', '--', '-.', ':']

    # ── Row 0: Drop port H_drop(λ) for all chips + carrier markers ──
    ax_tf = fig.add_subplot(gs[0, :])
    wl_nm = np.linspace(1490, 1555, 5000)

    for (chip_name, chip_neff), col, ls in zip(CHIPS.items(), CHIP_COLORS, CHIP_LS):
        puf_kw = {**PUF_COMMON, **chip_neff}
        Hd = H_drop_array(wl_nm*1e-9, **puf_kw)
        Hd_dB = 10*np.log10(np.clip(np.abs(Hd)**2, 1e-8, 1.0))
        ax_tf.plot(wl_nm, Hd_dB, color=col, lw=1.8, ls=ls,
                   label=chip_name.replace('\n',' '), alpha=0.85)

    for i, (wl_c, ch_label) in enumerate(zip(WDM, CH_LABELS)):
        ax_tf.axvline(wl_c*1e9, color=CH_COLORS[i], lw=1.5, ls=':',
                      label=f"Ch{i+1}: {wl_c*1e9:.0f}nm")

    ax_tf.axhline(0, color='k', lw=0.5, ls='--', alpha=0.3)
    ax_tf.set_xlabel("Wavelength (nm)", fontsize=10)
    ax_tf.set_ylabel("H_drop (dB)", fontsize=10)
    ax_tf.set_title("Drop Port Transfer Function — 4 chips with different fabrication neff",
                    fontsize=10)
    ax_tf.set_ylim(-30, 2)
    ax_tf.set_xlim(1490, 1555)
    ax_tf.legend(fontsize=8, ncol=4, loc='lower right')
    ax_tf.grid(True, alpha=0.3)

    # ── Row 1: Response waveforms for Ch3 (peak) — all chips overlay ──
    ax_resp = fig.add_subplot(gs[1, 0:2])
    ch_show  = 2   # λ3 at peak — most distortion variation between chips
    filter_delay = 6 * SPS // 2
    n_show = N_BITS * SPS
    t_ns = np.arange(n_show) / (BIT_RATE * SPS) * 1e9

    # Show input challenge (normalised)
    wfm_in = waveforms[ch_show][:n_show]
    ax_resp.plot(t_ns, wfm_in / np.max(np.abs(wfm_in)+1e-9),
                 color='gray', lw=1.0, alpha=0.4, label="Challenge (TX)")

    for (chip_name, _), col, ls in zip(CHIPS.items(), CHIP_COLORS, CHIP_LS):
        resp = responses[chip_name][ch_show][:n_show]
        norm = np.max(np.abs(resp) + 1e-9)
        ax_resp.plot(t_ns, resp/norm, color=col, lw=1.2, ls=ls, alpha=0.85,
                     label=chip_name.replace('\n',' '))

    ax_resp.set_xlabel("Time (ns)", fontsize=9)
    ax_resp.set_ylabel("Normalised amplitude", fontsize=9)
    ax_resp.set_title(f"Ch3 drop port response — all chips\n"
                      f"λ={WDM[2]*1e9:.0f}nm (passband peak)",
                      fontsize=9)
    ax_resp.legend(fontsize=7, loc='upper right')
    ax_resp.set_xlim(t_ns[0], t_ns[min(15*SPS, n_show-1)])
    ax_resp.grid(True, alpha=0.25)

    # ── Row 1: Response waveforms for Ch1 (sidelobe) ──────────────
    ax_sl = fig.add_subplot(gs[1, 2:])
    ch_show2 = 0   # λ1 sidelobe — amplitude-limited
    wfm_in2  = waveforms[ch_show2][:n_show]
    ax_sl.plot(t_ns, wfm_in2/np.max(np.abs(wfm_in2)+1e-9),
               color='gray', lw=1.0, alpha=0.4, label="Challenge (TX)")

    for (chip_name, _), col, ls in zip(CHIPS.items(), CHIP_COLORS, CHIP_LS):
        resp = responses[chip_name][ch_show2][:n_show]
        norm = np.max(np.abs(resp) + 1e-9)
        ax_sl.plot(t_ns, resp/norm, color=col, lw=1.2, ls=ls, alpha=0.85,
                   label=chip_name.replace('\n',' '))

    ax_sl.set_xlabel("Time (ns)", fontsize=9)
    ax_sl.set_ylabel("Normalised amplitude", fontsize=9)
    ax_sl.set_title(f"Ch1 drop port response — all chips\n"
                    f"λ={WDM[0]*1e9:.0f}nm (left sidelobe)",
                    fontsize=9)
    ax_sl.legend(fontsize=7, loc='upper right')
    ax_sl.set_xlim(t_ns[0], t_ns[min(15*SPS, n_show-1)])
    ax_sl.grid(True, alpha=0.25)

    # ── Row 2: Fingerprint bit patterns (visual) ───────────────────
    ax_fp = fig.add_subplot(gs[2, 0:2])
    fp_matrix = np.array([fingerprints[c] for c in chip_names])
    im = ax_fp.imshow(fp_matrix, aspect='auto', cmap='RdYlGn',
                      interpolation='nearest', vmin=0, vmax=1)
    ax_fp.set_yticks(range(len(chip_names)))
    ax_fp.set_yticklabels([c.replace('\n',' ') for c in chip_names], fontsize=8)
    ax_fp.set_xlabel("Fingerprint bit index", fontsize=9)
    ax_fp.set_title(f"Fingerprint bit patterns\n"
                    f"({len(WDM)}ch × {N_SAMPLES_PER_CH}samples × {N_BITS_QUANT}bits = "
                    f"{len(WDM)*N_SAMPLES_PER_CH*N_BITS_QUANT} bits total)",
                    fontsize=9)
    # Channel boundaries
    boundary_step = N_SAMPLES_PER_CH * N_BITS_QUANT
    for b in range(1, len(WDM)):
        ax_fp.axvline(b*boundary_step - 0.5, color='white', lw=1.5)
        ax_fp.text(b*boundary_step - boundary_step//2, -0.7,
                   f"Ch{b}", ha='center', fontsize=7, color='gray')
    plt.colorbar(im, ax=ax_fp, fraction=0.02, label='bit value')

    # ── Row 2: Hamming distance bar chart ─────────────────────────
    ax_hd = fig.add_subplot(gs[2, 2:])
    pairs  = []
    hd_vals = []
    for i in range(len(chip_names)):
        for j in range(i+1, len(chip_names)):
            hd, n = hamming_distance(fingerprints[chip_names[i]],
                                     fingerprints[chip_names[j]])
            li = chip_names[i].replace('\n',' ')
            lj = chip_names[j].replace('\n',' ')
            pairs.append(f"{li}\nvs\n{lj}")
            hd_vals.append(hd/n*100)

    bars = ax_hd.bar(range(len(pairs)), hd_vals,
                     color=['#3498db','#e74c3c','#2ecc71',
                            '#9b59b6','#f39c12','#1abc9c'],
                     alpha=0.85, edgecolor='white')
    ax_hd.axhline(50, color='k', lw=1.2, ls='--', alpha=0.5,
                  label='Ideal 50%')
    ax_hd.set_xticks(range(len(pairs)))
    ax_hd.set_xticklabels(pairs, fontsize=7)
    ax_hd.set_ylabel("Hamming distance (%)", fontsize=9)
    ax_hd.set_title("Inter-chip fingerprint distance\n(target ≈ 50% for good PUF)",
                    fontsize=9)
    ax_hd.set_ylim(0, 70)
    ax_hd.legend(fontsize=8)
    ax_hd.grid(True, alpha=0.25, axis='y')
    for bar, val in zip(bars, hd_vals):
        ax_hd.text(bar.get_x() + bar.get_width()/2, val + 0.5,
                   f"{val:.1f}%", ha='center', fontsize=8, fontweight='bold')

    out_png = "wdm_puf_drop_port_jax.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved -> {out_png}")