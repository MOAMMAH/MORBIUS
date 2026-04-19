"""
WDM Optical PUF — Key Extraction via Drop Port Response
========================================================
System:
  4 WDM carriers, each modulated with a unique fixed challenge pattern,
  passed through a SiPh contra-DC PUF (drop port).
  The distorted output streams are thresholded and hashed to form K_device.

Pipeline:
  1. Fixed challenge patterns (per-channel bit sequences)
  2. NRZ modulation + raised-cosine filtering
  3. FFT → apply H_drop(f) around each carrier → IFFT
  4. Threshold bit decisions from distorted output
  5. Concatenate → SHA-256 → K_device

PUF variation:
  Fabrication variation modelled as delta_neff per chip.
  Shows that different chips produce different K_device from the same challenge.

Requires: numpy scipy matplotlib
"""

import hashlib
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.signal import lfilter, firwin

# Repo root `outputs/` (this file: …/siph_modles/dev/pattern_puf.py)
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"

# ─────────────────────────────────────────────────────────────────
# 1.  Contra-DC drop port transfer function H_drop(λ)
# ─────────────────────────────────────────────────────────────────

def get_H_drop_complex(
    wl,
    n1_0=2.580, n2_0=2.490, ng1=3.65, ng2=3.55, wl0=1.521e-6,
    kappa11=5000., kappa12=16300., kappa22=6200.,
    loss_dBcm=5.0, Lambda=300e-9, L=210e-6,
    ka1=0.99, ka2=0.14,
):
    """
    Complex amplitude transfer function H_drop(λ).
    Returns complex number: |H|=sqrt(power), angle=phase.
    """
    alpha = loss_dBcm * 100 / (20 * np.log10(np.e))
    n1 = n1_0 - (ng1-n1_0)/wl0*(wl-wl0)
    n2 = n2_0 - (ng2-n2_0)/wl0*(wl-wl0)
    beta1 = 2*np.pi*n1/wl - 1j*alpha
    beta2 = 2*np.pi*n2/wl - 1j*alpha
    pL = np.pi/Lambda
    db1 = beta1-pL; db2 = beta2-pL
    b1r = np.real(beta1); b2r = np.real(beta2)
    p11 = np.exp(2j*b1r*L); p22 = np.exp(2j*b2r*L)
    p12 = np.exp(1j*(b1r+b2r)*L)
    S1 = np.diag([1j*db1, 1j*db2, -1j*db1, -1j*db2])
    S2 = np.array([
        [-1j*db1, 0, -1j*kappa11*p11, -1j*kappa12*p12],
        [0, -1j*db2, -1j*kappa12*p12, -1j*kappa22*p22],
        [1j*kappa11*np.conj(p11), 1j*kappa12*np.conj(p12), 1j*db1, 0],
        [1j*kappa12*np.conj(p12), 1j*kappa22*np.conj(p22), 0, 1j*db2],
    ], dtype=complex)
    C = expm(S1*L) @ expm(S2*L)
    P_in = ka1**2 + ka2**2
    Ein  = np.array([ka1, ka2], dtype=complex)
    Ef   = np.linalg.solve(C[0:2, 0:2], Ein)
    Eb   = C[2:4, 0:2] @ Ef
    Td   = np.clip((abs(Eb[0])**2 + abs(Eb[1])**2) / P_in, 0, 1)
    # Complex transfer: magnitude from power, phase from dominant mode
    return np.sqrt(Td) * np.exp(1j * np.angle(Eb[0] + Eb[1]))


def build_H_drop_array(wl_array, **kwargs):
    """Vectorised: compute H_drop for an array of wavelengths."""
    return np.array([get_H_drop_complex(wl, **kwargs) for wl in wl_array])


# ─────────────────────────────────────────────────────────────────
# 2.  Challenge pattern & NRZ modulation
# ─────────────────────────────────────────────────────────────────

def make_challenge_pattern(n_bits, seed):
    """
    Fixed deterministic challenge pattern (not PRBS — reproducible by design).
    Uses a seeded random binary sequence. Same seed → same pattern every time.
    In a real system this would be a published standard pattern.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=n_bits).astype(float)


def nrz_signal(bits, sps=16):
    """
    NRZ waveform with raised-cosine pulse shaping.
    bits : {0,1} array
    sps  : samples per symbol
    Returns filtered waveform.
    """
    # {0,1} → {-1, +1}
    raw = np.repeat(bits * 2 - 1, sps).astype(float)
    # Raised-cosine FIR filter (roll-off β=0.3, 6-symbol span)
    span = 6; beta = 0.3
    t = np.arange(-span*sps//2, span*sps//2 + 1) / sps
    denom = 1 - (2*beta*t)**2
    denom[np.abs(denom) < 1e-6] = 1e-6
    rc = np.sinc(t) * np.cos(np.pi*beta*t) / denom
    rc /= rc.sum()
    return lfilter(rc, [1.0], raw)


# ─────────────────────────────────────────────────────────────────
# 3.  Frequency-domain channel filtering
# ─────────────────────────────────────────────────────────────────

def apply_puf_channel(baseband_wfm, wl_carrier, bit_rate, sps,
                      puf_kwargs=None):
    """
    Apply H_drop(λ) to a baseband NRZ signal modulated at wl_carrier.

    Method (LTI frequency-domain convolution):
      1. FFT of baseband waveform → frequency bins f_bb
      2. Map each bin to optical wavelength:  wl = c / (c/wl_carrier + f_bb)
      3. Evaluate H_drop(wl) at each bin
      4. Multiply spectrum × H_drop
      5. IFFT → distorted baseband signal

    This is exact for a linear, time-invariant photonic device.
    """
    if puf_kwargs is None:
        puf_kwargs = {}

    N  = len(baseband_wfm)
    FS = bit_rate * sps
    C_LIGHT = 3e8

    # Baseband frequency axis
    f_bb = np.fft.fftfreq(N, d=1.0/FS)          # Hz, centred at 0

    # Optical frequency for each bin
    f_carrier  = C_LIGHT / wl_carrier
    f_optical  = f_carrier + f_bb                # Hz
    wl_optical = C_LIGHT / f_optical             # m

    # H_drop at each optical frequency bin
    H_arr = build_H_drop_array(wl_optical, **puf_kwargs)

    # Apply in frequency domain
    X_f   = np.fft.fft(baseband_wfm)
    Y_f   = X_f * H_arr
    y_t   = np.real(np.fft.ifft(Y_f))

    return y_t, H_arr, f_bb


# ─────────────────────────────────────────────────────────────────
# 4.  Bit decision and key extraction
# ─────────────────────────────────────────────────────────────────

def sample_bits(wfm, sps, n_bits, delay=0):
    """
    Sample the waveform at symbol centres to make bit decisions.
    Returns recovered {0,1} bits.
    """
    # Symbol centre samples: delay + sps//2, delay + 3*sps//2, ...
    centres = delay + sps//2 + np.arange(n_bits) * sps
    centres = np.clip(centres, 0, len(wfm)-1)
    samples = wfm[centres]
    # Threshold at 0 (midpoint of {-1,+1} NRZ)
    return (samples > 0).astype(int)


def extract_key(bit_streams):
    """
    Concatenate bit streams from all channels and hash to 256-bit key.
    bit_streams : list of 1D int arrays (one per channel)
    Returns hex string key.
    """
    # Concatenate all channel bits into one byte array
    all_bits = np.concatenate(bit_streams)
    # Pack bits into bytes
    n_bytes  = len(all_bits) // 8
    all_bits = all_bits[:n_bytes*8]
    byte_arr = np.packbits(all_bits).tobytes()
    # SHA-256
    return hashlib.sha256(byte_arr).hexdigest()


def bit_error_rate(tx_bits, rx_bits):
    n = min(len(tx_bits), len(rx_bits))
    return np.mean(tx_bits[:n] != rx_bits[:n])


def plot_bit_patterns(patterns, titles=None, figsize=None, save_path=None):
    """
    Plot one or more binary bit patterns vs bit index (0/1 only — no waveforms).

    Parameters
    ----------
    patterns : sequence of 1D array-like, or a single 1D array
        Bits as {0,1} ints/floats per symbol.
    titles : list of str, optional
        Subplot title for each pattern (defaults to "Pattern 1", ...).
    figsize : (w, h) inches, optional
        If None, height scales with the number of patterns.
    save_path : str, optional
        If set, save figure to this path (dpi=150, bbox_inches='tight').

    Returns
    -------
    matplotlib.figure.Figure
    """
    if isinstance(patterns, np.ndarray) and patterns.ndim == 1:
        seq = [patterns]
    else:
        seq = [np.asarray(p, dtype=float).ravel() for p in patterns]

    n = len(seq)
    if titles is None:
        titles = [f"Pattern {i + 1}" for i in range(n)]
    else:
        titles = list(titles)
        if len(titles) < n:
            titles.extend(f"Pattern {i + 1}" for i in range(len(titles), n))

    if figsize is None:
        figsize = (14, max(2.8, 2.0 * n))

    fig, axes = plt.subplots(n, 1, figsize=figsize, sharex=False, squeeze=False)
    axes = axes.ravel()

    for ax, bits, title in zip(axes, seq, titles):
        b = (bits > 0.5).astype(float)
        x = np.arange(len(b))
        ax.fill_between(x, 0, b, step="mid", alpha=0.3, color="C0")
        ax.step(x, b, where="mid", color="C0", lw=1.2)
        ax.set_ylabel("Bit", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_yticks([0, 1])
        ax.set_ylim(-0.1, 1.1)
        ax.set_xlim(-0.5, len(b) - 0.5)
        ax.grid(True, axis="x", alpha=0.25)
    axes[-1].set_xlabel("Bit index", fontsize=10)

    fig.suptitle("Challenge bit patterns (per WDM channel)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ─────────────────────────────────────────────────────────────────
# 5.  Main simulation
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── System parameters ─────────────────────────────────────────
    BIT_RATE = 25e9          # 25 Gbps per channel
    SPS      = 32            # samples per symbol
    N_BITS   = 256           # challenge pattern length per channel
    C_LIGHT  = 3e8

    # 4 WDM carriers placed at distinct drop-port features
    # λ1: left sidelobe  (low amplitude, unique sidelobe shape)
    # λ2: left edge      (steep amplitude slope → sensitive to neff shift)
    # λ3: peak (λ_D)     (maximum amplitude, maximum group delay)
    # λ4: right sidelobe (different amplitude signature)
    WDM_CARRIERS = np.array([1514e-9, 1518e-9, 1521e-9, 1530e-9])
    CHANNEL_NAMES = [
        "λ1=1514nm (left sidelobe)",
        "λ2=1518nm (left edge -3dB)",
        "λ3=1521nm (peak λ_D)",
        "λ4=1530nm (right sidelobe)",
    ]

    # Different seeds → different challenge patterns per channel
    SEEDS = [42, 137, 256, 999]

    # ── Two "chips" with different fabrication variation ───────────
    # Nominal chip (reference)
    PUF_A = dict(n1_0=2.5800, n2_0=2.4900)   # nominal
    # Chip B: +1nm waveguide width → Δneff ≈ +0.003
    PUF_B = dict(n1_0=2.5830, n2_0=2.4930)
    # Chip C: -1nm width → Δneff ≈ -0.003
    PUF_C = dict(n1_0=2.5770, n2_0=2.4870)

    CHIPS = {"Chip A (nominal)": PUF_A,
             "Chip B (+1nm)":    PUF_B,
             "Chip C (-1nm)":    PUF_C}

    # Shared PUF params (everything except neff)
    PUF_COMMON = dict(ng1=3.65, ng2=3.55, wl0=1.521e-6,
                      kappa11=5000., kappa12=16300., kappa22=6200.,
                      loss_dBcm=5.0, Lambda=300e-9, L=210e-6,
                      ka1=0.99, ka2=0.14)

    print("=" * 62)
    print("  WDM Optical PUF — Drop Port Key Extraction")
    print("=" * 62)
    print(f"  Bit rate:   {BIT_RATE/1e9:.0f} Gbps × {len(WDM_CARRIERS)} channels")
    print(f"  Pattern:    {N_BITS} bits/channel  (fixed, seeded)")
    print(f"  Key length: SHA-256 (256 bit)")
    print()

    # ── Generate challenge patterns and waveforms ─────────────────
    challenges = []
    waveforms  = []
    for i, seed in enumerate(SEEDS):
        bits = make_challenge_pattern(N_BITS, seed)
        wfm  = nrz_signal(bits, SPS)
        challenges.append(bits)
        waveforms.append(wfm)

    bit_plot_path = OUTPUT_DIR / "pattern_puf_bit_patterns.png"
    fig_bits = plot_bit_patterns(
        challenges,
        titles=[f"Ch{i + 1}: {CHANNEL_NAMES[i]}" for i in range(len(challenges))],
        save_path=bit_plot_path,
    )
    plt.close(fig_bits)
    print(f"Bit pattern plot saved -> {bit_plot_path}")

    N_SAMPLES = len(waveforms[0])

    # ── Run each chip ──────────────────────────────────────────────
    all_keys    = {}
    all_outputs = {}
    all_BER     = {}

    for chip_name, chip_neff in CHIPS.items():
        puf_kwargs = {**PUF_COMMON, **chip_neff}
        recovered_bits = []
        output_wfms    = []
        bers           = []

        for ch_idx, wl_c in enumerate(WDM_CARRIERS):
            wfm_in = waveforms[ch_idx]

            # Apply drop port PUF transfer function
            wfm_out, H_arr, f_bb = apply_puf_channel(
                wfm_in, wl_c, BIT_RATE, SPS, puf_kwargs=puf_kwargs
            )

            # Bit decisions (with filter delay compensation: span*SPS//2)
            delay = 6 * SPS // 2
            rx_bits = sample_bits(wfm_out, SPS, N_BITS, delay=delay)
            tx_bits = challenges[ch_idx]
            ber = bit_error_rate(tx_bits, rx_bits)

            recovered_bits.append(rx_bits)
            output_wfms.append(wfm_out)
            bers.append(ber)

        # Extract key
        key = extract_key(recovered_bits)
        all_keys[chip_name]    = key
        all_outputs[chip_name] = output_wfms
        all_BER[chip_name]     = bers

        print(f"  {chip_name}")
        for ch_idx in range(len(WDM_CARRIERS)):
            print(f"    Ch{ch_idx+1}: BER={bers[ch_idx]:.3f}")
        print(f"    KEY: {key[:32]}...{key[-8:]}")
        print()

    # ── Key uniqueness check ───────────────────────────────────────
    print("Key uniqueness (Hamming distance between keys):")
    chip_names = list(all_keys.keys())
    for i in range(len(chip_names)):
        for j in range(i+1, len(chip_names)):
            k1 = int(all_keys[chip_names[i]], 16)
            k2 = int(all_keys[chip_names[j]], 16)
            hd = bin(k1 ^ k2).count('1')
            print(f"  {chip_names[i]} vs {chip_names[j]}: HD={hd}/256 bits ({hd/256*100:.1f}%)")
    print()

    # ─────────────────────────────────────────────────────────────
    # 6.  Plots
    # ─────────────────────────────────────────────────────────────

    fig = plt.figure(figsize=(16, 14))
    gs  = gridspec.GridSpec(4, 3, figure=fig,
                            hspace=0.55, wspace=0.35)
    fig.suptitle(
        "WDM Optical PUF — Drop Port Key Extraction\n"
        "4 channels × 25 Gbps, fixed challenge patterns, contra-DC H_drop(λ)",
        fontsize=13, fontweight="bold"
    )

    # ── Row 0: Drop port transfer function with carrier markers ───
    ax_tf = fig.add_subplot(gs[0, :])
    wl_nm = np.linspace(1490, 1555, 5000)
    Hd_c  = build_H_drop_array(wl_nm*1e-9, **{**PUF_COMMON, **PUF_A})
    Hd_dB_A = 10*np.log10(np.clip(np.abs(Hd_c)**2, 1e-8, 1.0))

    Hd_c_B  = build_H_drop_array(wl_nm*1e-9, **{**PUF_COMMON, **PUF_B})
    Hd_dB_B = 10*np.log10(np.clip(np.abs(Hd_c_B)**2, 1e-8, 1.0))

    ax_tf.plot(wl_nm, Hd_dB_A, 'b-',  lw=2,   label="Chip A (nominal)")
    ax_tf.plot(wl_nm, Hd_dB_B, 'r--', lw=1.5, label="Chip B (+1nm width)")
    ax_tf.axhline(0, color='k', lw=0.5, ls='--', alpha=0.3)

    colors_ch = ['#e67e00', '#27ae60', '#8e44ad', '#c0392b']
    for i, (wl_c, name) in enumerate(zip(WDM_CARRIERS, CHANNEL_NAMES)):
        idx = np.argmin(np.abs(wl_nm - wl_c*1e9))
        ax_tf.axvline(wl_c*1e9, color=colors_ch[i], lw=1.5, ls=':',
                      label=f"Ch{i+1}: {wl_c*1e9:.0f}nm")
        ax_tf.plot(wl_c*1e9, Hd_dB_A[idx], 'o',
                   color=colors_ch[i], ms=8, zorder=5)

    ax_tf.set_xlabel("Wavelength (nm)", fontsize=10)
    ax_tf.set_ylabel("H_drop (dB)", fontsize=10)
    ax_tf.set_title("Drop Port Transfer Function  |  Chip A vs Chip B  |  4 WDM carrier positions",
                    fontsize=10)
    ax_tf.set_ylim(-30, 2)
    ax_tf.set_xlim(1490, 1555)
    ax_tf.legend(fontsize=8, ncol=4, loc='lower right')
    ax_tf.grid(True, alpha=0.3)

    # ── Rows 1-3: Per-channel waveforms (input vs output) for Chip A ──
    chip_ref = "Chip A (nominal)"
    n_show   = N_BITS * SPS   # full waveform
    t_us     = np.arange(n_show) / (BIT_RATE * SPS) * 1e9  # ns

    for ch_idx in range(4):
        row = 1 + ch_idx // 2
        col = (ch_idx % 2) * 1
        ax  = fig.add_subplot(gs[row, col])

        wfm_in  = waveforms[ch_idx][:n_show]
        wfm_out = all_outputs[chip_ref][ch_idx][:n_show]

        # Normalise for display
        scale = max(np.max(np.abs(wfm_in)), 1e-9)
        ax.plot(t_us, wfm_in/scale,  color='gray',          lw=0.8,
                alpha=0.6, label="Input (TX)")
        ax.plot(t_us, wfm_out/max(np.max(np.abs(wfm_out)),1e-9),
                color=colors_ch[ch_idx], lw=1.2, label="Output (drop port)")
        ax.axhline(0, color='k', lw=0.5, ls='--', alpha=0.4)
        ax.set_title(f"Ch{ch_idx+1}: {WDM_CARRIERS[ch_idx]*1e9:.0f} nm  "
                     f"| BER={all_BER[chip_ref][ch_idx]:.3f}",
                     fontsize=9)
        ax.set_xlabel("Time (ns)", fontsize=8)
        ax.set_ylabel("Norm. amplitude", fontsize=8)
        ax.legend(fontsize=7, loc='upper right')
        ax.set_xlim(t_us[0], t_us[min(512, len(t_us)-1)])
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)

    # ── Row 3 col 2: Key comparison summary ───────────────────────
    ax_key = fig.add_subplot(gs[3, 2])
    ax_key.axis('off')

    summary = "KEY EXTRACTION SUMMARY\n" + "─"*32 + "\n\n"
    for chip_name, key in all_keys.items():
        summary += f"{chip_name}\n"
        summary += f"  {key[:24]}...\n\n"

    summary += "─"*32 + "\n"
    summary += "Hamming distances (256-bit keys):\n"
    chip_names = list(all_keys.keys())
    for i in range(len(chip_names)):
        for j in range(i+1, len(chip_names)):
            k1 = int(all_keys[chip_names[i]], 16)
            k2 = int(all_keys[chip_names[j]], 16)
            hd = bin(k1^k2).count('1')
            short_i = chip_names[i].split()[1]
            short_j = chip_names[j].split()[1]
            summary += f"  {short_i} vs {short_j}: {hd}/256 bits\n"

    ax_key.text(0.05, 0.95, summary, transform=ax_key.transAxes,
                fontsize=7.5, verticalalignment='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='#f0f4ff', alpha=0.8))

    # ── Row 1-2 col 2: Eye diagram for Ch3 (peak channel) ─────────
    ax_eye = fig.add_subplot(gs[1:3, 2])

    ch_eye   = 2   # λ3 at peak — most distorted
    wfm_eye  = all_outputs[chip_ref][ch_eye]
    scale_e  = max(np.max(np.abs(wfm_eye)), 1e-9)
    wfm_eye_n = wfm_eye / scale_e

    # Build eye diagram: overlay all symbol windows
    eye_len   = 2 * SPS          # 2 UI wide
    n_traces  = min(200, (len(wfm_eye_n) - eye_len) // SPS)
    t_eye     = np.linspace(-1, 1, eye_len) / BIT_RATE * 1e12   # ps

    delay_e = 6 * SPS // 2  # filter delay
    for tr in range(n_traces):
        start = delay_e + tr * SPS
        if start + eye_len > len(wfm_eye_n):
            break
        ax_eye.plot(t_eye, wfm_eye_n[start:start+eye_len],
                    color=colors_ch[ch_eye], lw=0.5, alpha=0.25)

    ax_eye.axhline(0,  color='k', lw=0.8, ls='--', alpha=0.5)
    ax_eye.set_xlabel("Time (ps)", fontsize=9)
    ax_eye.set_ylabel("Normalised amplitude", fontsize=9)
    ax_eye.set_title(f"Eye diagram — Ch3 (λ={WDM_CARRIERS[2]*1e9:.0f}nm, peak)\n"
                     f"Chip A  |  25 Gbps NRZ", fontsize=9)
    ax_eye.set_xlim(t_eye[0], t_eye[-1])
    ax_eye.grid(True, alpha=0.25)

    out_path = "wdm_puf_drop_port.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved -> {out_path}")