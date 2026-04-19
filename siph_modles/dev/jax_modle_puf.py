"""
WDM Optical PUF — SAX/JAX Version
===================================
Shows how the numpy-only simulation restructures when using SAX + JAX.

Key differences from the numpy version:
  1. H_drop lives inside a SAX model function returning an sdict
  2. Wavelength sweeps use jax.vmap instead of Python loops
  3. Multi-chip Monte Carlo uses jax.vmap over delta_neff
  4. Transfer matrix math uses jnp instead of np
  5. jax.jit compiles the hot path for speed

Physics and pipeline are IDENTICAL to the numpy version.

Requires: pip install sax jax jaxlib numpy scipy matplotlib
"""

import numpy as np
import hashlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm as jax_expm
from scipy.signal import lfilter
import sax

sax.set_port_naming_strategy("optical")

C_LIGHT = 3e8


# ─────────────────────────────────────────────────────────────────
# 1.  SAX model — contra-DC (drop port)
#
#     CHANGE from numpy version:
#       - Function signature matches SAX convention (keyword-only args)
#       - Math uses jnp instead of np
#       - Returns sax.reciprocal sdict instead of a scalar complex
#       - SAX handles the wavelength array automatically via vmap internally
# ─────────────────────────────────────────────────────────────────

def contra_dc(
    wl        = 1.521e-6,   # JAX traces over this when vmapped
    n1_0      = 2.580,
    n2_0      = 2.490,
    ng1       = 3.65,
    ng2       = 3.55,
    wl0       = 1.521e-6,
    kappa11   = 5000.,
    kappa12   = 16300.,
    kappa22   = 6200.,
    loss_dBcm = 5.0,
    Lambda    = 300e-9,
    L         = 210e-6,
    ka1       = 0.99,
    ka2       = 0.14,
):
    """
    SAX model for contra-DC.
    Returns sdict with ("in","through") and ("in","drop").

    DIFFERENCE from numpy version:
      Uses jnp throughout so JAX can:
        - jit-compile the function
        - vmap over wl (wavelength batching)
        - vmap over n1_0/n2_0 (chip variation batching)
        - grad through the physics (optional: for optimization)
    """
    # ── Same physics as numpy version, but jnp instead of np ──────
    alpha = loss_dBcm * 100.0 / (20.0 * jnp.log(10.0) / jnp.log(jnp.e))

    n1 = n1_0 - (ng1 - n1_0) / wl0 * (wl - wl0)
    n2 = n2_0 - (ng2 - n2_0) / wl0 * (wl - wl0)

    beta1 = 2 * jnp.pi * n1 / wl - 1j * alpha
    beta2 = 2 * jnp.pi * n2 / wl - 1j * alpha

    pL  = jnp.pi / Lambda
    db1 = beta1 - pL
    db2 = beta2 - pL

    b1r = jnp.real(beta1); b2r = jnp.real(beta2)
    p11 = jnp.exp(2j * b1r * L)
    p22 = jnp.exp(2j * b2r * L)
    p12 = jnp.exp(1j * (b1r + b2r) * L)

    S1 = jnp.diag(jnp.array([1j*db1, 1j*db2, -1j*db1, -1j*db2]))

    S2 = jnp.array([
        [-1j*db1,                    0,              -1j*kappa11*p11,       -1j*kappa12*p12     ],
        [ 0,                        -1j*db2,          -1j*kappa12*p12,       -1j*kappa22*p22    ],
        [ 1j*kappa11*jnp.conj(p11),  1j*kappa12*jnp.conj(p12),  1j*db1,    0                  ],
        [ 1j*kappa12*jnp.conj(p12),  1j*kappa22*jnp.conj(p22),  0,         1j*db2             ],
    ], dtype=complex)

    # jax_expm instead of scipy expm
    C = jax_expm(S1 * L) @ jax_expm(S2 * L)

    P_in = ka1**2 + ka2**2
    Ein  = jnp.array([ka1, ka2], dtype=complex)

    # jnp.linalg.solve instead of np.linalg.solve
    Ef = jnp.linalg.solve(C[0:2, 0:2], Ein)
    Eb = C[2:4, 0:2] @ Ef

    Tt = jnp.clip((jnp.abs(Ef[0])**2 + jnp.abs(Ef[1])**2) / P_in, 0, 1)
    Td = jnp.clip((jnp.abs(Eb[0])**2 + jnp.abs(Eb[1])**2) / P_in, 0, 1)

    S_thru = jnp.sqrt(Tt)
    S_drop = jnp.sqrt(Td) * jnp.exp(1j * jnp.angle(Eb[0] + Eb[1]))

    # ── DIFFERENCE: return SAX sdict instead of scalar ────────────
    return sax.reciprocal({
        ("in", "through"): S_thru,
        ("in", "drop"):    S_drop,
    })


# ─────────────────────────────────────────────────────────────────
# 2.  Wavelength sweep — vmap replaces the Python loop
#
#     CHANGE from numpy version:
#       numpy: H_arr = np.array([H_drop(wl) for wl in wl_optical])
#       JAX:   H_arr = jax.vmap(get_H_drop)(wl_optical)
# ─────────────────────────────────────────────────────────────────

def get_H_drop_scalar(wl, model_params):
    """Extract just the drop port complex amplitude at one wavelength."""
    sdict = contra_dc(wl=wl, **model_params)
    return sdict[("in", "drop")]

# vmap vectorises over the first argument (wl) automatically
get_H_drop_batch = jax.vmap(get_H_drop_scalar, in_axes=(0, None))

# jit compiles the vmapped function — runs fast on repeated calls
get_H_drop_fast  = jax.jit(get_H_drop_batch)


# ─────────────────────────────────────────────────────────────────
# 3.  Apply PUF — same FFT approach, jnp instead of np
#
#     CHANGE from numpy version:
#       np.fft.fft  → jnp.fft.fft
#       np.fft.ifft → jnp.fft.ifft
#       H_drop loop → get_H_drop_fast (vmapped)
# ─────────────────────────────────────────────────────────────────

def apply_puf_jax(baseband_wfm, wl_carrier, bit_rate, sps, model_params):
    """
    Apply H_drop(λ) in frequency domain using JAX FFT.

    DIFFERENCE:
      - H evaluated via vmapped JAX function (not a Python loop)
      - FFT via jnp (JIT-compilable, GPU-compatible)
    """
    N    = len(baseband_wfm)
    FS   = bit_rate * sps

    # Frequency axis (numpy — fftfreq not needed in jnp for indexing)
    f_bb       = np.fft.fftfreq(N, d=1.0/FS)
    wl_optical = jnp.array(C_LIGHT / (C_LIGHT/wl_carrier + f_bb))

    # ── DIFFERENCE: vmapped call instead of Python loop ───────────
    H_arr = get_H_drop_fast(wl_optical, model_params)

    # FFT convolution in JAX
    Xf = jnp.fft.fft(jnp.array(baseband_wfm))
    Yf = Xf * H_arr
    return jnp.real(jnp.fft.ifft(Yf))


# ─────────────────────────────────────────────────────────────────
# 4.  Multi-chip Monte Carlo — vmap over delta_neff
#
#     CHANGE from numpy version:
#       numpy: for chip in chips: simulate_chip(chip)  ← sequential
#       JAX:   jax.vmap(simulate_one_chip)(delta_neff) ← parallel
#
#     This is the BIGGEST win — 1000 chips run as fast as 1
# ─────────────────────────────────────────────────────────────────

def simulate_one_chip(delta_n, wl_carrier, baseband_wfm,
                      bit_rate, sps, base_params):
    """
    Simulate one chip with neff offset delta_n.
    Designed to be vmapped over delta_n.
    """
    params = {**base_params,
              "n1_0": base_params["n1_0"] + delta_n,
              "n2_0": base_params["n2_0"] + delta_n}
    return apply_puf_jax(baseband_wfm, wl_carrier, bit_rate, sps, params)

# To run 1000 chips: jax.vmap(simulate_one_chip, in_axes=(0,None,None,None,None,None))
# Then call with delta_neff = jnp.linspace(-0.01, 0.01, 1000)


# ─────────────────────────────────────────────────────────────────
# 5.  BONUS: grad — optimize carrier wavelengths
#
#     NEW capability vs numpy version:
#       JAX can differentiate through the ENTIRE pipeline
#       to find the 4 carrier wavelengths that maximize
#       inter-chip fingerprint distinctiveness
# ─────────────────────────────────────────────────────────────────

def fingerprint_distance(wl_carriers, params_A, params_B, waveform,
                         bit_rate, sps):
    """
    Compute L2 distance between fingerprints of two chips
    at given carrier wavelengths.
    JAX can take grad of this w.r.t. wl_carriers.
    """
    resp_A = jnp.stack([
        apply_puf_jax(waveform, wl, bit_rate, sps, params_A)
        for wl in wl_carriers
    ])
    resp_B = jnp.stack([
        apply_puf_jax(waveform, wl, bit_rate, sps, params_B)
        for wl in wl_carriers
    ])
    # Maximise distance between responses
    return -jnp.mean((resp_A - resp_B)**2)   # negative = maximise

# grad_fn = jax.grad(fingerprint_distance, argnums=0)
# Then gradient descent on wl_carriers to find optimal positions


# ─────────────────────────────────────────────────────────────────
# 6.  Everything below this line is IDENTICAL to numpy version
#     (challenge pattern, NRZ, fingerprint extraction, SHA-256)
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
    return np.array(wfm)[idx]

def quantize(samples, n_bits_quant=4):
    lo, hi = samples.min(), samples.max()
    if hi == lo: hi = lo + 1e-9
    norm     = (samples - lo) / (hi - lo)
    levels   = int(2**n_bits_quant)
    q        = np.clip(np.floor(norm * levels), 0, levels-1).astype(int)
    bits     = np.unpackbits(q.astype(np.uint8).reshape(-1,1), axis=1)[:, -n_bits_quant:]
    return bits.flatten()

def make_key(all_responses, n_samples=128, n_bits_quant=4):
    parts = [quantize(extract_fingerprint(r, n_samples), n_bits_quant)
             for r in all_responses]
    fp       = np.concatenate(parts)
    n_bytes  = len(fp) // 8
    fp_bytes = np.packbits(fp[:n_bytes*8]).tobytes()
    return hashlib.sha256(fp_bytes).hexdigest(), fp


# ─────────────────────────────────────────────────────────────────
# 7.  Main — show the structure difference clearly
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    BIT_RATE = 25e9; SPS = 32; N_BITS = 128
    WDM   = np.array([1514e-9, 1518e-9, 1521e-9, 1530e-9])
    SEEDS = [42, 137, 256, 999]

    BASE_PARAMS = dict(n1_0=2.580, n2_0=2.490, ng1=3.65, ng2=3.55,
                       wl0=1.521e-6, kappa11=5000., kappa12=16300.,
                       kappa22=6200., loss_dBcm=5.0, Lambda=300e-9,
                       L=210e-6, ka1=0.99, ka2=0.14)

    CHIPS = {
        "Chip A (nominal)": dict(n1_0=2.5800, n2_0=2.4900),
        "Chip B (+1nm)":    dict(n1_0=2.5830, n2_0=2.4930),
        "Chip C (-1nm)":    dict(n1_0=2.5770, n2_0=2.4870),
        "Chip D (+2nm)":    dict(n1_0=2.5860, n2_0=2.4960),
    }

    challenges = [make_challenge(N_BITS, s) for s in SEEDS]
    waveforms  = [nrz(c, SPS) for c in challenges]

    print("=" * 60)
    print("  WDM Optical PUF — SAX/JAX version")
    print("=" * 60)
    print()
    print("  Key structural differences vs numpy version:")
    print("  ┌─────────────────────────────────────────────┐")
    print("  │ numpy version      │ SAX/JAX version        │")
    print("  ├────────────────────┼────────────────────────┤")
    print("  │ H_drop() scalar    │ contra_dc() sdict      │")
    print("  │ for wl in loop     │ jax.vmap over wl       │")
    print("  │ for chip in loop   │ jax.vmap over delta_n  │")
    print("  │ scipy.expm         │ jax.scipy.linalg.expm  │")
    print("  │ np.fft             │ jnp.fft (GPU-ready)    │")
    print("  │ no grad available  │ jax.grad through all   │")
    print("  └─────────────────────────────────────────────┘")
    print()

    # Run chips — same logic as numpy version but using JAX functions
    keys = {}; fingerprints = {}; responses = {}

    for chip_name, chip_neff in CHIPS.items():
        puf_params = {**BASE_PARAMS, **chip_neff}
        chip_responses = []

        for ch_idx, wl_c in enumerate(WDM):
            # ── DIFFERENCE: apply_puf_jax instead of apply_puf ────
            resp = apply_puf_jax(waveforms[ch_idx], wl_c,
                                 BIT_RATE, SPS, puf_params)
            chip_responses.append(resp)

        key, fp = make_key(chip_responses)
        keys[chip_name] = key
        fingerprints[chip_name] = fp
        responses[chip_name] = chip_responses

        print(f"  {chip_name}")
        print(f"    K_device = {key[:32]}...{key[-8:]}")
        print()

    print("  Inter-chip Hamming distances:")
    chip_names = list(keys.keys())
    for i in range(len(chip_names)):
        for j in range(i+1, len(chip_names)):
            fp_i = fingerprints[chip_names[i]]
            fp_j = fingerprints[chip_names[j]]
            n    = min(len(fp_i), len(fp_j))
            hd   = int(np.sum(fp_i[:n] != fp_j[:n]))
            print(f"    {chip_names[i]} vs {chip_names[j]}: "
                  f"HD={hd}/{n} ({hd/n*100:.1f}%)")

    print()
    print("  Monte Carlo (JAX way — 100 chips via vmap):")
    delta_neff = jnp.linspace(-0.009, 0.009, 100)
    wfm_jax    = jnp.array(waveforms[2])   # use ch3 waveform

    # vmap simulate_one_chip over delta_neff — all 100 chips at once
    batch_sim = jax.vmap(
        lambda dn: apply_puf_jax(wfm_jax, WDM[2], BIT_RATE, SPS,
                                 {**BASE_PARAMS, "n1_0": 2.580+dn,
                                                 "n2_0": 2.490+dn}),
        in_axes=0
    )
    all_responses_mc = batch_sim(delta_neff)   # shape: (100, N_samples)
    print(f"    Simulated {len(delta_neff)} chips → "
          f"response array shape: {all_responses_mc.shape}")
    print(f"    This replaces a Python loop of 100 iterations")
    print()

    # ── Plot: show the three capabilities side by side ─────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("SAX/JAX WDM PUF — three JAX capabilities",
                 fontsize=12, fontweight='bold')

    # Left: H_drop sweep via vmapped SAX model
    wl_nm  = jnp.linspace(1490e-9, 1555e-9, 500)
    H_sweep = get_H_drop_fast(wl_nm, BASE_PARAMS)
    Hd_dB  = 10*np.log10(np.clip(np.abs(np.array(H_sweep))**2, 1e-8, 1.0))
    axes[0].plot(np.array(wl_nm)*1e9, Hd_dB, 'b-', lw=2)
    for wl_c in WDM:
        axes[0].axvline(wl_c*1e9, color='orange', lw=1.2, ls=':')
    axes[0].set_xlabel("Wavelength (nm)"); axes[0].set_ylabel("H_drop (dB)")
    axes[0].set_title("① vmap over wavelength\n(SAX model sweep)", fontsize=10)
    axes[0].set_ylim(-30, 2); axes[0].grid(True, alpha=0.3)
    axes[0].text(0.05, 0.05, "get_H_drop_fast(wl_array, params)\n→ 500 pts, no Python loop",
                 transform=axes[0].transAxes, fontsize=7,
                 bbox=dict(fc='lightyellow', alpha=0.8))

    # Middle: Monte Carlo responses — all 100 chips
    t_ns = np.arange(all_responses_mc.shape[1]) / (BIT_RATE*SPS) * 1e9
    for i in range(0, 100, 5):
        resp = np.array(all_responses_mc[i])
        norm = max(np.max(np.abs(resp)), 1e-9)
        axes[1].plot(t_ns[:20*SPS], resp[:20*SPS]/norm,
                     lw=0.6, alpha=0.3,
                     color=plt.cm.coolwarm(i/100))
    axes[1].set_xlabel("Time (ns)"); axes[1].set_ylabel("Norm. response")
    axes[1].set_title("② vmap over chips\n(100 chips, no for-loop)", fontsize=10)
    axes[1].grid(True, alpha=0.2)
    axes[1].text(0.05, 0.05, "jax.vmap(simulate_one_chip)(delta_neff)\n→ 100 chips in parallel",
                 transform=axes[1].transAxes, fontsize=7,
                 bbox=dict(fc='lightyellow', alpha=0.8))

    # Right: fingerprint bitmap
    fp_matrix = np.array([fingerprints[c] for c in chip_names])
    axes[2].imshow(fp_matrix, aspect='auto', cmap='RdYlGn',
                   interpolation='nearest', vmin=0, vmax=1)
    axes[2].set_yticks(range(len(chip_names)))
    axes[2].set_yticklabels([c.replace(' (','\n(') for c in chip_names], fontsize=8)
    axes[2].set_xlabel("Fingerprint bit index")
    axes[2].set_title("③ grad available\n(optimize carrier λ)", fontsize=10)
    axes[2].text(0.05, -0.18,
                 "jax.grad(fingerprint_distance)(wl_carriers)\n→ find optimal carrier positions",
                 transform=axes[2].transAxes, fontsize=7,
                 bbox=dict(fc='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig("wdm_puf_jax_version.png",
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot saved -> wdm_puf_jax_version.png")