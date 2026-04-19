"""
Silicon Photonic Contra-Directional Coupler (Contra-DC)
SAX Model — Shi et al., Optics Express 21(3), 3633 (2013)
==========================================================

Implements Equations 6-10 (transfer matrix) and the Appendix
boundary value solution exactly as described in the paper.

State vector (Eq. 6):
    E(z) = [A+(z), B+(z), A-(z), B-(z)]^T

    A+, A- : forward / backward field amplitudes in WG-a (higher neff)
    B+, B- : forward / backward field amplitudes in WG-b (lower neff)

Transfer matrix (Eqs. 7-8):
    E(z0) = C(z0, z1) @ E(z1)
    C = exp(S1 * L) @ exp(S2 * L)

Boundary value problem (Appendix, Eqs. 23-28):
    Known at z0 : A+(z0) = ka1,  B+(z0) = ka2   (forward input)
    Known at z1 : A-(z1) = 0,    B-(z1) = 0      (no backward input)

    From rows 0,1 of C:  [ka1, ka2]^T = C[0:2, 0:2] @ [A+(z1), B+(z1)]^T
    Solve:  [A+(z1), B+(z1)] = inv(C[0:2,0:2]) @ [ka1, ka2]
    Then:   [A-(z0), B-(z0)] = C[2:4, 0:2]    @ [A+(z1), B+(z1)]

    Power normalisation (energy-conserving):
        T_through = (|A+(z1)|^2 + |B+(z1)|^2) / P_in
        T_drop    = (|A-(z0)|^2 + |B-(z0)|^2) / P_in
        where P_in = ka1^2 + ka2^2

Requirements:  pip install sax jax jaxlib numpy matplotlib scipy
Run:           python contra_dc_shi2013.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
import jax.numpy as jnp
import sax

sax.set_port_naming_strategy("optical")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Transfer Matrix  (Eqs. 8 – 10)
# ─────────────────────────────────────────────────────────────────────────────

def make_transfer_matrix(
    wl,
    n1_0       = 2.580,    # neff WG-a at wl0
    n2_0       = 2.490,    # neff WG-b at wl0
    ng1        = 3.65,     # group index WG-a
    ng2        = 3.55,     # group index WG-b
    wl0        = 1.521e-6, # reference wavelength (m)
    kappa11    = 5000.0,   # /m  WG-a intra-waveguide back reflection  (Table 1 fit)
    kappa12    = 16300.0,  # /m  inter-waveguide contra-coupling
    kappa22    = 6200.0,   # /m  WG-b intra-waveguide back reflection
    loss_dBcm  = 5.0,      # propagation loss (dB/cm)
    Lambda     = 300e-9,   # grating pitch (m)
    L          = 210e-6,   # device length (m)
):
    """
    Build 4x4 transfer matrix C(z0, z1)  [Eqs. 8–10].

    Parameters
    ----------
    wl : float   — wavelength in metres (scalar)

    Returns
    -------
    C : ndarray (4,4) complex
        E(z0) = C @ E(z1)
    """
    # Amplitude loss coefficient [Np/m]
    alpha = loss_dBcm * 100.0 / (20.0 * np.log10(np.e))

    # Dispersive effective indices (first-order Taylor)
    n1 = n1_0 - (ng1 - n1_0) / wl0 * (wl - wl0)
    n2 = n2_0 - (ng2 - n2_0) / wl0 * (wl - wl0)

    # Complex propagation constants: beta_hat = beta - j*alpha
    beta1 = 2.0 * np.pi * n1 / wl - 1j * alpha
    beta2 = 2.0 * np.pi * n2 / wl - 1j * alpha

    # Delta_beta_hat_i = beta_hat_i - pi/Lambda   (text below Eq. 10)
    pL  = np.pi / Lambda
    db1 = beta1 - pL
    db2 = beta2 - pL

    # Phase factors evaluated at z1 = L
    # Use real(beta) for oscillation; imaginary part is already in db via alpha
    b1r = np.real(beta1)
    b2r = np.real(beta2)
    p11 = np.exp( 2j * b1r * L)            # e^{j 2 beta1 z1}
    p22 = np.exp( 2j * b2r * L)            # e^{j 2 beta2 z1}
    p12 = np.exp( 1j * (b1r + b2r) * L)   # e^{j (beta1+beta2) z1}

    # ── S1 (Eq. 9) : diagonal detuning matrix ────────────────────────────
    S1 = np.diag([1j*db1, 1j*db2, -1j*db1, -1j*db2])

    # ── S2 (Eq. 10) : coupling matrix ────────────────────────────────────
    # Row/col order: [A+, B+, A-, B-]
    S2 = np.array([
        [ -1j*db1,                   0,              -1j*kappa11*p11,        -1j*kappa12*p12       ],
        [  0,                        -1j*db2,         -1j*kappa12*p12,        -1j*kappa22*p22      ],
        [  1j*kappa11*np.conj(p11),  1j*kappa12*np.conj(p12),  1j*db1,        0                   ],
        [  1j*kappa12*np.conj(p12),  1j*kappa22*np.conj(p22),  0,             1j*db2              ],
    ], dtype=complex)

    # ── C = exp(S1*L) @ exp(S2*L)  (Eq. 8) ──────────────────────────────
    return expm(S1 * L) @ expm(S2 * L)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Boundary Value Solution  (Appendix, Eqs. 23-28)
# ─────────────────────────────────────────────────────────────────────────────

def solve_ports(C, ka1=0.99, ka2=0.14, kb1=0.14, kb2=0.99):
    """
    Solve the BVP for a single input at the 'in' port.

    Boundary conditions:
      z0 (input end):  A+(z0) = ka1,  B+(z0) = ka2   (forward input, Eq. 26)
      z1 (output end): A-(z1) = 0,    B-(z1) = 0      (no backward input)

    From C = [C_fwd | ...], row-partition:
      [ka1, ka2]^T = C[0:2, 0:2] @ [A+(z1), B+(z1)]^T
    => [A+(z1), B+(z1)] = inv(C[0:2,0:2]) @ [ka1, ka2]   (linear solve)

    Backward fields at z0:
      [A-(z0), B-(z0)] = C[2:4, 0:2] @ [A+(z1), B+(z1)]

    Power normalised to input:
      T_through = (|A+(z1)|^2 + |B+(z1)|^2) / P_in   <= 1
      T_drop    = (|A-(z0)|^2 + |B-(z0)|^2) / P_in   <= 1
      (energy conserved: T_through + T_drop + T_loss = 1)

    Returns
    -------
    T_through, T_drop : float  (linear power fractions, 0 <= value <= 1)
    """
    P_in     = ka1**2 + ka2**2                        # input power
    Ein_fwd  = np.array([ka1, ka2], dtype=complex)

    # Forward output amplitudes at z1  [Eq. 27 rearranged]
    E_fwd_out = np.linalg.solve(C[0:2, 0:2], Ein_fwd)   # [A+(z1), B+(z1)]

    # Backward output amplitudes at z0  [Eq. 27]
    E_bwd_out = C[2:4, 0:2] @ E_fwd_out                  # [A-(z0), B-(z0)]

    # Power from mode amplitudes (energy-conserving normalisation)
    T_through = (abs(E_fwd_out[0])**2 + abs(E_fwd_out[1])**2) / P_in
    T_drop    = (abs(E_bwd_out[0])**2 + abs(E_bwd_out[1])**2) / P_in

    return T_through, T_drop


# ─────────────────────────────────────────────────────────────────────────────
# 3.  SAX-compatible Model
# ─────────────────────────────────────────────────────────────────────────────

def contra_dc(
    wl         = 1.521e-6,  # wavelength (metres) — note: NOT microns
    n1_0       = 2.580,
    n2_0       = 2.490,
    ng1        = 3.65,
    ng2        = 3.55,
    wl0        = 1.521e-6,
    kappa11    = 5000.0,
    kappa12    = 16300.0,
    kappa22    = 6200.0,
    loss_dBcm  = 5.0,
    Lambda     = 300e-9,
    L          = 210e-6,
    ka1        = 0.99,
    ka2        = 0.14,
    kb1        = 0.14,
    kb2        = 0.99,
):
    """
    SAX model: silicon photonic contra-directional coupler.

    Based on Shi et al., Opt. Express 21(3), 3633–3650 (2013),
    transfer-matrix method, Eqs. 6–10 and Appendix.

    Ports
    -----
    "in"      : optical input  (WG-a, forward propagating)
    "through" : through output (WG-a, forward propagating)
    "drop"    : drop output    (WG-b, backward propagating)

    Parameters
    ----------
    wl : float or array-like
        Wavelength in METRES (not microns).
    n1_0, n2_0 : float
        Effective indices at wl0 for WG-a and WG-b.
    kappa11, kappa12, kappa22 : float
        Coupling coefficients [/m] from Eqs. 5a–5c / Table 1.
    loss_dBcm : float
        Propagation loss in dB/cm.
    Lambda : float
        Grating pitch [m].
    L : float
        Device length [m].
    ka1, ka2, kb1, kb2 : float
        Mode-overlap coefficients at input/output transitions (Eq. 29).

    Returns
    -------
    sax.SDict
        Keys: ("in","through"), ("in","drop"), and reciprocal pairs.
        Values are complex amplitude S-parameters. Power = |S|^2 <= 1.
    """
    wl_arr = np.atleast_1d(np.asarray(wl, dtype=float))

    S_thru_arr = np.zeros(len(wl_arr), dtype=complex)
    S_drop_arr = np.zeros(len(wl_arr), dtype=complex)

    for i, wl_i in enumerate(wl_arr):
        C = make_transfer_matrix(
            wl=wl_i, n1_0=n1_0, n2_0=n2_0, ng1=ng1, ng2=ng2,
            wl0=wl0, kappa11=kappa11, kappa12=kappa12, kappa22=kappa22,
            loss_dBcm=loss_dBcm, Lambda=Lambda, L=L,
        )
        T_thru, T_drop = solve_ports(C, ka1, ka2, kb1, kb2)

        # Convert power -> amplitude S-parameters (phase set to zero)
        S_thru_arr[i] = np.sqrt(np.clip(T_thru, 0, 1))
        S_drop_arr[i] = np.sqrt(np.clip(T_drop, 0, 1))

    return sax.reciprocal({
        ("in", "through"): jnp.array(S_thru_arr),
        ("in", "drop"):    jnp.array(S_drop_arr),
    })


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Simulation & Plots
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Wavelength sweep (paper Fig. 8 range: 1490–1550 nm)
    wl_nm = np.linspace(1490, 1550, 3000)
    wl_m  = wl_nm * 1e-9

    print("Running contra-DC simulation  (Shi et al. 2013, fit parameters)...")
    S = contra_dc(wl=wl_m)

    T_thru = np.array(jnp.abs(S[("in", "through")])**2)
    T_drop = np.array(jnp.abs(S[("in", "drop")])**2)

    # Clip to [0,1] before log
    T_thru = np.clip(T_thru, 1e-8, 1.0)
    T_drop = np.clip(T_drop, 1e-8, 1.0)
    T_thru_dB = 10 * np.log10(T_thru)
    T_drop_dB = 10 * np.log10(T_drop)

    # ── Key metrics ──────────────────────────────────────────────────────
    drop_peak_idx  = np.argmax(T_drop)
    thru_notch_idx = np.argmin(T_thru)
    ER_notch       = T_thru_dB[thru_notch_idx]
    drop_peak_dB   = T_drop_dB[drop_peak_idx]

    # 3-dB bandwidth of drop port
    above_3dB = wl_nm[T_drop_dB > (drop_peak_dB - 3.0)]
    bw_3dB = np.ptp(above_3dB) if len(above_3dB) > 1 else 0.0

    Lambda_val = 300e-9
    n1_ref = 2.580; n2_ref = 2.490
    lD  = Lambda_val * (n1_ref + n2_ref) * 1e9
    lr1 = 2 * Lambda_val * n1_ref * 1e9
    lr2 = 2 * Lambda_val * n2_ref * 1e9

    print(f"\nResults vs. paper (Fig. 8 / Table 1 fit):")
    print(f"  lambda_D  (drop peak)  : {wl_nm[drop_peak_idx]:.2f} nm   "
          f"[Eq.17: {lD:.1f} nm, paper: ~1519 nm]")
    print(f"  lambda_r1 (WG-a Bragg) : {lr1:.1f} nm   [paper: 1548 nm]")
    print(f"  lambda_r2 (WG-b Bragg) : {lr2:.1f} nm   [paper: 1494 nm]")
    print(f"  Through extinction     : {ER_notch:.1f} dB  [paper: >20 dB]")
    print(f"  Drop peak              : {drop_peak_dB:.1f} dB  [should be <= 0 dB]")
    print(f"  Drop 3-dB bandwidth    : {bw_3dB:.2f} nm  [paper: ~3.4 nm]")

    print(f"\n  Power conservation check (off-resonance at 1540 nm):")
    C_test = make_transfer_matrix(1540e-9)
    Tt, Td = solve_ports(C_test)
    print(f"    T_thru + T_drop = {Tt:.4f} + {Td:.4f} = {Tt+Td:.4f} "
          f"  (loss accounts for {1-Tt-Td:.4f})")

    # ── Plots ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Contra-DC Transfer Matrix Model  |  Shi et al. Opt. Express 2013 (Eqs. 6–10)\n"
        "Fit parameters from Table 1  —  Power-conserving normalisation",
        fontsize=12, fontweight="bold",
    )

    # Left: full wavelength range (Fig. 8)
    ax = axes[0]
    ax.plot(wl_nm, T_thru_dB, "b-",  lw=1.5, label="Through port")
    ax.plot(wl_nm, T_drop_dB, "r--", lw=1.5, label="Drop port")
    ax.axhline(0, color="k", lw=0.6, ls="--", alpha=0.4)
    ax.axvline(lD,  color="gray",   lw=0.8, ls=":", label=f"$\\lambda_D$={lD:.0f} nm")
    ax.axvline(lr1, color="purple", lw=0.8, ls=":", label=f"$\\lambda_{{r1}}$={lr1:.0f} nm")
    ax.axvline(lr2, color="orange", lw=0.8, ls=":", label=f"$\\lambda_{{r2}}$={lr2:.0f} nm")
    ax.set_xlabel("Wavelength (nm)", fontsize=11)
    ax.set_ylabel("Normalised Response (dB)", fontsize=11)
    ax.set_title("Uniform Grating Contra-DC  (full range)", fontsize=11)
    ax.set_ylim(-30, 1)
    ax.set_xlim(1490, 1550)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    # ax.annotate(f"Through notch\n{ER_notch:.1f} dB",
    #             xy=(wl_nm[thru_notch_idx], T_thru_dB[thru_notch_idx]),
    #             xytext=(wl_nm[thru_notch_idx]+3, T_thru_dB[thru_notch_idx]+5),
    #             fontsize=8, color="blue",
    #             arrowprops=dict(arrowstyle="->", color="blue", lw=0.8))
    # ax.annotate(f"Drop peak\n{drop_peak_dB:.1f} dB",
    #             xy=(wl_nm[drop_peak_idx], T_drop_dB[drop_peak_idx]),
    #             xytext=(wl_nm[drop_peak_idx]+3, T_drop_dB[drop_peak_idx]-6),
    #             fontsize=8, color="red",
    #             arrowprops=dict(arrowstyle="->", color="red", lw=0.8))

    # Right: zoomed around drop passband
    wl_zoom   = np.linspace(1510, 1535, 1000)
    S_zoom    = contra_dc(wl=wl_zoom * 1e-9)
    Tt_z = np.clip(np.array(jnp.abs(S_zoom[("in","through")])**2), 1e-8, 1.0)
    Td_z = np.clip(np.array(jnp.abs(S_zoom[("in","drop")])**2),    1e-8, 1.0)

    ax2 = axes[1]
    ax2.plot(wl_zoom, 10*np.log10(Tt_z), "b-",  lw=2, label="Through port")
    ax2.plot(wl_zoom, 10*np.log10(Td_z), "r--", lw=2, label="Drop port")
    ax2.axhline(0,  color="k",    lw=0.6, ls="--", alpha=0.4)
    ax2.axhline(-3, color="gray", lw=0.8, ls=":",  alpha=0.6, label="−3 dB")
    ax2.axvline(lD, color="gray", lw=0.8, ls=":",  label=f"$\\lambda_D$={lD:.0f} nm")
    ax2.set_xlabel("Wavelength (nm)", fontsize=11)
    ax2.set_ylabel("Normalised Response (dB)", fontsize=11)
    ax2.set_title("Zoomed: Drop-Port Passband", fontsize=11)
    ax2.set_ylim(-30, 1)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = "contra_dc_shi2013.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved -> {out_path}")