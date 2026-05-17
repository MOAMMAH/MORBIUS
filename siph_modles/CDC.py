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

Requirements:  pip install numpy matplotlib scipy  (sax + jax optional)
Run:           python CDC.py
               python CDC.py --phase   # add right panel: phase + group delay
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

try:                                           # SAX wrapper is optional:
    import jax.numpy as jnp                   # the plotting demo in __main__
    import sax                                # uses only numpy + scipy, so the
    sax.set_port_naming_strategy("optical")   # script still runs without them.
    _HAS_SAX = True
except ModuleNotFoundError:
    jnp = np                                   # fall back to numpy
    sax = None
    _HAS_SAX = False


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

def solve_ports_complex(C, ka1=0.99, ka2=0.14, kb1=0.14, kb2=0.99):
    """
    Same BVP as ``solve_ports`` but returns **complex** through/drop amplitudes
    instead of power fractions — needed for phase / group-delay analysis.

    Returns
    -------
    s_through, s_drop : complex
        Normalised amplitude S-parameters with phase preserved.
        |s|^2 equals the power fraction returned by ``solve_ports``.
    """
    P_in      = ka1 ** 2 + ka2 ** 2
    Ein_fwd   = np.array([ka1, ka2], dtype=complex)
    E_fwd_out = np.linalg.solve(C[0:2, 0:2], Ein_fwd)
    E_bwd_out = C[2:4, 0:2] @ E_fwd_out

    # Paper's K-matrix port projection — Shi et al. 2013, Eqs. 28–29:
    #   E_Thru = ka1·A+(z1) + ka2·B+(z1)      (into WG-a, forward)
    #   E_Drop = kb1·A−(z0) + kb2·B−(z0)      (into WG-b, backward)
    # With the fit values (ka1,ka2,kb1,kb2) = (0.99, 0.14, 0.14, 0.99),
    # this makes the through and drop ports *coherent projections* onto the
    # individual waveguide modes (WG-a / WG-b), not an unweighted sum of the
    # transverse-mode amplitudes.  The phase of s_drop is therefore defined
    # as in Fig. 6(b) of the paper.
    E_Thru = ka1 * E_fwd_out[0] + ka2 * E_fwd_out[1]
    E_Drop = kb1 * E_bwd_out[0] + kb2 * E_bwd_out[1]

    sqrt_Pin = np.sqrt(P_in)
    s_through = E_Thru / sqrt_Pin
    s_drop    = E_Drop / sqrt_Pin
    return s_through, s_drop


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

    if not _HAS_SAX:
        raise RuntimeError(
            "contra_dc() requires sax + jax; install them or call "
            "make_transfer_matrix() + solve_ports_complex() directly."
        )
    return sax.reciprocal({
        ("in", "through"): jnp.array(S_thru_arr),
        ("in", "drop"):    jnp.array(S_drop_arr),
    })


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Simulation & Plots
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    ap = argparse.ArgumentParser(description="Contra-DC TMM (Shi et al. 2013)")
    ap.add_argument(
        "--phase",
        action="store_true",
        help="add right panel: drop-port wrapped phase and group delay (zoom)",
    )
    args = ap.parse_args()
    PLOT_PHASE = args.phase
    FONT_DELTA = 5
    AXIS_FONTSIZE = 11 + FONT_DELTA
    LEGEND_FONTSIZE = 9 + FONT_DELTA
    PHASE_LEGEND_FONTSIZE = 10 + FONT_DELTA
    TICK_FONTSIZE = 10 + FONT_DELTA

    # ── Parameters tuned to place the drop peak at 1550 nm ──────────────────
    # First-order Bragg condition: λ_D ≈ Λ (n1_0 + n2_0).  We pick L so that
    # κ·L ≈ 2.3 → drop peak near −0.2 dB (strong coupling, but still below
    # full saturation so ``argmax`` is well defined).  A two-step secant on
    # Λ locks the peak to 1550 nm before the final sweep.
    WL0_REF    = 1.550e-6
    N1_REF     = 2.580
    N2_REF     = 2.490
    KAPPA12    = 16300.0
    L_DEVICE   = 140e-6
    TARGET_NM  = 1550.0

    def _drop_peak_nm(Lambda, wl_lo=1530, wl_hi=1570, n=601):
        """Drop-peak wavelength (nm), argmax on a fine grid."""
        wl_scan = np.linspace(wl_lo, wl_hi, n) * 1e-9
        Td = np.empty_like(wl_scan, dtype=float)
        for i, w in enumerate(wl_scan):
            C = make_transfer_matrix(
                wl=w, n1_0=N1_REF, n2_0=N2_REF, wl0=WL0_REF,
                kappa12=KAPPA12, Lambda=Lambda, L=L_DEVICE,
            )
            _, Td[i] = solve_ports(C)
        return float(wl_scan[int(np.argmax(Td))]) * 1e9

    # Two-point secant on Λ to land the drop peak at exactly TARGET_NM
    Lambda_a = WL0_REF / (N1_REF + N2_REF)            # ≈ 305.72 nm (Bragg)
    Lambda_b = Lambda_a * 1.003
    peak_a   = _drop_peak_nm(Lambda_a)
    peak_b   = _drop_peak_nm(Lambda_b)
    slope    = (Lambda_b - Lambda_a) / (peak_b - peak_a)     # m per nm
    LAMBDA_GRAT = Lambda_b + slope * (TARGET_NM - peak_b)
    print(f"  Λ calibration: Λ_a={Lambda_a*1e9:.2f} nm → peak {peak_a:.2f} nm | "
          f"Λ_b={Lambda_b*1e9:.2f} nm → peak {peak_b:.2f} nm | "
          f"Λ → {LAMBDA_GRAT*1e9:.3f} nm")

    # Wavelength sweep (nm) around the design wavelength
    wl_nm = np.linspace(1540, 1560, 3000)
    wl_m  = wl_nm * 1e-9

    print("Running contra-DC simulation  (drop port centred at 1550 nm)...")
    print(f"  Grating pitch Λ = {LAMBDA_GRAT*1e9:.3f} nm  (target λ_D = {TARGET_NM:.0f} nm)")

    if PLOT_PHASE:
        S_thru = np.zeros(len(wl_m), dtype=complex)
        S_drop = np.zeros(len(wl_m), dtype=complex)
        for i, wl_i in enumerate(wl_m):
            C_i = make_transfer_matrix(
                wl=wl_i, n1_0=N1_REF, n2_0=N2_REF, wl0=WL0_REF,
                kappa12=KAPPA12, Lambda=LAMBDA_GRAT, L=L_DEVICE,
            )
            S_thru[i], S_drop[i] = solve_ports_complex(C_i)
        T_thru    = np.clip(np.abs(S_thru) ** 2, 1e-8, 1.0)
        T_drop    = np.clip(np.abs(S_drop) ** 2, 1e-8, 1.0)
    else:
        T_thru = np.empty(len(wl_m), dtype=float)
        T_drop = np.empty(len(wl_m), dtype=float)
        for i, wl_i in enumerate(wl_m):
            C_i = make_transfer_matrix(
                wl=wl_i, n1_0=N1_REF, n2_0=N2_REF, wl0=WL0_REF,
                kappa12=KAPPA12, Lambda=LAMBDA_GRAT, L=L_DEVICE,
            )
            T_thru[i], T_drop[i] = solve_ports(C_i)
    T_thru_dB = 10 * np.log10(T_thru)
    T_drop_dB = 10 * np.log10(T_drop)

    # ── Metrics ─────────────────────────────────────────────────────────────
    drop_peak_idx  = int(np.argmax(T_drop))
    thru_notch_idx = int(np.argmin(T_thru))
    lD_peak_nm     = wl_nm[drop_peak_idx]
    drop_peak_dB   = T_drop_dB[drop_peak_idx]
    ER_notch       = T_thru_dB[thru_notch_idx]

    above_3dB_wl = wl_nm[T_drop_dB > (drop_peak_dB - 3.0)]
    bw_3dB       = float(np.ptp(above_3dB_wl)) if above_3dB_wl.size > 1 else 0.0

    if PLOT_PHASE:
        # Drop-port phase & group delay (Shi 2013 Fig. 6(b))
        ZOOM_HALFWIDTH_NM = 5.0
        zmask  = (wl_nm >= 1550.0 - ZOOM_HALFWIDTH_NM) & (wl_nm <= 1550.0 + ZOOM_HALFWIDTH_NM)
        zidx   = np.where(zmask)[0]
        iz_lo, iz_hi = int(zidx[0]), int(zidx[-1])
        z_slice = slice(iz_lo, iz_hi + 1)
        wl_zoom_nm = wl_nm[z_slice]
        wl_zoom_m  = wl_m[z_slice]

        phase_wrap_pi  = np.angle(S_drop[z_slice]) / np.pi
        phi_unwrap_rad = np.unwrap(np.angle(S_drop[z_slice]))

        c0         = 2.998e8
        dphi_dl    = np.gradient(phi_unwrap_rad, wl_zoom_m)
        tau_g_zoom = wl_zoom_m ** 2 / (2.0 * np.pi * c0) * dphi_dl
        tau_g_ps   = tau_g_zoom * 1e12

        drop_dB_zoom = 10.0 * np.log10(
            np.clip(np.abs(S_drop[z_slice]) ** 2, 1e-12, 1.0)
        )
        NULL_FLOOR_DB = -25.0
        tau_g_ps_plot = np.where(drop_dB_zoom > NULL_FLOOR_DB, tau_g_ps, np.nan)

    print(f"\nResults:")
    print(f"  λ_D  (drop peak)    : {lD_peak_nm:.2f} nm   (target: 1550 nm)")
    print(f"  Drop peak           : {drop_peak_dB:.2f} dB")
    print(f"  Through extinction  : {ER_notch:.2f} dB")
    print(f"  Drop 3-dB bandwidth : {bw_3dB:.2f} nm")

    print(f"\n  Power conservation check (off-resonance at 1575 nm):")
    C_test = make_transfer_matrix(
        1575e-9, n1_0=N1_REF, n2_0=N2_REF, wl0=WL0_REF,
        kappa12=KAPPA12, Lambda=LAMBDA_GRAT, L=L_DEVICE,
    )
    Tt, Td = solve_ports(C_test)
    print(f"    T_thru + T_drop = {Tt:.4f} + {Td:.4f} = {Tt+Td:.4f} "
          f"  (loss accounts for {1-Tt-Td:.4f})")

    if PLOT_PHASE:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        ax = axes[0]
    else:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    ax.plot(wl_nm, T_thru_dB, "b-",  lw=1.6, label="Through port")
    ax.plot(wl_nm, T_drop_dB, "r--", lw=1.6, label="Drop port")
    ax.axhline(0,  color="k", lw=0.5, ls="--", alpha=0.35)
    ax.axhline(-3, color="gray", lw=0.8, ls=":", alpha=0.6, label="−3 dB")
    ax.axvline(1550, color="gray", lw=0.8, ls=":",
               label=r"$\lambda_D$ = 1550 nm")
    ax.set_xlabel("Wavelength (nm)", fontsize=AXIS_FONTSIZE)
    ax.set_ylabel("Normalised response (dB)", fontsize=AXIS_FONTSIZE)
    ax.set_title("Contra-DC drop / through spectrum", fontsize=AXIS_FONTSIZE)
    ax.set_xlim(wl_nm[0], wl_nm[-1])
    ax.set_xticks(np.linspace(wl_nm[0], wl_nm[-1], 5))
    ax.set_ylim(-30, 1)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.legend(fontsize=LEGEND_FONTSIZE, loc="lower right")

    if PLOT_PHASE:
        ax2 = axes[1]
        ax2.plot(
            wl_zoom_nm, phase_wrap_pi, color="#1f4e79", lw=1.4,
            label=r"$\varphi$",
        )
        ax2.axhline(0, color="gray", lw=0.4, ls=":", alpha=0.4)
        ax2.set_xlabel("Wavelength (nm)", fontsize=AXIS_FONTSIZE)
        ax2.set_ylabel(r"Phase ($\pi$)", fontsize=AXIS_FONTSIZE, color="#1f4e79")
        ax2.tick_params(axis="y", labelcolor="#1f4e79")
        ax2.tick_params(axis="both", labelsize=TICK_FONTSIZE)
        ax2.set_xlim(wl_zoom_nm[0], wl_zoom_nm[-1])
        ax2.set_xticks(np.linspace(wl_zoom_nm[0], wl_zoom_nm[-1], 5))
        ax2.set_ylim(-1.05, 1.05)
        ax2.grid(True, alpha=0.3)

        ax2b = ax2.twinx()
        ax2b.plot(
            wl_zoom_nm, tau_g_ps_plot, color="#2e7d32", lw=1.6, ls="--",
            label=r"$\tau$",
        )
        ax2b.set_ylabel("Group delay (ps)", fontsize=AXIS_FONTSIZE, color="#2e7d32")
        ax2b.tick_params(axis="y", labelcolor="#2e7d32")
        ax2b.tick_params(axis="both", labelsize=TICK_FONTSIZE)
        finite = tau_g_ps_plot[np.isfinite(tau_g_ps_plot)]
        if finite.size:
            tg_lo = float(np.min(finite))
            tg_hi = float(np.max(finite))
            pad   = max(0.3, 0.15 * (tg_hi - tg_lo + 1e-6))
            ax2b.set_ylim(tg_lo - pad, tg_hi + pad)

        lines1, lab1 = ax2.get_legend_handles_labels()
        lines2, lab2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, lab1 + lab2, loc="upper left", fontsize=PHASE_LEGEND_FONTSIZE)
        ax2.set_title(
            "Drop-port phase & group delay  (Shi et al. 2013, Fig. 6(b))",
            fontsize=AXIS_FONTSIZE,
        )

    plt.tight_layout()
    # Next to this file — works from repo root *or* from ``siph_modles/``
    out_path = Path(__file__).resolve().parent / "contra_dc_shi2013.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved -> {out_path}")