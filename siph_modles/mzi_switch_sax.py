"""
MZI 2×2 Switch Cell — SAX model
================================

Topology
--------
Two identical directional couplers (DC1, DC2) connected by two waveguide arms.
A thermo-optic or electro-optic phase shifter sits on one arm (upper arm by
default, can be placed on both).

Port layout::

    o_in1 ──► [DC1] ──── arm_top (+ Δφ) ──── [DC2] ──► o_out1
    o_in2 ──► [DC1] ──── arm_bot           ──── [DC2] ──► o_out2

Scattering-matrix convention (SAX optical ports):
  DC1: in1 → o1, in2 → o2 | DC2: out1 → o3, out2 → o4

Switch states
-------------
  CROSS (Δφ = 0)   : o_in1 → o_out2,  o_in2 → o_out1
  BAR   (Δφ = π)   : o_in1 → o_out1,  o_in2 → o_out2

For an ideal 50/50 coupler (coupling = 0.5) the extinction is perfect.
Real PDK couplers (coupling ≠ 0.5) produce residual cross-talk; set
``coupling`` to your foundry value.

Public API
----------
::

    import sax
    import jax.numpy as jnp
    from siph_modles.mzi_switch_sax import MZI_MODELS, mzi_netlist, mzi_params

    sax.set_port_naming_strategy("optical")
    circuit, _ = sax.circuit(netlist=mzi_netlist(), models=MZI_MODELS)

    wl = jnp.linspace(1.53, 1.57, 2000)

    # BAR state
    S_bar  = circuit(wl=wl, **mzi_params(delta_phi=0.0))
    T_bar  = jnp.abs(S_bar[("o_in1", "o_out1")]) ** 2   # → 1.0 ideal

    # CROSS state
    S_cross = circuit(wl=wl, **mzi_params(delta_phi=jnp.pi))
    T_cross = jnp.abs(S_cross[("o_in1", "o_out2")]) ** 2  # → 1.0 ideal

Cascade helper
--------------
``mzi_switch_network`` builds an N×N Benes-style switch fabric from MZI cells.
Each cell is an independent SAX circuit instance; the helper wires them
together into a single netlist that SAX can compile as one circuit.

Requires: pip install sax jax jaxlib numpy matplotlib
"""

from __future__ import annotations

import math
from typing import Any, Callable

import jax.numpy as jnp
import sax

# ── PDK defaults (Silicon-on-Insulator 220 nm strip waveguide) ───────────────

# Directional coupler
DC_COUPLING: float = 0.5        # power coupling coefficient (50/50 ideal)
DC_LOSS_DB: float  = 0.1        # insertion loss per coupler (dB)

# Arm waveguides
ARM_LENGTH_UM: float  = 100.0   # MZI arm length (µm)
ARM_NEFF: float       = 2.40    # effective index at λ₀
ARM_NG: float         = 3.60    # group index
ARM_WL0_UM: float     = 1.55    # reference wavelength (µm)
ARM_LOSS_DB_CM: float = 2.0     # waveguide propagation loss (dB/cm)


# ── Component models ──────────────────────────────────────────────────────────

def mzi_dc(
    wl: Any = 1.55,
    coupling: float = DC_COUPLING,
    loss_db: float = DC_LOSS_DB,
) -> dict:
    """
    2×2 directional coupler with optional insertion loss.

    Port convention (matches puf_sax / microring_modulator_sax):
      o1 ─┐    ┌─ o3   (through)
           ╞════╡
      o2 ─┘    └─ o4   (cross)

    S-matrix:
      through : τ · √(1 - IL)
      cross   : jκ · √(1 - IL)
    where κ = √coupling, τ = √(1 - coupling).
    """
    wl    = jnp.asarray(wl)
    one   = jnp.ones_like(wl, dtype=complex)
    kappa = (coupling ** 0.5 + 0j) * one
    tau   = ((1.0 - coupling) ** 0.5 + 0j) * one
    il    = 10 ** (-loss_db / 20)   # amplitude loss factor
    return sax.reciprocal(
        {
            ("o1", "o3"): il * tau,
            ("o1", "o4"): il * 1j * kappa,
            ("o2", "o3"): il * 1j * kappa,
            ("o2", "o4"): il * tau,
        }
    )


def mzi_arm_wg(
    wl: Any = 1.55,
    length: float = ARM_LENGTH_UM,
    neff: float = ARM_NEFF,
    ng: float = ARM_NG,
    wl0: float = ARM_WL0_UM,
    loss_dB_cm: float = ARM_LOSS_DB_CM,
    delta_phi: float = 0.0,
) -> dict:
    """
    Dispersive waveguide arm with an additional phase shift Δφ (radians).

    Δφ models a thermo-optic or electro-optic phase shifter:
      Δφ = (2π/λ) · Δneff · L   or supplied directly.

    The arm is a two-port element (o1 → o2).
    """
    wl   = jnp.asarray(wl)
    dwl  = wl - wl0
    _neff = neff - (ng - neff) / wl0 * dwl          # dispersive neff
    phase = 2 * jnp.pi * _neff * length / wl + delta_phi
    amp   = jnp.asarray(10 ** (-1e-4 * loss_dB_cm * length / 20), dtype=complex)
    t     = amp * jnp.exp(1j * phase)
    return sax.reciprocal({("o1", "o2"): t})


# ── SAX model registry ────────────────────────────────────────────────────────

MZI_MODELS: dict[str, Callable[..., Any]] = {
    "mzi_dc":     mzi_dc,
    "mzi_arm_wg": mzi_arm_wg,
}


# ── Netlist ───────────────────────────────────────────────────────────────────

def mzi_netlist() -> dict:
    """
    Netlist for one MZI 2×2 switch cell.

    Wiring::

        o_in1 → dc1,o1
        o_in2 → dc1,o2
        dc1,o3 → arm_top,o1     (upper arm: phase shifter lives here)
        dc1,o4 → arm_bot,o1     (lower arm: passive)
        arm_top,o2 → dc2,o1
        arm_bot,o2 → dc2,o2
        dc2,o3 → o_out1
        dc2,o4 → o_out2
    """
    return {
        "instances": {
            "dc1":     "mzi_dc",
            "arm_top": "mzi_arm_wg",   # carries delta_phi
            "arm_bot": "mzi_arm_wg",   # passive (delta_phi = 0)
            "dc2":     "mzi_dc",
        },
        "connections": {
            "dc1,o3":     "arm_top,o1",
            "dc1,o4":     "arm_bot,o1",
            "arm_top,o2": "dc2,o1",
            "arm_bot,o2": "dc2,o2",
        },
        "ports": {
            "o_in1":  "dc1,o1",
            "o_in2":  "dc1,o2",
            "o_out1": "dc2,o3",
            "o_out2": "dc2,o4",
        },
    }


# ── Parameter helper ──────────────────────────────────────────────────────────

def mzi_params(
    delta_phi: float = 0.0,
    *,
    coupling: float = DC_COUPLING,
    dc_loss_db: float = DC_LOSS_DB,
    arm_length_um: float = ARM_LENGTH_UM,
    neff: float = ARM_NEFF,
    ng: float = ARM_NG,
    wl0: float = ARM_WL0_UM,
    loss_dB_cm: float = ARM_LOSS_DB_CM,
) -> dict:
    """
    Keyword bundle for ``circuit(wl=..., **mzi_params(delta_phi=...))``.

    delta_phi : float or jnp.ndarray
        Phase shift applied to the upper arm (radians).
        0   → CROSS state (swap)       — fields interfere destructively at o_out1
        π   → BAR state   (through)    — fields interfere constructively at o_out1
        π/2 → 50/50 split (broadcast)
    """
    arm_kw = dict(
        length=arm_length_um,
        neff=neff,
        ng=ng,
        wl0=wl0,
        loss_dB_cm=loss_dB_cm,
    )
    dc_kw = dict(coupling=coupling, loss_db=dc_loss_db)
    return {
        "dc1":     dc_kw,
        "dc2":     dc_kw,
        "arm_top": {**arm_kw, "delta_phi": delta_phi},
        "arm_bot": {**arm_kw, "delta_phi": 0.0},
    }


# ── Compiled circuit helper ───────────────────────────────────────────────────

def mzi_circuit():
    """Return a compiled SAX circuit for the standalone MZI 2×2 switch."""
    sax.set_port_naming_strategy("optical")
    ckt, _ = sax.circuit(netlist=mzi_netlist(), models=MZI_MODELS)
    return ckt


# ── Transfer-matrix helpers ───────────────────────────────────────────────────

def mzi_bar_cross_power(wl_um, delta_phi=0.0, *, circuit=None, **kw):
    """
    Return (T_bar, T_cross) vs wavelength for input on o_in1.

    T_bar  = |S(o_in1 → o_out1)|²
    T_cross = |S(o_in1 → o_out2)|²
    """
    ckt = circuit if circuit is not None else mzi_circuit()
    S   = ckt(wl=jnp.asarray(wl_um), **mzi_params(delta_phi=delta_phi, **kw))
    T_bar   = jnp.abs(S[("o_in1", "o_out1")]) ** 2
    T_cross = jnp.abs(S[("o_in1", "o_out2")]) ** 2
    return T_bar, T_cross


def mzi_extinction_ratio_db(wl_um, *, circuit=None, **kw):
    """
    Extinction ratio (dB) between BAR and CROSS states at each wavelength.
    Higher ER = better switch isolation.
    """
    ckt = circuit if circuit is not None else mzi_circuit()
    T_bar_0,  _ = mzi_bar_cross_power(wl_um, 0.0,        circuit=ckt, **kw)
    T_bar_pi, _ = mzi_bar_cross_power(wl_um, jnp.pi,     circuit=ckt, **kw)
    ratio = jnp.clip(T_bar_0 / (T_bar_pi + 1e-12), 1e-9, None)
    return 10 * jnp.log10(ratio)


# ── Cascade network builder ───────────────────────────────────────────────────

def mzi_switch_network_netlist(n_inputs: int) -> dict:
    """
    Build a single-stage N×N network netlist of MZI switch cells.

    For N inputs, places N//2 MZI cells in parallel (one stage).
    This is the building block; stack multiple stages for a Benes / Rearrangeably
    Nonblocking (RNB) fabric.

    Naming:
      Cell k : instances ``dc1_k``, ``arm_top_k``, ``arm_bot_k``, ``dc2_k``
      Ports  : ``in_{i}`` and ``out_{i}``  for i in 0..N-1

    For full multi-stage fabric, call this iteratively or use
    ``benes_netlist`` (below).
    """
    if n_inputs % 2 != 0:
        raise ValueError(f"n_inputs must be even, got {n_inputs}")

    n_cells   = n_inputs // 2
    instances = {}
    connections = {}
    ports = {}

    for k in range(n_cells):
        instances[f"dc1_{k}"]     = "mzi_dc"
        instances[f"arm_top_{k}"] = "mzi_arm_wg"
        instances[f"arm_bot_{k}"] = "mzi_arm_wg"
        instances[f"dc2_{k}"]     = "mzi_dc"

        connections[f"dc1_{k},o3"]     = f"arm_top_{k},o1"
        connections[f"dc1_{k},o4"]     = f"arm_bot_{k},o1"
        connections[f"arm_top_{k},o2"] = f"dc2_{k},o1"
        connections[f"arm_bot_{k},o2"] = f"dc2_{k},o2"

        # External ports
        ports[f"in_{2*k}"]    = f"dc1_{k},o1"
        ports[f"in_{2*k+1}"]  = f"dc1_{k},o2"
        ports[f"out_{2*k}"]   = f"dc2_{k},o3"
        ports[f"out_{2*k+1}"] = f"dc2_{k},o4"

    return {
        "instances":   instances,
        "connections": connections,
        "ports":       ports,
    }


def mzi_network_models() -> dict:
    """Model dict for any netlist using mzi_dc / mzi_arm_wg primitives."""
    return dict(MZI_MODELS)


def mzi_network_params(n_inputs: int, phi_vector=None) -> dict:
    """
    Parameter bundle for a single-stage N-input network.

    phi_vector : array-like of length n_inputs//2
        Phase shift (rad) for arm_top of each cell k.
        Defaults to all zeros (BAR state).
    """
    n_cells = n_inputs // 2
    if phi_vector is None:
        phi_vector = [0.0] * n_cells
    phi_vector = list(phi_vector)
    if len(phi_vector) != n_cells:
        raise ValueError(f"phi_vector must have length {n_cells}")

    arm_kw = dict(
        length=ARM_LENGTH_UM, neff=ARM_NEFF, ng=ARM_NG,
        wl0=ARM_WL0_UM, loss_dB_cm=ARM_LOSS_DB_CM,
    )
    dc_kw = dict(coupling=DC_COUPLING, loss_db=DC_LOSS_DB)
    params = {}
    for k, phi in enumerate(phi_vector):
        params[f"dc1_{k}"]     = dc_kw
        params[f"dc2_{k}"]     = dc_kw
        params[f"arm_top_{k}"] = {**arm_kw, "delta_phi": float(phi)}
        params[f"arm_bot_{k}"] = {**arm_kw, "delta_phi": 0.0}
    return params


# ── Self-test / demo ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    sax.set_port_naming_strategy("optical")
    ckt = mzi_circuit()

    wl = jnp.linspace(1.50, 1.60, 3000)
    phi_sweep = jnp.linspace(0, 2 * jnp.pi, 360)

    # ── 1. BAR / CROSS spectra ────────────────────────────────────────────────
    # Δφ=π → BAR,  Δφ=0 → CROSS
    T_bar_pi, T_cross_pi = mzi_bar_cross_power(wl, jnp.pi, circuit=ckt)
    T_bar_0,  T_cross_0  = mzi_bar_cross_power(wl, 0.0,    circuit=ckt)
    ER = mzi_extinction_ratio_db(wl, circuit=ckt)

    # ── 2. Power vs Δφ (at centre λ) ─────────────────────────────────────────
    wl_c = jnp.asarray(1.55)
    T_bar_vs_phi   = []
    T_cross_vs_phi = []
    for phi in phi_sweep:
        S = ckt(wl=wl_c, **mzi_params(delta_phi=float(phi)))
        T_bar_vs_phi.append(  float(jnp.abs(S[("o_in1", "o_out1")]) ** 2))
        T_cross_vs_phi.append(float(jnp.abs(S[("o_in1", "o_out2")]) ** 2))

    # ── 3. Single-stage 4×4 network: bar / cross routing ─────────────────────
    N = 4
    net_nl = mzi_switch_network_netlist(N)
    net_models = mzi_network_models()
    sax.set_port_naming_strategy("optical")
    net_ckt, _ = sax.circuit(netlist=net_nl, models=net_models)

    phi_bar   = [0.0,  0.0]    # cell 0 BAR, cell 1 BAR
    phi_cross = [0.0, 0.0]          # cell 0 CROSS (Δφ=0), cell 1 CROSS
    wl_single = jnp.asarray(1.55)

    S_bar_net   = net_ckt(wl=wl_single, **mzi_network_params(N, phi_bar))
    S_cross_net = net_ckt(wl=wl_single, **mzi_network_params(N, phi_cross))

    # ── Plots ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("MZI 2×2 Switch Cell — SAX Model", fontsize=13, fontweight="bold")

    # Panel A: spectra
    ax = axes[0]
    wl_np = np.asarray(wl) * 1e3
    ax.plot(wl_np, np.asarray(T_bar_pi),  color="#2980b9", lw=1.5, label="BAR  (Δφ=π) → o_out1")
    ax.plot(wl_np, np.asarray(T_cross_pi),color="#2980b9", lw=1.5, ls="--", label="BAR  → o_out2 (leakage)")
    ax.plot(wl_np, np.asarray(T_cross_0), color="#e74c3c", lw=1.5, label="CROSS (Δφ=0) → o_out2")
    ax.plot(wl_np, np.asarray(T_bar_0),   color="#e74c3c", lw=1.5, ls="--", label="CROSS → o_out1 (leakage)")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Power transmission")
    ax.set_title("BAR / CROSS spectra")
    ax.legend(fontsize=7)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    # Panel B: power vs Δφ
    ax2 = axes[1]
    phi_deg = np.asarray(phi_sweep) * 180 / np.pi
    ax2.plot(phi_deg, T_bar_vs_phi,   color="#2980b9", lw=1.8, label="→ o_out1 (bar)")
    ax2.plot(phi_deg, T_cross_vs_phi, color="#e74c3c", lw=1.8, label="→ o_out2 (cross)")
    ax2.axvline(0,   color="grey", lw=0.8, ls=":")
    ax2.axvline(180, color="grey", lw=0.8, ls=":", label="Δφ = 0, π")
    ax2.set_xlabel("Phase shift Δφ (°)")
    ax2.set_ylabel("Power transmission @ 1550 nm")
    ax2.set_title("Switching curve")
    ax2.legend(fontsize=8)
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)

    # Panel C: 4×4 single-stage S-matrix heatmap
    ax3 = axes[2]
    in_ports  = [f"in_{i}"  for i in range(N)]
    out_ports = [f"out_{i}" for i in range(N)]
    T_cross_mat = np.zeros((N, N))
    for i, ip in enumerate(in_ports):
        for j, op in enumerate(out_ports):
            try:
                T_cross_mat[i, j] = float(jnp.abs(S_cross_net[(ip, op)]) ** 2)
            except KeyError:
                pass
    im = ax3.imshow(T_cross_mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax3.set_xticks(range(N)); ax3.set_xticklabels(out_ports, fontsize=8)
    ax3.set_yticks(range(N)); ax3.set_yticklabels(in_ports,  fontsize=8)
    ax3.set_title("4×4 single-stage: |S|² (CROSS state)")
    plt.colorbar(im, ax=ax3, label="|S|²")

    plt.tight_layout()
    out_path = Path(__file__).resolve().parent / "mzi_switch_demo.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_path}")

    # ── Text summary ──────────────────────────────────────────────────────────
    print("\n── MZI 2×2 Switch @ 1550 nm ──")
    S0 = ckt(wl=jnp.asarray(1.55), **mzi_params(0.0))
    S1 = ckt(wl=jnp.asarray(1.55), **mzi_params(jnp.pi))
    S_cross = ckt(wl=jnp.asarray(1.55), **mzi_params(0.0))
    S_bar   = ckt(wl=jnp.asarray(1.55), **mzi_params(jnp.pi))
    print(f"  BAR  (Δφ=π): T_bar  = {float(jnp.abs(S_bar[('o_in1','o_out1')])**2):.4f}  "
          f"T_cross = {float(jnp.abs(S_bar[('o_in1','o_out2')])**2):.4f}")
    print(f"  CROSS(Δφ=0): T_bar  = {float(jnp.abs(S_cross[('o_in1','o_out1')])**2):.4f}  "
          f"T_cross = {float(jnp.abs(S_cross[('o_in1','o_out2')])**2):.4f}")
    er_val = float(mzi_extinction_ratio_db(jnp.asarray(1.55), circuit=ckt))
    print(f"  Extinction ratio: {er_val:.1f} dB")
