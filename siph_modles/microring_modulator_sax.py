"""
Microring modulator (all-pass) — SAX building blocks
===================================================

Single-bus microring: ideal 2×2 coupler + two dispersive half-ring waveguides.
**Modulation** = shared Δneff on both ring arms (plasma / EO / thermo proxy).

Same topology as ``puf_sax.py``; this module splits **library** (models + netlist
+ param helper) from the PUF demo script.

Ports (``sax.set_port_naming_strategy("optical")`` netlist):
  ``bus_in``  → coupler ``o1``
  ``bus_out`` → coupler ``o3`` (through; intensity modulated vs λ and Δneff)

Single-bus all-pass: **no separate drop waveguide**. Use ``mrm_drop_proxy_spectrum``
(``1 − T_through``) as ring-loading / “drop” proxy, and ``mrm_through_power_waveform``
for time-domain through power under ``Δneff(t)``.

Run ``python microring_modulator_sax.py`` (with ``PYTHONPATH`` including ``siph_modles``)
→ ``microring_modulator_mrm_response_waveform.png`` (spectrum + through waveform).

Requires: ``pip install sax jax jaxlib numpy matplotlib``

Example::

    import jax.numpy as jnp
    import sax
    from microring_modulator_sax import MRM_MODELS, mrm_netlist, mrm_drive_params

    sax.set_port_naming_strategy("optical")
    circuit, _ = sax.circuit(netlist=mrm_netlist(), models=MRM_MODELS)
    wl = jnp.linspace(1.52, 1.56, 4000)
    S0 = circuit(wl=wl, **mrm_drive_params(delta_neff=0.0))
    S1 = circuit(wl=wl, **mrm_drive_params(delta_neff=2e-4))
    T0 = jnp.abs(S0[("bus_in", "bus_out")]) ** 2
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import jax.numpy as jnp
import sax

# Defaults (µm / dimensionless / dB/cm) — tweak for your PDK
MRM_RADIUS_UM = 10.0
MRM_COUPLING = 0.15
MRM_LOSS_DB_CM = 3.0
MRM_NEFF0 = 2.34
MRM_NG = 3.40
MRM_WL0_UM = 1.55


def mrm_waveguide(
    wl=1.55,
    wl0=MRM_WL0_UM,
    neff=MRM_NEFF0,
    ng=MRM_NG,
    length=10.0,
    loss_dB_cm=MRM_LOSS_DB_CM,
):
    """Dispersive waveguide segment (half-ring arc)."""
    wl = jnp.asarray(wl)
    dwl = wl - wl0
    dneff_dwl = (ng - neff) / wl0
    _neff = neff - dwl * dneff_dwl
    phase = 2 * jnp.pi * _neff * length / wl
    amplitude = jnp.asarray(10 ** (-1e-4 * loss_dB_cm * length / 20), dtype=complex)
    transmission = amplitude * jnp.exp(1j * phase)
    return sax.reciprocal({("o1", "o2"): transmission})


def mrm_coupler(wl=1.55, coupling=MRM_COUPLING):
    """
    Ideal 2×2 directional coupler.

    o1,o3 = bus through; o1↔o4, o2↔o3 cross to ring.
    """
    wl = jnp.asarray(wl)
    one = jnp.ones_like(wl)
    kappa = (coupling**0.5) * one
    tau = ((1.0 - coupling) ** 0.5) * one
    return sax.reciprocal(
        {
            ("o1", "o3"): tau,
            ("o1", "o4"): 1j * kappa,
            ("o2", "o3"): 1j * kappa,
            ("o2", "o4"): tau,
        }
    )


MRM_MODELS: dict[str, Callable[..., Any]] = {
    "mrm_coupler": mrm_coupler,
    "mrm_wg": mrm_waveguide,
}


def mrm_netlist() -> dict:
    """All-pass microring: external ``bus_in`` / ``bus_out`` on bus ports."""
    return {
        "instances": {
            "cpl": "mrm_coupler",
            "wg_t": "mrm_wg",
            "wg_b": "mrm_wg",
        },
        "connections": {
            "cpl,o4": "wg_t,o1",
            "wg_t,o2": "wg_b,o1",
            "wg_b,o2": "cpl,o2",
        },
        "ports": {
            "bus_in": "cpl,o1",
            "bus_out": "cpl,o3",
        },
    }


def mrm_half_ring_length_um(radius_um: float = MRM_RADIUS_UM) -> float:
    return float(jnp.pi * radius_um)


def mrm_drive_params(
    delta_neff: float = 0.0,
    *,
    radius_um: float = MRM_RADIUS_UM,
    coupling: float = MRM_COUPLING,
    neff0: float = MRM_NEFF0,
    ng: float = MRM_NG,
    loss_dB_cm: float = MRM_LOSS_DB_CM,
    wl0_um: float = MRM_WL0_UM,
) -> dict:
    """
    Keyword bundle for ``circuit(wl=..., **mrm_drive_params(delta_neff))``.

    ``delta_neff``: index change on both ring halves (drive / carrier proxy).
    """
    half_len = mrm_half_ring_length_um(radius_um)
    neff_ring = neff0 + float(delta_neff)
    base_wg = {
        "length": half_len,
        "neff": neff_ring,
        "ng": ng,
        "loss_dB_cm": loss_dB_cm,
        "wl0": wl0_um,
    }
    return {
        "cpl": {"coupling": float(coupling)},
        "wg_t": dict(base_wg),
        "wg_b": dict(base_wg),
    }


def mrm_circuit():
    """Compiled SAX circuit for the standalone MRM netlist."""
    sax.set_port_naming_strategy("optical")
    return sax.circuit(netlist=mrm_netlist(), models=MRM_MODELS)[0]


def mrm_through_power_spectrum(wl_um, delta_neff: float = 0.0, *, circuit=None, **mrm_kw):
    """|S(bus_in→bus_out)|² vs wavelength [µm]; same shape as ``wl_um``."""
    circuit = circuit if circuit is not None else mrm_circuit()
    S = circuit(wl=jnp.asarray(wl_um), **mrm_drive_params(delta_neff, **mrm_kw))
    return jnp.abs(S[("bus_in", "bus_out")]) ** 2


def mrm_drop_proxy_spectrum(wl_um, delta_neff: float = 0.0, *, circuit=None, **mrm_kw):
    """
    ``1 - T_through`` vs λ (single-bus all-pass has no physical drop port;
    this is power *not* on the bus through path — ring-loading / ``drop'' proxy).
    """
    t = mrm_through_power_spectrum(wl_um, delta_neff, circuit=circuit, **mrm_kw)
    return jnp.clip(1.0 - t, 0.0, 1.0)


def mrm_through_power_waveform(
    wl_um_fixed: float,
    t_s: np.ndarray,
    delta_neff_vs_t: np.ndarray,
    *,
    circuit=None,
    **mrm_kw,
) -> np.ndarray:
    """
    Through-port **power** vs time: quasi-static ``Δneff(t)`` at fixed carrier λ.

    ``t_s`` [s], ``delta_neff_vs_t`` same length (e.g. RF drive on ring index).
    """
    circuit = circuit if circuit is not None else mrm_circuit()
    t_s = np.asarray(t_s, dtype=np.float64).ravel()
    dn = np.asarray(delta_neff_vs_t, dtype=np.float64).ravel()
    if len(t_s) != len(dn):
        raise ValueError("t_s and delta_neff_vs_t must have same length")
    wl0 = jnp.asarray(wl_um_fixed, dtype=jnp.float64)
    out = np.empty(len(t_s), dtype=np.float64)
    for i in range(len(t_s)):
        S = circuit(wl=wl0, **mrm_drive_params(float(dn[i]), **mrm_kw))
        out[i] = float(jnp.abs(S[("bus_in", "bus_out")]) ** 2)
    return out


if __name__ == "__main__":
    import jax
    import matplotlib.pyplot as plt
    import numpy as np

    sax.set_port_naming_strategy("optical")
    ckt = mrm_circuit()

    wl_um = jnp.linspace(1.52, 1.58, 2500)
    T_thru = mrm_through_power_spectrum(wl_um, 0.0, circuit=ckt)
    T_drop_proxy = mrm_drop_proxy_spectrum(wl_um, 0.0, circuit=ckt)

    # Time: RF on Δneff at λ near resonance notch (pick λ where T varies most)
    wl_np = np.asarray(jax.device_get(wl_um))
    t_np = np.asarray(jax.device_get(T_thru))
    i0 = int(np.argmin(t_np))
    wl_carrier_um = float(wl_np[i0])
    f_rf = 5e9
    n_periods = 3
    t_s = np.linspace(0.0, n_periods / f_rf, 800, endpoint=False)
    dn_amp = 4e-4
    delta_t = dn_amp * np.sin(2 * np.pi * f_rf * t_s)
    p_t = mrm_through_power_waveform(wl_carrier_um, t_s, delta_t, circuit=ckt)

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.0), sharex=False)
    fig.suptitle(
        "Microring modulator (all-pass): through port + ring ``drop'' proxy\n"
        "(no separate drop waveguide — proxy = 1 − T_through)",
        fontsize=11,
        fontweight="bold",
    )

    ax0 = axes[0]
    ax0.plot(wl_np * 1e3, jax.device_get(10 * jnp.log10(jnp.clip(T_thru, 1e-12, 1.0))), "b-", lw=1.2, label="|S_thru|² (dB)")
    ax0b = ax0.twinx()
    ax0b.plot(wl_np * 1e3, jax.device_get(T_drop_proxy), "r-", lw=0.9, alpha=0.65, label="1 − T (drop proxy)")
    ax0.set_xlabel("Wavelength (nm)")
    ax0.set_ylabel("Through |S|² (dB)", color="b")
    ax0.tick_params(axis="y", labelcolor="b")
    ax0b.set_ylabel("Ring loading 1−T", color="r")
    ax0b.tick_params(axis="y", labelcolor="r")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="upper right", fontsize=8)
    ax0b.legend(loc="center right", fontsize=8)

    ax1 = axes[1]
    ax1.plot(t_s * 1e12, p_t, "k-", lw=1.0)
    ax1.set_xlabel("Time (ps)")
    ax1.set_ylabel("Through |S|² (power)")
    ax1.set_title(
        f"Through-port waveform @ λ={wl_carrier_um * 1e3:.2f} nm, "
        f"Δneff(t)={dn_amp:.1e}·sin(2π·{f_rf / 1e9:.1f} GHz·t)"
    )
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(t_s[0] * 1e12, t_s[-1] * 1e12)

    fig.tight_layout()
    _out = Path(__file__).resolve().parent / "microring_modulator_mrm_response_waveform.png"
    fig.savefig(_out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {_out}")
