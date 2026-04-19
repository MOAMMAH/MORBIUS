"""
Ring modulator → PUF (contra-DC drop) SAX chain
==============================================

``microring_modulator_sax`` (all-pass ring, Δneff = drive proxy) feeds the
``ContraDcTwoChipletPuf`` 2-port drop model. End-to-end: modulated bus field
× PUF wavelength filter.

Run from repo (add ``siph_modles`` to path)::

    cd /path/to/MORBIUS && PYTHONPATH=siph_modles python siph_modles/ring_modulator_puf_circuit_sax.py

Or from ``siph_modles``::

    cd siph_modles && PYTHONPATH=. python ring_modulator_puf_circuit_sax.py

Requires: sax, jax, jaxlib, numpy, scipy, matplotlib (optional plot).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_SIP = Path(__file__).resolve().parent
_DEV = _SIP / "dev"
for _p in (_SIP, _DEV):
    s = str(_p)
    if s not in sys.path:
        sys.path.insert(0, s)

import jax.numpy as jnp
import sax

from microring_modulator_sax import MRM_MODELS, mrm_drive_params, mrm_netlist

from puf_cdc_two_chiplet_sax import ContraDcTwoChipletPuf

sax.set_port_naming_strategy("optical")


def ring_modulator_puf_netlist(
    puf_instance: str = "puf0",
    puf_model: str = "puf_cdc",
) -> dict[str, Any]:
    """Ring ``bus_out`` (``cpl,o3``) drives PUF ``o1``; external ``optical_in`` / ``optical_out``."""
    base = mrm_netlist()
    instances = dict(base["instances"])
    instances[puf_instance] = puf_model
    connections = dict(base["connections"])
    connections["cpl,o3"] = f"{puf_instance},o1"
    return {
        "instances": instances,
        "connections": connections,
        "ports": {
            "optical_in": "cpl,o1",
            "optical_out": f"{puf_instance},o2",
        },
    }


def ring_modulator_puf_models(puf: ContraDcTwoChipletPuf | None = None) -> dict[str, Any]:
    puf = puf or ContraDcTwoChipletPuf()
    return {**MRM_MODELS, **puf.models_dict("puf_cdc")}


def ring_modulator_puf_drive_kwargs(
    delta_neff: float = 0.0,
    *,
    puf_instance: str = "puf0",
    **mrm_kw: Any,
) -> dict[str, Any]:
    """Merge MRM waveguide/coupler kwargs + empty PUF instance settings."""
    kw = mrm_drive_params(delta_neff, **mrm_kw)
    kw[puf_instance] = {}
    return kw


def build_ring_puf_circuit(
    puf: ContraDcTwoChipletPuf | None = None,
):
    """Return ``(circuit_fn, netlist)`` ready for ``circuit_fn(wl=..., **kwargs)``."""
    netlist = ring_modulator_puf_netlist()
    circuit, info = sax.circuit(netlist=netlist, models=ring_modulator_puf_models(puf))
    _ = info
    return circuit, netlist


if __name__ == "__main__":
    wl_um = jnp.linspace(1.49, 1.56, 800)
    circuit, _ = build_ring_puf_circuit()

    deltas = (0.0, 1.5e-4, 3.0e-4)
    print("Ring→PUF SAX: |S_out|² max over λ (arb. scale), vs Δneff")
    for dn in deltas:
        kw = ring_modulator_puf_drive_kwargs(delta_neff=dn)
        S = circuit(wl=wl_um, **kw)
        t = jnp.abs(S[("optical_in", "optical_out")]) ** 2
        print(f"  delta_neff={dn:+.2e}  max(T)={float(jnp.max(t)):.4f}")

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(9, 4))
        wl_nm = jnp.asarray(wl_um) * 1e3
        for dn, ls in zip(deltas, ("-", "--", ":")):
            S = circuit(wl=wl_um, **ring_modulator_puf_drive_kwargs(delta_neff=dn))
            t_db = 10 * jnp.log10(jnp.clip(jnp.abs(S[("optical_in", "optical_out")]) ** 2, 1e-12))
            ax.plot(wl_nm, t_db, ls=ls, lw=1.2, label=f"Δneff={dn:.1e}")

        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("|S_out|² (dB)")
        ax.set_title("Microring modulator → contra-DC PUF (drop)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out_png = _SIP / "ring_modulator_puf_circuit_sax.png"
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved → {out_png}")
    except ImportError:
        print("(matplotlib not installed; skip plot)")
