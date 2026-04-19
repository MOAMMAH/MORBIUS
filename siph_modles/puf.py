"""
Contra-DC “two chiplet” PUF as a SAX model
===========================================

Wraps the same sectioned + cascaded physics as ``one_puf_two_chiplet.py`` and
exposes a factory callable compatible with ``sax.circuit`` (returns an
``SDict`` with reciprocal S-parameters).

**Scope — drop only:** ``one_puf_two_chiplet`` only builds the *drop* complex
amplitude (the quantity used for H_drop plots and WDM fingerprinting). The
optional second grating is combined as a *product of drop fields*, not as a
full multiport S-matrix cascade, so this SAX wrapper is intentionally a **2-port
with |S₂₁| = normalized drop** (ports ``o1`` → ``o2``). It does **not** expose a
separate through port. For a classic 3-port contra-DC (in / through / drop)
see ``siph_modles/CDC.py`` or ``siph_modles/dev/jax_modle_puf.py`` (uniform
device).

**Wavelength convention (SAX):** the model keyword ``wl`` is in **micrometers**
(µm), matching ``sax.models.straight`` and ``sax.WL_C``. Internally this is
converted to metres for the existing transfer code.

Requires: ``pip install sax jax jaxlib numpy scipy`` (same stack as
``siph_modles/dev/jax_modle_puf.py``).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import sax

# Load sibling ``one_puf_two_chiplet`` without requiring ``siph_modles`` to be a package.
_MOD_PATH = Path(__file__).resolve().parent / "one_puf_two_chiplet.py"
_spec = importlib.util.spec_from_file_location("_one_puf_two_chiplet_core", _MOD_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load physics module from {_MOD_PATH}")
_core = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _core
_spec.loader.exec_module(_core)

sax.set_port_naming_strategy("optical")


def _wl_um_to_m(wl_um: Any) -> np.ndarray:
    """SAX ``wl`` (µm) → metres, numpy float64."""
    w = jax.device_get(wl_um)
    return np.asarray(w, dtype=np.float64) * 1e-6


class ContraDcTwoChipletPuf:
    """
    Contra-DC **drop** response (panel-⑤ style ``tech`` dict) for SAX netlists.

    SAX output is a single reciprocal transmission (drop only), not through+drop.

    Caches the grating profile and global |H| normalization from
    ``one_puf_two_chiplet.puf_transfer_bundle`` so repeated ``wl`` sweeps only
    evaluate per-wavelength section chains.
    """

    __slots__ = ("_tech", "_bundle")

    def __init__(self, tech: dict[str, Any] | None = None) -> None:
        self._tech: dict[str, Any] = dict(_core.TECH_COMBINED if tech is None else tech)
        self._bundle: tuple[Any, ...] | None = None

    @property
    def tech(self) -> dict[str, Any]:
        return self._tech

    def invalidate_cache(self) -> None:
        """Call after mutating ``tech`` in place (prefer assigning a new dict)."""
        self._bundle = None

    def _ensure_bundle(self) -> tuple[Any, Any, Any, Any, float, float]:
        if self._bundle is None:
            self._bundle = _core.puf_transfer_bundle(self._tech)
        return self._bundle

    def drop_transfer_normalized(self, wl_m: float | np.floating) -> complex:
        """Normalized complex drop-field amplitude at wavelength ``wl_m`` [m]."""
        k12_arr, lam_arr, ps_pos, z, d_l, mx = self._ensure_bundle()
        h = _core.drop_port_H_unnorm_at_wl(
            float(wl_m), self._tech, k12_arr, lam_arr, ps_pos, z, d_l
        )
        return complex(h) / float(mx)

    def drop_transfer_normalized_batch(self, wl_m: np.ndarray) -> np.ndarray:
        """Vectorized numpy sweep in metres."""
        wl_m = np.asarray(wl_m, dtype=np.float64).ravel()
        out = np.empty(wl_m.shape[0], dtype=np.complex128)
        self._ensure_bundle()
        for i, w in enumerate(wl_m):
            out[i] = self.drop_transfer_normalized(float(w))
        return out.reshape(np.asarray(wl_m).shape)

    def make_sax_model(
        self,
    ) -> Callable[..., sax.SDict]:
        """
        Return a SAX model ``f(*, wl=..., **_) -> SDict``.

        Ports (optical naming): ``o1`` → ``o2`` with transmission equal to the
        normalized drop transfer from ``one_puf_two_chiplet`` (same as the
        spectrum / WDM fingerprint code path).
        """

        def puf_cdc_drop_2port(*, wl: Any = sax.WL_C, **_: Any) -> sax.SDict:
            wl_m = _wl_um_to_m(wl)
            if wl_m.shape == ():
                t = self.drop_transfer_normalized(float(wl_m))
                arr = np.array(t, dtype=np.complex128)
            else:
                arr = self.drop_transfer_normalized_batch(wl_m)
            return sax.reciprocal(
                {
                    ("o1", "o2"): jnp.asarray(arr, dtype=jnp.complex128),
                }
            )

        return puf_cdc_drop_2port

    def models_dict(self, name: str = "puf_cdc") -> dict[str, Callable[..., sax.SDict]]:
        """``{"puf_cdc": model_fn}`` for ``sax.circuit(..., models=...)``."""
        return {name: self.make_sax_model()}


def default_netlist(instance_name: str = "puf0", model_name: str = "puf_cdc") -> dict[str, Any]:
    """Minimal 2-port netlist: external ``in`` / ``out`` on the PUF instance."""
    return {
        "instances": {instance_name: model_name},
        "connections": {},
        "ports": {
            "in": f"{instance_name},o1",
            "out": f"{instance_name},o2",
        },
    }


if __name__ == "__main__":
    wl_um = jnp.linspace(1.49, 1.56, 200)
    puf = ContraDcTwoChipletPuf()
    model = puf.make_sax_model()
    s = model(wl=wl_um)
    t_drop = jnp.abs(s[("o1", "o2")]) ** 2

    netlist = default_netlist()
    circuit, info = sax.circuit(netlist=netlist, models=puf.models_dict())
    _ = info
    s_ckt = circuit(wl=wl_um)
    t_ckt = jnp.abs(s_ckt[("in", "out")]) ** 2
    max_abs_diff = float(jnp.max(jnp.abs(t_drop - t_ckt)))
    print(f"ContraDcTwoChipletPuf SAX self-check: max |T_direct - T_circuit| = {max_abs_diff:.3e}")

    try:
        import matplotlib.pyplot as plt

        wl_nm_plot = np.asarray(jax.device_get(wl_um)) * 1e3
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        ax.plot(wl_nm_plot, np.asarray(jax.device_get(10 * jnp.log10(jnp.clip(t_ckt, 1e-12, 1.0)))))
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Drop |S|² (dB)")
        ax.set_title("PUF CDC (two-chiplet tech) — SAX 2-port model")
        ax.grid(True, alpha=0.3)
        out = Path(__file__).resolve().parent / "puf_cdc_two_chiplet_sax_drop.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved → {out}")
    except ImportError:
        pass
