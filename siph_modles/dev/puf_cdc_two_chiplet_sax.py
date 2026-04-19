"""
Contra-DC two-chiplet PUF as SAX 2-port (normalized drop only). See module doc in repo history.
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

_MOD_PATH = Path(__file__).resolve().parent / "one_puf_two_chiplet.py"
_spec = importlib.util.spec_from_file_location("_one_puf_two_chiplet_core", _MOD_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load {_MOD_PATH}")
_core = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _core
_spec.loader.exec_module(_core)

sax.set_port_naming_strategy("optical")


def _wl_um_to_m(wl_um: Any) -> np.ndarray:
    w = jax.device_get(wl_um)
    return np.asarray(w, dtype=np.float64) * 1e-6


class ContraDcTwoChipletPuf:
    __slots__ = ("_tech", "_bundle")

    def __init__(self, tech: dict[str, Any] | None = None) -> None:
        self._tech: dict[str, Any] = dict(_core.TECH_COMBINED if tech is None else tech)
        self._bundle: tuple[Any, ...] | None = None

    def invalidate_cache(self) -> None:
        self._bundle = None

    def _ensure_bundle(self) -> tuple[Any, Any, Any, Any, float, float]:
        if self._bundle is None:
            self._bundle = _core.puf_transfer_bundle(self._tech)
        return self._bundle

    def drop_transfer_normalized(self, wl_m: float | np.floating) -> complex:
        k12_arr, lam_arr, ps_pos, z, d_l, mx = self._ensure_bundle()
        h = _core.drop_port_H_unnorm_at_wl(
            float(wl_m), self._tech, k12_arr, lam_arr, ps_pos, z, d_l
        )
        return complex(h) / float(mx)

    def drop_transfer_normalized_batch(self, wl_m: np.ndarray) -> np.ndarray:
        wl_m = np.asarray(wl_m, dtype=np.float64).ravel()
        out = np.empty(wl_m.shape[0], dtype=np.complex128)
        self._ensure_bundle()
        for i, w in enumerate(wl_m):
            out[i] = self.drop_transfer_normalized(float(w))
        return out.reshape(np.asarray(wl_m).shape)

    def make_sax_model(self) -> Callable[..., sax.SDict]:
        def puf_cdc_drop_2port(*, wl: Any = sax.WL_C, **_: Any) -> sax.SDict:
            wl_m = _wl_um_to_m(wl)
            if wl_m.shape == ():
                t = self.drop_transfer_normalized(float(wl_m))
                arr = np.array(t, dtype=np.complex128)
            else:
                arr = self.drop_transfer_normalized_batch(wl_m)
            return sax.reciprocal({("o1", "o2"): jnp.asarray(arr, dtype=jnp.complex128)})

        return puf_cdc_drop_2port

    def models_dict(self, name: str = "puf_cdc") -> dict[str, Callable[..., sax.SDict]]:
        return {name: self.make_sax_model()}
