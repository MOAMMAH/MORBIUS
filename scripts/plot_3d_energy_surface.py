#!/usr/bin/env python3
"""
3D surface: num_chiplets × payload_size × total_energy.

Sweeps:
  - num_chiplets in [2, 4, 8, 16]
  - payload_bytes in [1KB, 4KB, 16KB, 64KB, 256KB, 1MB]

Output: outputs/3d_energy_surface.png
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import simpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

from src.siph_puf_model import SiPhPUFModel
from src.puf_tree_network import PUFTreeNetwork
from src.puf_chiplet_agent import PUFChipletAgent
from src.puf_network_monitor import PUFNetworkMonitor

CHIPLET_COUNTS  = [2, 4, 8, 16]
PAYLOAD_BYTES   = [1024, 4*1024, 16*1024, 64*1024, 256*1024, 1024*1024]
TRANSFERS_PER_CHIPLET = 4
PUF_CAPACITY    = 1
SEED            = 42


def run(num_chiplets, payload_bytes, puf_model, rng):
    env     = simpy.Environment()
    monitor = PUFNetworkMonitor()
    network = PUFTreeNetwork.build(
        env, num_chiplets=num_chiplets,
        puf_model_factory=lambda: puf_model,
        puf_capacity=PUF_CAPACITY,
    )
    agents = [PUFChipletAgent(i, network) for i in range(num_chiplets)]

    def source(env, agent):
        for _ in range(TRANSFERS_PER_CHIPLET):
            candidates = [i for i in range(num_chiplets) if i != agent.chiplet_id]
            dst   = int(rng.choice(candidates))
            seeds = [int(rng.integers(0, 2**31)) for _ in range(puf_model.n_channels)]
            yield from agent.run_authenticated_transfer(env, dst, payload_bytes, monitor, seeds)

    for a in agents:
        env.process(source(env, a))
    env.run()
    return monitor.get_summary()["total_energy_j"]


def main():
    print("Building PUF model...")
    puf = SiPhPUFModel(seed=SEED)
    rng = np.random.default_rng(SEED)

    N = len(CHIPLET_COUNTS)
    P = len(PAYLOAD_BYTES)
    Z = np.zeros((N, P))   # total_energy_j

    print(f"Sweeping {N}×{P} = {N*P} configurations...")
    for i, nc in enumerate(CHIPLET_COUNTS):
        for j, pb in enumerate(PAYLOAD_BYTES):
            Z[i, j] = run(nc, pb, puf, rng)
            print(f"  chiplets={nc:2d}  payload={pb//1024:4d} KB  "
                  f"energy={Z[i,j]*1e12:.1f} pJ")

    # ── 3D surface ───────────────────────────────────────────────────────────
    X_raw = np.array(PAYLOAD_BYTES) / 1024          # KB
    Y_raw = np.array(CHIPLET_COUNTS, dtype=float)
    X, Y  = np.meshgrid(X_raw, Y_raw)               # shape (N, P)
    Z_pJ  = Z * 1e12                                 # pJ

    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        np.log2(X), Y, Z_pJ,
        cmap=cm.viridis, edgecolor="none", alpha=0.88,
    )

    # Scatter the actual data points on top
    ax.scatter(
        np.log2(X).ravel(), Y.ravel(), Z_pJ.ravel(),
        color="white", s=18, zorder=5,
    )

    # Axis labels
    ax.set_xlabel("Payload size  (log₂ KB)", labelpad=10)
    ax.set_ylabel("Number of chiplets", labelpad=10)
    ax.set_zlabel("Total energy (pJ)", labelpad=10)

    # X tick labels: actual KB values
    x_ticks = np.log2(X_raw)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"{int(v)} KB" if v < 1024 else "1 MB" for v in X_raw], fontsize=7)

    ax.set_yticks(CHIPLET_COUNTS)
    ax.set_title("PUF Tree Network — Energy Surface\n(chiplets × payload × total energy)",
                 fontsize=12, fontweight="bold")

    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=12, pad=0.1)
    cbar.set_label("Total energy (pJ)")

    ax.view_init(elev=28, azim=-55)

    out = _REPO_ROOT / "outputs" / "3d_energy_surface.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
