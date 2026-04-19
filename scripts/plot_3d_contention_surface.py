#!/usr/bin/env python3
"""
3D surface: num_chiplets × transfers_per_chiplet × avg_queue_wait.

Sweeps:
  - num_chiplets        in [2, 4, 8, 16]
  - transfers_per_chiplet in [1, 2, 4, 8, 16, 32]

Output: outputs/3d_contention_surface.png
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

CHIPLET_COUNTS       = [2, 4, 8, 16]
TRANSFERS_PER_CHIPLET = [1, 2, 4, 8, 16, 32]
PAYLOAD_BYTES        = 4 * 1024   # fixed 4 KB
PUF_CAPACITY         = 1
SEED                 = 42


def run(num_chiplets, n_transfers, puf_model, rng):
    env     = simpy.Environment()
    monitor = PUFNetworkMonitor()
    network = PUFTreeNetwork.build(
        env, num_chiplets=num_chiplets,
        puf_model_factory=lambda: puf_model,
        puf_capacity=PUF_CAPACITY,
    )
    agents = [PUFChipletAgent(i, network) for i in range(num_chiplets)]

    def source(env, agent):
        for _ in range(n_transfers):
            candidates = [i for i in range(num_chiplets) if i != agent.chiplet_id]
            dst   = int(rng.choice(candidates))
            seeds = [int(rng.integers(0, 2**31)) for _ in range(puf_model.n_channels)]
            yield from agent.run_authenticated_transfer(
                env, dst, PAYLOAD_BYTES, monitor, seeds
            )

    for a in agents:
        env.process(source(env, a))
    env.run()

    s = monitor.get_summary()
    return s["avg_queue_wait_s"]


def main():
    print("Building PUF model...")
    puf = SiPhPUFModel(seed=SEED)
    rng = np.random.default_rng(SEED)

    N = len(CHIPLET_COUNTS)
    T = len(TRANSFERS_PER_CHIPLET)
    Z = np.zeros((N, T))   # avg_queue_wait_s

    print(f"Sweeping {N}×{T} = {N*T} configurations...")
    for i, nc in enumerate(CHIPLET_COUNTS):
        for j, nt in enumerate(TRANSFERS_PER_CHIPLET):
            Z[i, j] = run(nc, nt, puf, rng)
            print(f"  chiplets={nc:2d}  transfers={nt:2d}  "
                  f"avg_queue_wait={Z[i,j]*1e9:.1f} ns")

    # ── 3D surface ───────────────────────────────────────────────────────────
    X_raw = np.array(TRANSFERS_PER_CHIPLET, dtype=float)
    Y_raw = np.array(CHIPLET_COUNTS, dtype=float)
    X, Y  = np.meshgrid(X_raw, Y_raw)
    Z_ns  = Z * 1e9   # ns

    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        X, Y, Z_ns,
        cmap=cm.plasma, edgecolor="none", alpha=0.88,
    )

    # Actual data points
    ax.scatter(
        X.ravel(), Y.ravel(), Z_ns.ravel(),
        color="white", s=18, zorder=5,
    )

    # Wireframe overlay for depth cue
    ax.plot_wireframe(
        X, Y, Z_ns,
        color="black", linewidth=0.3, alpha=0.25,
    )

    ax.set_xlabel("Transfers per chiplet  (load)", labelpad=10)
    ax.set_ylabel("Number of chiplets", labelpad=10)
    ax.set_zlabel("Avg PUF queue wait (ns)", labelpad=10)

    ax.set_xticks(X_raw)
    ax.set_yticks(CHIPLET_COUNTS)
    ax.set_title(
        "PUF Tree Network — Contention Surface\n"
        "(chiplets × load × avg queue wait)",
        fontsize=12, fontweight="bold",
    )

    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=12, pad=0.1)
    cbar.set_label("Avg queue wait (ns)")

    ax.view_init(elev=30, azim=-50)

    out = _REPO_ROOT / "outputs" / "3d_contention_surface.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    # plt.close(fig)
    # print(f"Saved → {out}")


if __name__ == "__main__":
    main()

