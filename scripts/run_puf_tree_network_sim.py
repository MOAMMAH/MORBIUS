#!/usr/bin/env python3
"""
Multi-chiplet PUF tree network event-driven simulation.

Topology
--------
N chiplets arranged in a binary tree of PUF nodes.  Each PUF serves one
cluster of chiplets; cross-cluster sessions route to the LCA PUF.

Scenario
--------
- Sweep: num_chiplets in [2, 4, 8, 16]
- Each chiplet initiates random transfers to other chiplets (bursty load).
- For each config: report latency, energy, auth rate, and per-PUF utilisation.

Outputs (in outputs/)
---------------------
- puf_tree_sim_summary.csv / .txt
- puf_tree_latency_vs_chiplets.png
- puf_tree_energy_vs_chiplets.png
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import simpy

from src.morbius_logging import setup_morbius_logging
from src.siph_puf_model import SiPhPUFModel
from src.puf_tree_network import PUFTreeNetwork
from src.puf_chiplet_agent import PUFChipletAgent
from src.puf_network_monitor import PUFNetworkMonitor


# ── Simulation parameters ────────────────────────────────────────────────────

CHIPLET_COUNTS = [2, 4, 8, 16]
TRANSFERS_PER_CHIPLET = 4        # each chiplet initiates this many transfers
PAYLOAD_BYTES = 4 * 1024         # 4 KB
PUF_CAPACITY = 1                 # parallel sessions per PUF node
SEED = 42


def run_configuration(
    num_chiplets: int,
    puf_model: SiPhPUFModel,
    rng: np.random.Generator,
    logger,
) -> dict:
    """Run one full simulation for a given number of chiplets."""
    env = simpy.Environment()
    monitor = PUFNetworkMonitor()

    network = PUFTreeNetwork.build(
        env,
        num_chiplets=num_chiplets,
        puf_model_factory=lambda: puf_model,
        puf_capacity=PUF_CAPACITY,
    )

    agents = [PUFChipletAgent(chiplet_id=i, network=network) for i in range(num_chiplets)]

    def source(env, agent: PUFChipletAgent):
        """Each agent fires TRANSFERS_PER_CHIPLET transfers to random destinations."""
        for _ in range(TRANSFERS_PER_CHIPLET):
            candidates = [i for i in range(num_chiplets) if i != agent.chiplet_id]
            dst = int(rng.choice(candidates))
            seeds = [int(rng.integers(0, 2**31)) for _ in range(puf_model.n_channels)]
            yield from agent.run_authenticated_transfer(
                env=env,
                dst_chiplet_id=dst,
                payload_bytes=PAYLOAD_BYTES,
                monitor=monitor,
                seeds_per_channel=seeds,
            )

    for agent in agents:
        env.process(source(env, agent))

    env.run()

    summary = monitor.get_summary()
    summary["num_chiplets"] = num_chiplets
    summary["num_puf_nodes"] = len(network.nodes)

    logger.info(
        "  chiplets=%2d  puf_nodes=%2d  sessions=%d  "
        "avg_e2e=%.2f ns  auth_rate=%.1f%%  total_energy=%.2f pJ",
        num_chiplets,
        len(network.nodes),
        summary["n_sessions"],
        summary["avg_end_to_end_latency_s"] * 1e9,
        summary["auth_success_rate"] * 100,
        summary["total_energy_j"] * 1e12,
    )
    return summary


def main():
    logger, log_path = setup_morbius_logging(output_dir=_REPO_ROOT / "outputs")
    logger.info("PUF tree network simulation started; log: %s", log_path)

    # Build PUF model once (H_drop shared across nodes for speed;
    # for device-mismatch studies pass a unique factory per node)
    logger.info("Building SiPh PUF model...")
    puf_model = SiPhPUFModel(seed=SEED)
    logger.info("PUF ready: %s", puf_model)

    rng = np.random.default_rng(SEED)
    results = []

    logger.info("\n=== Sweeping chiplet counts: %s ===", CHIPLET_COUNTS)
    for n in CHIPLET_COUNTS:
        result = run_configuration(n, puf_model, rng, logger)
        results.append(result)

    # ── Text summary ─────────────────────────────────────────────────────────
    out_dir = _REPO_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)

    header = (
        f"{'N_chiplets':>10}  {'PUF_nodes':>9}  {'Sessions':>8}  "
        f"{'Auth%':>6}  {'E2E_ns':>10}  {'HS_ns':>10}  "
        f"{'Q_wait_ns':>10}  {'Energy_pJ':>10}"
    )
    lines = ["\n=== PUF Tree Network Sweep Summary ===", header, "-" * len(header)]
    for r in results:
        lines.append(
            f"{r['num_chiplets']:>10}  {r['num_puf_nodes']:>9}  "
            f"{r['n_sessions']:>8}  {r['auth_success_rate']*100:>6.1f}  "
            f"{r['avg_end_to_end_latency_s']*1e9:>10.2f}  "
            f"{r['avg_handshake_latency_s']*1e9:>10.2f}  "
            f"{r['avg_queue_wait_s']*1e9:>10.2f}  "
            f"{r['total_energy_j']*1e12:>10.2f}"
        )
    txt = "\n".join(lines)
    for line in lines:
        logger.info(line)

    txt_path = out_dir / "puf_tree_sim_summary.txt"
    txt_path.write_text(txt)
    logger.info("Summary saved to %s", txt_path)

    # ── CSV export ────────────────────────────────────────────────────────────
    try:
        import pandas as pd  # type: ignore

        df = pd.DataFrame(results)
        csv_path = out_dir / "puf_tree_sim_summary.csv"
        df.to_csv(csv_path, index=False)
        logger.info("CSV saved to %s", csv_path)
    except ImportError:
        pass

    # ── Plots ─────────────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt  # type: ignore

        x = [r["num_chiplets"] for r in results]
        e2e = [r["avg_end_to_end_latency_s"] * 1e9 for r in results]
        hs = [r["avg_handshake_latency_s"] * 1e9 for r in results]
        energy = [r["total_energy_j"] * 1e12 for r in results]

        # Latency plot
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(x, e2e, "o-", label="Avg E2E latency", color="#2980b9")
        ax.plot(x, hs, "s--", label="Avg handshake", color="#e67e22")
        ax.set_xlabel("Number of chiplets")
        ax.set_ylabel("Latency (ns)")
        ax.set_title("PUF Tree Network: Latency vs Chiplet Count")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig_path = out_dir / "puf_tree_latency_vs_chiplets.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Latency plot saved to %s", fig_path)

        # Energy plot
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([str(n) for n in x], energy, color="#27ae60", alpha=0.8)
        ax.set_xlabel("Number of chiplets")
        ax.set_ylabel("Total energy (pJ)")
        ax.set_title("PUF Tree Network: Total Energy vs Chiplet Count")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        fig_path = out_dir / "puf_tree_energy_vs_chiplets.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Energy plot saved to %s", fig_path)

    except Exception as exc:
        logger.warning("Plots skipped: %s", exc)


if __name__ == "__main__":
    main()
