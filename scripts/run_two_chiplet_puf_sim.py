#!/usr/bin/env python3
"""
Two-chiplet event-driven simulation using the physical SiPh PUF.

Scenario
--------
- Two chiplets (ID 0 and ID 1) share one physical contra-DC PUF.
- Chiplet 0 initiates N authenticated transfers to Chiplet 1.
- Each transfer goes through the 4-state FSM:
    S1 Challenge → S2 PUF Sign → S3 PUF Verify → S4 Data TX
- Physical PUF H_drop is computed once; SimPy models the timing.

Outputs (in outputs/)
---------------------
- two_chiplet_puf_sim_summary.txt  : text summary of metrics
- two_chiplet_puf_timeline.png     : Gantt-style timeline of sessions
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
from src.puf_node import PUFNode
from src.puf_tree_network import PUFTreeNetwork
from src.puf_chiplet_agent import PUFChipletAgent
from src.puf_network_monitor import PUFNetworkMonitor


# ── Simulation parameters ────────────────────────────────────────────────────

N_TRANSFERS = 10          # number of authenticated transfers
PAYLOAD_BYTES = 4 * 1024  # 4 KB payload per transfer
INTER_ARRIVAL_S = 0.0     # seconds between transfer initiations (0 = burst)
SEED = 42
PUF_CAPACITY = 1          # parallel sessions the PUF can serve


def main():
    logger, log_path = setup_morbius_logging(output_dir=_REPO_ROOT / "outputs")
    logger.info("Two-chiplet PUF simulation started; log: %s", log_path)

    # ── Build physical PUF (pre-computes H_drop once) ───────────────────────
    logger.info("Building SiPh PUF model (computing H_drop)...")
    puf_model = SiPhPUFModel(seed=SEED)
    logger.info("PUF ready: %s", puf_model)
    logger.info("Key generation latency: %.2f ns", puf_model.key_gen_latency_s * 1e9)

    # ── SimPy environment ────────────────────────────────────────────────────
    env = simpy.Environment()
    monitor = PUFNetworkMonitor()

    # Tree with just 2 chiplets → one PUF node at root (leaf = root)
    network = PUFTreeNetwork.build(
        env,
        num_chiplets=2,
        puf_model_factory=lambda: puf_model,   # same device for both chiplets
        puf_capacity=PUF_CAPACITY,
    )
    logger.info("Network: %s", network)

    chiplet_0 = PUFChipletAgent(chiplet_id=0, network=network)
    chiplet_1 = PUFChipletAgent(chiplet_id=1, network=network)

    rng = np.random.default_rng(SEED)

    # ── Schedule N transfers (chiplet 0 → chiplet 1) ─────────────────────────
    def source(env):
        for i in range(N_TRANSFERS):
            if INTER_ARRIVAL_S > 0:
                yield env.timeout(INTER_ARRIVAL_S)
            seeds = [int(rng.integers(0, 2**31)) for _ in range(puf_model.n_channels)]
            env.process(
                chiplet_0.run_authenticated_transfer(
                    env=env,
                    dst_chiplet_id=1,
                    payload_bytes=PAYLOAD_BYTES,
                    monitor=monitor,
                    seeds_per_channel=seeds,
                )
            )

    env.process(source(env))
    env.run()

    # ── Report ───────────────────────────────────────────────────────────────
    summary = monitor.get_summary()
    out_dir = _REPO_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)

    lines = [
        "=== Two-Chiplet PUF Simulation Summary ===",
        f"  Transfers           : {summary['n_sessions']}",
        f"  Auth success rate   : {summary['auth_success_rate']*100:.1f} %",
        f"  Avg E2E latency     : {summary['avg_end_to_end_latency_s']*1e9:.2f} ns",
        f"  Avg handshake       : {summary['avg_handshake_latency_s']*1e9:.2f} ns",
        f"  Avg PUF queue wait  : {summary['avg_queue_wait_s']*1e9:.2f} ns",
        f"  Avg data TX latency : {summary['avg_data_transfer_latency_s']*1e9:.2f} ns",
        f"  Avg PUF energy      : {summary['avg_puf_energy_j']*1e12:.2f} pJ",
        f"  Avg data energy     : {summary['avg_data_energy_j']*1e12:.2f} pJ",
        f"  Total energy        : {summary['total_energy_j']*1e9:.4f} nJ",
        f"  Avg key Hamming frac: {summary['avg_key_hamming_fraction']:.4f}",
    ]
    txt = "\n".join(lines)
    for line in lines:
        logger.info(line)

    txt_path = out_dir / "two_chiplet_puf_sim_summary.txt"
    txt_path.write_text(txt)
    logger.info("Summary saved to %s", txt_path)

    # ── PUF node stats ───────────────────────────────────────────────────────
    logger.info("\n=== PUF Node Stats ===")
    for stats in network.get_all_stats():
        logger.info(
            "  Node %-12s  sessions=%d  avg_queue=%.2f ns  energy=%.2f pJ",
            stats["node_id"],
            stats["total_sessions"],
            stats["avg_queue_wait_s"] * 1e9,
            stats["total_energy_j"] * 1e12,
        )

    # ── Timeline plot ────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt  # type: ignore

        df = monitor.to_dataframe()
        if df is not None and len(df) > 0:
            fig, ax = plt.subplots(figsize=(10, 4))
            for i, row in df.iterrows():
                t0 = row["start_time_s"] * 1e9
                t1 = t0 + row["end_to_end_latency_s"] * 1e9
                ax.barh(y=0, width=t1 - t0, left=t0, height=0.5,
                        color="#2980b9", alpha=0.7,
                        label="Transfer" if i == 0 else "")
            ax.set_xlabel("Simulation time (ns)")
            ax.set_yticks([])
            ax.set_title("Two-Chiplet PUF: Transfer Timeline")
            ax.legend()
            plt.tight_layout()
            fig_path = out_dir / "two_chiplet_puf_timeline.png"
            plt.savefig(fig_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info("Timeline plot saved to %s", fig_path)
    except Exception as exc:
        logger.warning("Timeline plot skipped: %s", exc)


if __name__ == "__main__":
    main()
