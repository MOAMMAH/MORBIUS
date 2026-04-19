#!/usr/bin/env python3
"""
Run the shared PUF core via optical switch DES.

Sweeps the number of shared PUF cores (and thus optical switch capacity)
over [1, 2, 4, 8] for a bursty workload of 16 chiplets, and reports:
  - average handshake latency
  - average queuing delay
  - total system energy

Also generates a bar chart of average queuing delay vs number of PUF cores.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path before importing src.*
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import simpy

from src.morbius_logging import setup_morbius_logging
from src import puf_switch_constants as cfg
from src.shared_puf_enclave import SharedSecurityEnclave
from src.optical_chiplet import OpticalChiplet
from src.simulation_monitor import SimulationMonitor


def run_single_configuration(num_puf_cores: int, packet_size_bytes: int, rng: np.random.Generator):
    """
    Run one DES configuration for a given number of PUF cores.
    Returns the SimulationMonitor summary dict.
    """
    env = simpy.Environment()
    enclave = SharedSecurityEnclave(env, num_puf_cores=num_puf_cores)
    monitor = SimulationMonitor()

    # Create chiplets
    chiplets = [OpticalChiplet(chiplet_id=i, enclave=enclave) for i in range(cfg.num_chiplets)]

    # Bursty traffic: every chiplet starts a handshake at t=0 to a random distinct destination
    for tx_id, chiplet in enumerate(chiplets):
        # pick a random Rx != Tx
        candidates = [i for i in range(cfg.num_chiplets) if i != tx_id]
        rx_id = rng.choice(candidates)
        env.process(
            chiplet.run_handshake_to(
                env=env,
                dest_chiplet_id=rx_id,
                packet_size_bytes=packet_size_bytes,
                monitor=monitor,
            )
        )

    env.run()
    return monitor.get_summary()


def main():
    logger, log_path = setup_morbius_logging(output_dir=_REPO_ROOT / "outputs")
    logger.info("PUF switch simulation started; log file: %s", log_path)

    seed = 1234
    rng = np.random.default_rng(seed)

    # Payload size for State 4 (can be tuned)
    packet_size_bytes = 4 * 1024  # 4 KB

    puf_core_counts = [1, 2, 4, 8]

    results = []
    for cores in puf_core_counts:
        summary = run_single_configuration(
            num_puf_cores=cores,
            packet_size_bytes=packet_size_bytes,
            rng=rng,
        )
        summary["num_puf_cores"] = cores
        results.append(summary)

    # Build a small DataFrame-like structure (use pandas if available)
    try:
        import pandas as pd  # type: ignore

        df = pd.DataFrame(results).set_index("num_puf_cores")
        logger.info("\n=== Shared PUF Core via Optical Switch – Summary ===")
        logger.info("\n%s", df.to_string(float_format=lambda x: f"{x:.3e}"))
    except Exception:
        logger.info("\n=== Shared PUF Core via Optical Switch – Summary (no pandas) ===")
        for r in results:
            logger.info(
                "PUF cores=%s: avg_handshake_latency_s=%.3e, avg_queueing_delay_s=%.3e, total_system_energy_j=%.3e",
                r["num_puf_cores"],
                r["avg_handshake_latency_s"],
                r["avg_queueing_delay_s"],
                r["total_system_energy_j"],
            )

    # Plot: average queuing delay vs number of PUF cores
    try:
        import matplotlib.pyplot as plt  # type: ignore

        avg_q = [r["avg_queueing_delay_s"] for r in results]
        x = np.arange(len(puf_core_counts))

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(x, avg_q)
        ax.set_xticks(x)
        ax.set_xticklabels([str(c) for c in puf_core_counts])
        ax.set_xlabel("Number of shared PUF cores")
        ax.set_ylabel("Average queuing delay (s)")
        ax.set_title("PUF cores vs. queuing delay")
        plt.tight_layout()

        out_dir = _REPO_ROOT / "outputs"
        out_dir.mkdir(exist_ok=True)
        fig_path = out_dir / "puf_cores_vs_queuing_delay.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info("Queuing-delay bar chart saved to %s", fig_path)
    except Exception:
        logger.warning("matplotlib not available; skipping bar chart.")


if __name__ == "__main__":
    main()

