#!/usr/bin/env python3
"""
Two chiplets communicating over an optical link with a shared PUF bank.

Scenario
--------
Chiplet A and Chiplet B talk to each other over an optical link. Every
exchange runs the same 4-state handshake as ``run_puf_switch_simulation.py``:
    State 1  Challenge (Rx -> Tx control)
    State 2  Tx signature via shared switch + PUF
    State 3  Rx verification via shared switch + PUF
    State 4  Secure data transfer (payload Tx -> Rx)

Each chiplet initiates ``N_TRANSFERS`` authenticated messages to the peer.
All handshakes arrive at (roughly) the same time (Poisson arrivals) so the
shared PUF bank becomes the hot spot: with a single PUF, both chiplets
contend on it and the queue wait dominates the handshake latency.

Sweep: ``PUF_CORE_COUNTS`` (default ``[1, 2, 4, 8]``) — the capacity of the
shared PUF bank in front of the optical switch.

All latency figures are reported in **clock cycles** against a reference
``CLOCK_FREQ_HZ`` (default ``1 GHz`` → 1 cycle = 1 ns).

Outputs (``outputs/``)
---------------------
- ``two_chiplet_optical_link_summary.txt``    text summary per PUF count
- ``two_chiplet_optical_link_latency.png``    mean handshake + queue wait
  in clock cycles
- ``two_chiplet_optical_link_speedup.png``    handshake / queue-wait speedup
  relative to the 1-PUF baseline

Run (from repo root so ``src`` imports work):
    python scripts/run_two_chiplet_optical_link.py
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
from src import puf_switch_constants as cfg
from src.shared_puf_enclave import SharedSecurityEnclave
from src.optical_chiplet import OpticalChiplet
from src.simulation_monitor import SimulationMonitor


# ── Simulation parameters ────────────────────────────────────────────────────

N_TRANSFERS_PER_CHIPLET = 32         # messages each chiplet sends to the peer
PACKET_SIZE_BYTES = 4 * 1024         # 4 KB payload per message
MEAN_INTER_ARRIVAL_S = 5e-9          # Poisson mean gap between a chiplet's requests
PUF_CORE_COUNTS = [1, 2, 4, 6, 8]    # shared-PUF bank capacity sweep (1 = baseline)
SEED = 4242
CLOCK_FREQ_HZ = 1.0e9                # 1 GHz reference clock -> 1 cycle per ns


def run_single_configuration(num_puf_cores: int, rng: np.random.Generator):
    """Run one (two-chiplet, sweep_point) scenario and return the summary."""
    env = simpy.Environment()
    enclave = SharedSecurityEnclave(env, num_puf_cores=num_puf_cores)
    monitor = SimulationMonitor()

    chip_a = OpticalChiplet(chiplet_id=0, enclave=enclave)
    chip_b = OpticalChiplet(chiplet_id=1, enclave=enclave)

    def _traffic(src: OpticalChiplet, dst_id: int):
        """Poisson-spaced authenticated transfers from ``src`` to ``dst_id``."""
        for _ in range(N_TRANSFERS_PER_CHIPLET):
            gap = float(rng.exponential(MEAN_INTER_ARRIVAL_S))
            yield env.timeout(gap)
            env.process(
                src.run_handshake_to(
                    env=env,
                    dest_chiplet_id=dst_id,
                    packet_size_bytes=PACKET_SIZE_BYTES,
                    monitor=monitor,
                )
            )

    env.process(_traffic(chip_a, dst_id=1))
    env.process(_traffic(chip_b, dst_id=0))

    env.run()

    summary = monitor.get_summary()
    summary["num_puf_cores"] = num_puf_cores
    summary["n_transfers"] = 2 * N_TRANSFERS_PER_CHIPLET
    summary["sim_end_time_s"] = float(env.now)
    return summary


def _format_row(summary: dict) -> str:
    return (
        f"PUFs={summary['num_puf_cores']:>2d} | "
        f"avg handshake={summary['avg_handshake_latency_s'] * CLOCK_FREQ_HZ:>8.1f} cyc | "
        f"avg queue    ={summary['avg_queueing_delay_s'] * CLOCK_FREQ_HZ:>8.1f} cyc | "
        f"total energy ={summary['total_system_energy_j'] * 1e9:>8.3f} nJ | "
        f"sim duration={summary['sim_end_time_s'] * CLOCK_FREQ_HZ:>8.1f} cyc"
    )


def main():
    logger, log_path = setup_morbius_logging(output_dir=_REPO_ROOT / "outputs")
    logger.info("Two-chiplet optical-link PUF-scaling simulation started.")
    logger.info("Log file: %s", log_path)
    logger.info(
        "Config: N_TRANSFERS_PER_CHIPLET=%d  packet=%d B  mean_arrival=%.2e s  seed=%d",
        N_TRANSFERS_PER_CHIPLET, PACKET_SIZE_BYTES, MEAN_INTER_ARRIVAL_S, SEED,
    )
    logger.info(
        "Optical link: B/W=%.2e bps, prop delay=%.2e s",
        cfg.total_bandwidth_bps, cfg.optical_propagation_delay_s,
    )
    logger.info(
        "Reference clock: %.2f GHz  (1 cycle = %.3f ns)",
        CLOCK_FREQ_HZ / 1e9, 1e9 / CLOCK_FREQ_HZ,
    )

    rng = np.random.default_rng(SEED)

    results = []
    for cores in PUF_CORE_COUNTS:
        rng_run = np.random.default_rng(int(rng.integers(0, 2**31)))
        summary = run_single_configuration(num_puf_cores=cores, rng=rng_run)
        logger.info(_format_row(summary))
        results.append(summary)

    baseline = next(r for r in results if r["num_puf_cores"] == PUF_CORE_COUNTS[0])
    for r in results:
        r["handshake_speedup_vs_baseline"] = (
            baseline["avg_handshake_latency_s"] / r["avg_handshake_latency_s"]
            if r["avg_handshake_latency_s"] > 0 else float("nan")
        )
        r["queue_speedup_vs_baseline"] = (
            baseline["avg_queueing_delay_s"] / r["avg_queueing_delay_s"]
            if r["avg_queueing_delay_s"] > 0 else float("nan")
        )

    out_dir = _REPO_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)

    mean_arrival_cyc = MEAN_INTER_ARRIVAL_S * CLOCK_FREQ_HZ
    prop_delay_cyc = cfg.optical_propagation_delay_s * CLOCK_FREQ_HZ
    lines = [
        "=== Two-Chiplet Optical Link — Shared PUF Scaling ===",
        f"  Reference clock      : {CLOCK_FREQ_HZ / 1e9:.2f} GHz  (1 cycle = {1e9 / CLOCK_FREQ_HZ:.3f} ns)",
        f"  Messages per chiplet : {N_TRANSFERS_PER_CHIPLET}",
        f"  Payload per message  : {PACKET_SIZE_BYTES} B",
        f"  Mean inter-arrival   : {mean_arrival_cyc:.2f} cycles (Poisson)",
        f"  Optical bandwidth    : {cfg.total_bandwidth_bps:.3e} bps",
        f"  Optical prop. delay  : {prop_delay_cyc:.2f} cycles",
        "",
        "  PUFs  avg_handshake_cyc  avg_queue_cyc  total_energy_nJ  handshake_speedup  queue_speedup",
    ]
    for r in results:
        lines.append(
            f"  {r['num_puf_cores']:>4d}  "
            f"{r['avg_handshake_latency_s'] * CLOCK_FREQ_HZ:>16.1f}  "
            f"{r['avg_queueing_delay_s'] * CLOCK_FREQ_HZ:>12.1f}  "
            f"{r['total_system_energy_j'] * 1e9:>14.3f}  "
            f"{r['handshake_speedup_vs_baseline']:>17.2f}x  "
            f"{r['queue_speedup_vs_baseline']:>12.2f}x"
        )

    summary_text = "\n".join(lines)
    summary_path = out_dir / "two_chiplet_optical_link_summary.txt"
    summary_path.write_text(summary_text + "\n")
    logger.info("\n%s", summary_text)
    logger.info("Summary saved to %s", summary_path)

    try:
        import matplotlib.pyplot as plt  # type: ignore

        redundant_all = np.array([c - 1 for c in PUF_CORE_COUNTS])
        handshake_cyc_all = np.array(
            [r["avg_handshake_latency_s"] * CLOCK_FREQ_HZ for r in results]
        )
        queue_cyc_all = np.array(
            [r["avg_queueing_delay_s"] * CLOCK_FREQ_HZ for r in results]
        )
        # Normalize to the 1-PUF (redundant = 0) baseline, then drop it from
        # the plots so the x-axis shows only redundant PUFs 1, 3, 5, 7, ...
        baseline_h = handshake_cyc_all[0]
        baseline_q = queue_cyc_all[0]
        plot_mask = redundant_all > 0
        redundant_pufs = redundant_all[plot_mask]
        handshake_cyc = handshake_cyc_all[plot_mask]
        queue_cyc = queue_cyc_all[plot_mask]
        handshake_norm = handshake_cyc / baseline_h
        queue_norm = queue_cyc / baseline_q
        x_labels = [str(r) for r in redundant_pufs]
        x = np.arange(len(redundant_pufs))

        # ── Latency (normalized to 1-PUF baseline) vs redundant PUFs ───────
        fig, ax = plt.subplots(figsize=(6, 4.5))
        width = 0.38
        ax.bar(x - width / 2, handshake_norm, width=width,
               color="#2980b9", edgecolor="0.25",
               label="Avg handshake latency")
        ax.bar(x + width / 2, queue_norm, width=width,
               color="#e67e22", edgecolor="0.25",
               label="Avg queue wait")
        for xi, h, q in zip(x, handshake_norm, queue_norm):
            ax.text(xi - width / 2, h, f"{h:.2f}", ha="center", va="bottom",
                    fontsize=8, color="0.2")
            ax.text(xi + width / 2, q, f"{q:.2f}", ha="center", va="bottom",
                    fontsize=8, color="0.2")
        ax.axhline(1.0, color="0.35", lw=0.8, ls="--", alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Redundant PUFs (0 = single PUF baseline)")
        ax.set_ylabel("Latency normalized to 1-PUF baseline")
        ax.set_ylim(0, max(handshake_norm.max(), queue_norm.max()) * 1.25)
        ax.set_title("Two-chiplet optical link — latency vs redundant PUFs")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(framealpha=0.95, loc="upper right")
        fig.tight_layout()
        fig_path = out_dir / "two_chiplet_optical_link_latency.png"
        fig.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        logger.info("Latency plot saved to %s", fig_path)

        # ── Speedup vs 1-PUF baseline (x = redundant PUFs) ─────────────────
        speedup_h = np.array(
            [r["handshake_speedup_vs_baseline"] for r in results]
        )[plot_mask]
        speedup_q = np.array(
            [r["queue_speedup_vs_baseline"] for r in results]
        )[plot_mask]
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(x, speedup_h, "o-", lw=1.6, color="#2980b9",
                label="Handshake latency speedup")
        ax.plot(x, speedup_q, "s-", lw=1.6, color="#e67e22",
                label="Queue wait speedup")
        ax.axhline(1.0, color="0.35", lw=0.8, ls="--", alpha=0.7,
                   label="1-PUF baseline")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Redundant PUFs (0 = single PUF baseline)")
        ax.set_ylabel("Speedup vs 1-PUF baseline (×)")
        ax.set_title("Adding redundant PUFs removes the contention bottleneck")
        ax.grid(True, alpha=0.3)
        ax.legend(framealpha=0.95, loc="upper left")
        fig.tight_layout()
        fig_path = out_dir / "two_chiplet_optical_link_speedup.png"
        fig.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        logger.info("Speedup plot saved to %s", fig_path)
    except Exception as exc:  # pragma: no cover - matplotlib optional
        logger.warning("Plot generation skipped: %s", exc)


if __name__ == "__main__":
    main()
