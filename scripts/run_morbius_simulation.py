#!/usr/bin/env python3
"""
MORBIUS simulation entry point.
Runs the event-driven simulation for Low / Medium / High load, aggregates metrics,
and generates three publication-ready figures (setup latency vs load, power breakdown,
throughput efficiency vs transaction size).
"""

import sys
from pathlib import Path

# Ensure project root is on path when running as script
_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root))

import numpy as np
import simpy

from src.morbius_logging import setup_morbius_logging
from src.morbius_constants import NUM_PUFS
from src.morbius_simulation import (
    chiplet_pair_process,
    create_metrics_store,
    run_simulation,
)
from src.plotting import (
    plot_setup_latency_vs_load,
    plot_power_breakdown,
    plot_throughput_efficiency_vs_size,
)


def main():
    logger, log_path = setup_morbius_logging(output_dir=_repo_root / "outputs")
    logger.info("MORBIUS simulation started; log file: %s", log_path)

    seed = 42
    rng = np.random.default_rng(seed)
    sim_time = 1.0  # seconds of simulated time per load level
    load_levels = ["low", "medium", "high"]
    load_labels = ["Low", "Medium", "High"]

    # Per-load metrics for Plot 1
    mean_setup_latencies_us = []
    std_setup_latencies_us = []
    metrics_for_plots_2_and_3 = None  # use medium-load run for energy and throughput

    for load_level, load_label in zip(load_levels, load_labels):
        env = simpy.Environment()
        puf_resource = simpy.Resource(env, capacity=NUM_PUFS)
        metrics = create_metrics_store()
        spawn_fn = lambda e, size: chiplet_pair_process(e, size, puf_resource, metrics)
        run_simulation(env, load_level, sim_time, spawn_fn, metrics, rng=rng)

        setup_latencies_s = np.array(metrics["setup_latencies"])
        if len(setup_latencies_s) > 0:
            mean_setup_latencies_us.append(1e6 * np.mean(setup_latencies_s))
            std_setup_latencies_us.append(1e6 * np.std(setup_latencies_s))
        else:
            mean_setup_latencies_us.append(0.0)
            std_setup_latencies_us.append(0.0)

        if load_level == "medium":
            metrics_for_plots_2_and_3 = metrics

    # Use medium-load run for Plots 2 and 3; if no transactions, use first run with data
    if metrics_for_plots_2_and_3 is None or len(metrics_for_plots_2_and_3["setup_latencies"]) == 0:
        for load_level, load_label in zip(load_levels, load_labels):
            env = simpy.Environment()
            puf_resource = simpy.Resource(env, capacity=NUM_PUFS)
            metrics = create_metrics_store()
            spawn_fn = lambda e, size: chiplet_pair_process(e, size, puf_resource, metrics)
            run_simulation(env, load_level, sim_time, spawn_fn, metrics, rng=np.random.default_rng(seed + 1))
            if len(metrics["setup_latencies"]) > 0:
                metrics_for_plots_2_and_3 = metrics
                break
        else:
            metrics_for_plots_2_and_3 = create_metrics_store()

    out_dir = _repo_root / "outputs"
    out_dir.mkdir(exist_ok=True)

    plot_setup_latency_vs_load(
        load_labels,
        mean_setup_latencies_us,
        std_setup_latencies_us=std_setup_latencies_us,
        save_path=out_dir / "plot1_setup_latency_vs_load.pdf",
    )
    plt_path_1_png = out_dir / "plot1_setup_latency_vs_load.png"
    plot_setup_latency_vs_load(
        load_labels,
        mean_setup_latencies_us,
        std_setup_latencies_us=std_setup_latencies_us,
        save_path=plt_path_1_png,
    )

    total_energy_security_j = sum(metrics_for_plots_2_and_3["energy_security"])
    total_energy_data_j = sum(metrics_for_plots_2_and_3["energy_data"])
    plot_power_breakdown(
        total_energy_security_j,
        total_energy_data_j,
        save_path=out_dir / "plot2_power_breakdown.pdf",
        use_stacked_bar=True,
    )
    plot_power_breakdown(
        total_energy_security_j,
        total_energy_data_j,
        save_path=out_dir / "plot2_power_breakdown.png",
        use_stacked_bar=True,
    )

    plot_throughput_efficiency_vs_size(
        metrics_for_plots_2_and_3["throughput_records"],
        num_bins=12,
        save_path=out_dir / "plot3_throughput_efficiency_vs_size.pdf",
    )
    plot_throughput_efficiency_vs_size(
        metrics_for_plots_2_and_3["throughput_records"],
        num_bins=12,
        save_path=out_dir / "plot3_throughput_efficiency_vs_size.png",
    )

    logger.info("Simulation complete. Figures saved to %s", out_dir)
    logger.info("  Plot 1: Average setup latency vs load")
    logger.info("  Plot 2: Total energy breakdown (Security vs Data)")
    logger.info("  Plot 3: Effective throughput efficiency vs transaction size")


if __name__ == "__main__":
    main()
