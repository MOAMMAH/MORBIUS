"""
Publication-ready plots for MORBIUS simulation results.
IEEE-style axes labels; figures suitable for inclusion in academic papers.
"""

import matplotlib.pyplot as plt
import numpy as np

from .morbius_constants import DATA_RATE_BPS, VOLUME_LIMIT_BYTES


def _configure_axes(ax, fontsize=11):
    """Apply consistent IEEE-style axis and tick formatting."""
    ax.tick_params(axis="both", labelsize=fontsize)
    ax.xaxis.get_offset_text().set_fontsize(fontsize)
    ax.yaxis.get_offset_text().set_fontsize(fontsize)


def plot_setup_latency_vs_load(
    load_labels,
    mean_setup_latencies_us,
    std_setup_latencies_us=None,
    save_path=None,
):
    """
    Plot 1: Average setup latency (μs) vs network load / arrival rate.
    load_labels: list of str (e.g. ['Low', 'Medium', 'High'])
    mean_setup_latencies_us: list of float (one per load)
    std_setup_latencies_us: optional list of float for error bars
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(len(load_labels))
    if std_setup_latencies_us is not None:
        ax.bar(x, mean_setup_latencies_us, yerr=std_setup_latencies_us, capsize=4)
    else:
        ax.bar(x, mean_setup_latencies_us)
    ax.set_xticks(x)
    ax.set_xticklabels(load_labels)
    ax.set_xlabel("Network load (arrival rate)", fontsize=12)
    ax.set_ylabel("Average setup latency (μs)", fontsize=12)
    ax.set_title("Setup Latency vs. Load (PUF queueing at high load)")
    _configure_axes(ax)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_power_breakdown(
    total_energy_security_j,
    total_energy_data_j,
    save_path=None,
    use_stacked_bar=True,
):
    """
    Plot 2: Total energy breakdown — Security (S1–S4) vs Data transmission (S5).
    Can render as pie chart or stacked bar. Uses total energy (J).
    """
    if use_stacked_bar:
        fig, ax = plt.subplots(figsize=(5, 4))
        labels = ["Security (key establishment)", "Data (optical TX)"]
        values = [total_energy_security_j, total_energy_data_j]
        colors = ["#2e86ab", "#a23b72"]
        left = 0
        for i, (label, val) in enumerate(zip(labels, values)):
            ax.barh(0, val, left=left, height=0.5, label=label, color=colors[i])
            left += val
        ax.set_xlabel("Total energy (J)", fontsize=12)
        ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=10)
        ax.set_title("Power Consumption Breakdown")
        _configure_axes(ax)
    else:
        fig, ax = plt.subplots(figsize=(5, 4))
        labels = ["Security (key establishment)", "Data (optical TX)"]
        values = [total_energy_security_j, total_energy_data_j]
        colors = ["#2e86ab", "#a23b72"]
        wedges, texts, autotexts = ax.pie(values, labels=labels, autopct="%1.1f%%", colors=colors)
        for t in texts:
            t.set_fontsize(11)
        ax.set_title("Total Energy Breakdown")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_throughput_efficiency_vs_size(
    throughput_records,
    num_bins=12,
    save_path=None,
):
    """
    Plot 3: Effective throughput efficiency (Y) vs transaction size (X, log scale).
    throughput_records: list of dicts with keys size_bytes, setup_time_s, tx_time_s.
    Efficiency = (payload_size_bits / (setup_time_s + tx_time_s)) / DATA_RATE_BPS.
    Bins transaction sizes; marks 64 GB re-auth threshold.
    """
    if not throughput_records:
        return
    sizes = np.array([r["size_bytes"] for r in throughput_records])
    setup_t = np.array([r["setup_time_s"] for r in throughput_records])
    tx_t = np.array([r["tx_time_s"] for r in throughput_records])
    total_t = setup_t + tx_t
    payload_bits = sizes * 8
    effective_bps = np.where(total_t > 0, payload_bits / total_t, 0)
    efficiency = effective_bps / DATA_RATE_BPS  # fraction of line rate

    log_sizes = np.log(sizes)
    log_min, log_max = log_sizes.min(), log_sizes.max()
    edges = np.exp(np.linspace(log_min, log_max, num_bins + 1))
    bin_indices = np.searchsorted(edges[1:], sizes)
    bin_indices = np.clip(bin_indices, 0, num_bins - 1)

    bin_centers = np.sqrt(edges[:-1] * edges[1:])
    bin_eff_means = np.zeros(num_bins)
    bin_eff_stds = np.zeros(num_bins)
    for b in range(num_bins):
        mask = bin_indices == b
        if mask.any():
            bin_eff_means[b] = np.mean(efficiency[mask])
            bin_eff_stds[b] = np.std(efficiency[mask]) if mask.sum() > 1 else 0
        else:
            bin_eff_means[b] = np.nan
            bin_eff_stds[b] = np.nan

    valid = ~np.isnan(bin_eff_means)
    bin_centers = bin_centers[valid]
    bin_eff_means = bin_eff_means[valid]
    bin_eff_stds = bin_eff_stds[valid]

    fig, ax = plt.subplots(figsize=(6, 4))
    x_mb = bin_centers / (1024**2)
    ax.semilogx(x_mb, bin_eff_means * 100, "o-", linewidth=2, markersize=6)
    if np.any(bin_eff_stds > 0):
        ax.fill_between(
            x_mb,
            (bin_eff_means - bin_eff_stds) * 100,
            (bin_eff_means + bin_eff_stds) * 100,
            alpha=0.2,
        )
    ax.axvline(VOLUME_LIMIT_BYTES / (1024**2), color="gray", linestyle="--", label="64 GB re-auth threshold")
    ax.set_xlabel("Transaction size (MB)", fontsize=12)
    ax.set_ylabel("Effective throughput efficiency (%)", fontsize=12)
    ax.set_title("Throughput Efficiency vs. Transaction Size (64 GB penalty)")
    ax.legend(fontsize=10)
    _configure_axes(ax)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
