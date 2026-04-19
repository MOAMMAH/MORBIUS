"""
MORBIUS event-driven simulation: SimPy environment, Security Module (PUF bank),
and chiplet-pair process implementing the FSM (S0–S6) with re-auth at 64 GB.
"""

import simpy

from .morbius_constants import (
    REQ_SYNC_LATENCY_S,
    REQ_SYNC_POWER_W,
    OPTICAL_MIX_LATENCY_S,
    OPTICAL_MIX_POWER_W,
    KEY_DIST_LATENCY_S,
    KEY_DIST_POWER_W,
    KEY_VERIFY_LATENCY_S,
    KEY_VERIFY_POWER_W,
    DATA_RATE_BPS,
    ENERGY_PER_BIT_J,
    VOLUME_LIMIT_BYTES,
    NUM_PUFS,
)


def _energy_j(power_w: float, time_s: float) -> float:
    """Energy in joules = power (W) * time (s)."""
    return power_w * time_s


def _run_setup_phases(env, puf_resource):
    """
    Run S1 (REQ_SYNC) -> acquire PUF -> S2 (OPTICAL_MIX) -> release -> S3 (KEY_DIST) -> S4 (KEY_VERIFY).
    Returns (setup_latency_s, queue_wait_s, energy_security_j).
    """
    t_start = env.now

    # S1 REQ_SYNC
    yield env.timeout(REQ_SYNC_LATENCY_S)
    e_s1 = _energy_j(REQ_SYNC_POWER_W, REQ_SYNC_LATENCY_S)

    # Request PUF (queue wait), hold only during S2 OPTICAL_MIX, then release before S3
    t_before_puf = env.now
    with puf_resource.request() as req:
        yield req
        queue_wait_s = env.now - t_before_puf
        yield env.timeout(OPTICAL_MIX_LATENCY_S)
        e_s2 = _energy_j(OPTICAL_MIX_POWER_W, OPTICAL_MIX_LATENCY_S)

    # S3 KEY_DIST (PUF released)
    yield env.timeout(KEY_DIST_LATENCY_S)
    e_s3 = _energy_j(KEY_DIST_POWER_W, KEY_DIST_LATENCY_S)

    # S4 KEY_VERIFY
    yield env.timeout(KEY_VERIFY_LATENCY_S)
    e_s4 = _energy_j(KEY_VERIFY_POWER_W, KEY_VERIFY_LATENCY_S)

    setup_latency_s = env.now - t_start
    energy_security_j = e_s1 + e_s2 + e_s3 + e_s4
    return setup_latency_s, queue_wait_s, energy_security_j


def chiplet_pair_process(env, size_bytes: int, puf_resource: simpy.Resource, metrics: dict):
    """
    One transaction: run FSM S0 -> S1 -> ... -> S5; if volume exceeds max_volume_bytes GB,
    transition to S6 (REAUTH) and re-run S1–S4 then continue S5.
    """
    total_setup_latency_s = 0.0
    total_queue_wait_s = 0.0
    total_energy_security_j = 0.0
    total_energy_data_j = 0.0
    total_tx_time_s = 0.0
    remaining_bytes = size_bytes

    while remaining_bytes > 0:
        chunk_bytes = min(remaining_bytes, VOLUME_LIMIT_BYTES)
        chunk_bits = chunk_bytes * 8

        # Run setup (S1–S4) for this chunk
        setup_latency_s, queue_wait_s, energy_security_j = yield from _run_setup_phases(
            env, puf_resource
        )
        total_setup_latency_s += setup_latency_s
        total_queue_wait_s += queue_wait_s
        total_energy_security_j += energy_security_j

        # S5 SECURE_TX: transmit chunk
        tx_time_s = chunk_bits / DATA_RATE_BPS
        yield env.timeout(tx_time_s)
        total_tx_time_s += tx_time_s
        total_energy_data_j += ENERGY_PER_BIT_J * chunk_bits
        remaining_bytes -= chunk_bytes

    # Record per-transaction metrics
    metrics["setup_latencies"].append(total_setup_latency_s)
    metrics["queue_waits"].append(total_queue_wait_s)
    metrics["energy_security"].append(total_energy_security_j)
    metrics["energy_data"].append(total_energy_data_j)
    metrics["throughput_records"].append({
        "size_bytes": size_bytes,
        "setup_time_s": total_setup_latency_s,
        "tx_time_s": total_tx_time_s,
    })


def create_metrics_store():
    """Return a dict to collect per-run metrics."""
    return {
        "setup_latencies": [],
        "queue_waits": [],
        "energy_security": [],
        "energy_data": [],
        "throughput_records": [],
    }


def run_simulation(env, load_level: str, sim_time: float, spawn_fn, metrics: dict, rng=None):
    """
    Start the workload generator process and run until sim_time.
    spawn_fn(env, size_bytes) must start chiplet_pair_process and return the generator.
    rng: optional numpy random Generator for reproducible workload (e.g. np.random.default_rng(seed)).
    """
    from .workload_generator import generate_transactions
    import numpy as np
    if rng is None:
        rng = np.random.default_rng()
    gen = generate_transactions(env, load_level, sim_time, spawn_fn, rng)
    env.process(gen)
    env.run(until=sim_time)
    return metrics
