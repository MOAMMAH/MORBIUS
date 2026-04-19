"""
MORBIUS workload generator: transaction bursts and inter-arrival times.
Supports Low / Medium / High load via mean arrival rate; transaction sizes
from 1 MB to 200 GB (log-uniform) so some exceed the 64 GB re-auth threshold.
"""

import numpy as np

from .morbius_constants import (
    LOAD_LOW_TPS,
    LOAD_MEDIUM_TPS,
    LOAD_HIGH_TPS,
    MIN_TX_SIZE_BYTES,
    MAX_TX_SIZE_BYTES,
)


# Load level name -> mean arrival rate (transactions per second)
LOAD_LEVELS = {
    "low": LOAD_LOW_TPS,
    "medium": LOAD_MEDIUM_TPS,
    "high": LOAD_HIGH_TPS,
}


def get_arrival_rate_tps(load_level: str) -> float:
    """Return mean arrival rate (transactions per second) for the given load level."""
    return LOAD_LEVELS[load_level.lower()]


def sample_transaction_size(rng: np.random.Generator) -> int:
    """
    Sample transaction size in bytes from log-uniform distribution in [1 MB, 200 GB].
    Ensures a non-trivial fraction of transactions exceed 64 GB.
    """
    log_min = np.log(MIN_TX_SIZE_BYTES)
    log_max = np.log(MAX_TX_SIZE_BYTES)
    log_size = rng.uniform(log_min, log_max)
    return int(np.exp(log_size))


def sample_inter_arrival(rng: np.random.Generator, mean_tps: float) -> float:
    """Exponential inter-arrival time (seconds) for given mean rate (tps)."""
    return rng.exponential(1.0 / mean_tps)


def generate_transactions(env, load_level: str, sim_time: float, spawn_fn, rng: np.random.Generator):
    """
    SimPy process: generate transaction arrivals until sim_time.
    At each arrival, spawn the chiplet-pair process via spawn_fn(env, size_bytes).
    """
    mean_tps = get_arrival_rate_tps(load_level)
    while True:
        inter_arrival = sample_inter_arrival(rng, mean_tps)
        yield env.timeout(inter_arrival)
        if env.now >= sim_time:
            break
        size_bytes = sample_transaction_size(rng)
        env.process(spawn_fn(env, size_bytes))
