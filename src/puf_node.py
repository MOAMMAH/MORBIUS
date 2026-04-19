"""
PUFNode: SimPy resource wrapping one physical SiPhPUFModel.

Models contention for concurrent sessions:
  - Multiple chiplet pairs may queue to use the same PUF.
  - Each session occupies the PUF for key_gen_latency_s.
  - Returns (queue_wait_s, key_pair_dict, energy_j) to the caller.

Energy model:
  E = laser_power_w * key_gen_latency_s  (optical readout energy)
  + puf_static_energy_j                  (fixed per-session overhead)
"""

from __future__ import annotations

from typing import Optional, Tuple

import simpy

from .siph_puf_model import SiPhPUFModel

# Physical constants (can be overridden per-node)
DEFAULT_LASER_POWER_W = 5e-3       # 5 mW optical readout power
DEFAULT_STATIC_ENERGY_J = 1e-12    # 1 pJ fixed overhead per session


class PUFNode:
    """
    One PUF node in the network tree.

    Parameters
    ----------
    env : simpy.Environment
    node_id : str
        Unique identifier (e.g. "puf_0", "puf_1_2").
    puf_model : SiPhPUFModel
        Underlying physical model (shared if multiple nodes use same device params,
        or unique per node for device-mismatch studies).
    capacity : int
        Parallel sessions this PUF can serve (optical switch ports).
    laser_power_w : float
    static_energy_j : float
    """

    def __init__(
        self,
        env: simpy.Environment,
        node_id: str,
        puf_model: SiPhPUFModel,
        capacity: int = 1,
        laser_power_w: float = DEFAULT_LASER_POWER_W,
        static_energy_j: float = DEFAULT_STATIC_ENERGY_J,
    ) -> None:
        self.env = env
        self.node_id = node_id
        self.puf_model = puf_model
        self.laser_power_w = laser_power_w
        self.static_energy_j = static_energy_j

        self._resource = simpy.Resource(env, capacity=capacity)

        # Metrics
        self.total_sessions: int = 0
        self.total_queue_wait_s: float = 0.0
        self.total_energy_j: float = 0.0

    # ------------------------------------------------------------------
    # SimPy generator: request PUF for one authenticated session
    # ------------------------------------------------------------------

    def request_session(
        self,
        monitor=None,
        seeds_per_channel: Optional[list] = None,
    ):
        """
        SimPy generator.  Yields until the PUF is available, then performs
        key generation and returns (queue_wait_s, key_pair_dict, energy_j).

        Usage in a SimPy process::

            q_wait, keys, energy = yield from node.request_session(monitor)
        """
        t_arrive = self.env.now

        with self._resource.request() as req:
            yield req
            queue_wait_s = self.env.now - t_arrive

            # Key generation occupies PUF for key_gen_latency_s
            yield self.env.timeout(self.puf_model.key_gen_latency_s)

            # Compute keys (cheap after H_drop pre-computation)
            keys = self.puf_model.generate_key_pair(seeds_per_channel)

            energy_j = (
                self.laser_power_w * self.puf_model.key_gen_latency_s
                + self.static_energy_j
            )

        # Update node-level metrics
        self.total_sessions += 1
        self.total_queue_wait_s += queue_wait_s
        self.total_energy_j += energy_j

        if monitor is not None:
            monitor.record_puf_session(
                node_id=self.node_id,
                queue_wait_s=queue_wait_s,
                energy_j=energy_j,
            )

        return queue_wait_s, keys, energy_j

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def utilization(self) -> float:
        """Fraction of time the PUF resource was busy (approx)."""
        if self.total_sessions == 0:
            return 0.0
        busy_time = self.total_sessions * self.puf_model.key_gen_latency_s
        elapsed = float(self.env.now) if float(self.env.now) > 0 else 1.0
        return min(1.0, busy_time / elapsed)

    def get_stats(self) -> dict:
        avg_wait = (
            self.total_queue_wait_s / self.total_sessions
            if self.total_sessions > 0
            else 0.0
        )
        return {
            "node_id": self.node_id,
            "total_sessions": self.total_sessions,
            "avg_queue_wait_s": avg_wait,
            "total_energy_j": self.total_energy_j,
        }

    def __repr__(self) -> str:
        return f"PUFNode(id={self.node_id!r}, sessions={self.total_sessions})"
