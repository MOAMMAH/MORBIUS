"""
SharedSecurityEnclave: models a shared optical switch and a bank of PUF cores
used for authentication. Both are contended SimPy resources.
"""

from __future__ import annotations

import simpy

from . import puf_switch_constants as cfg


class SharedSecurityEnclave:
    """
    Encapsulates the shared optical switch and PUF cores.

    The optical switch and PUF cores are each modeled as a SimPy Resource
    with capacity = num_puf_cores. A PUF operation requires:
      - acquiring the switch, paying reconfiguration time and energy
      - acquiring a PUF core, paying processing time and energy
    """

    def __init__(self, env: simpy.Environment, num_puf_cores: int) -> None:
        self.env = env
        self.num_puf_cores = num_puf_cores
        self.optical_switch = simpy.Resource(env, capacity=num_puf_cores)
        self.puf_cores = simpy.Resource(env, capacity=num_puf_cores)

    def request_puf_operation(self, monitor=None):
        """
        Generator: perform a single switch + PUF operation.

        Returns (queue_wait_s, energy_j) where:
          - queue_wait_s is the total time spent waiting for switch + PUF
          - energy_j is the sum of switch and PUF energies for this operation
        """

        env = self.env

        # Switch contention and reconfiguration
        t0 = env.now
        with self.optical_switch.request() as req_sw:
            yield req_sw
            queue_wait_switch = env.now - t0
            # Switch reconfiguration time
            yield env.timeout(cfg.switch_reconfig_time_s)
            switch_energy = cfg.switch_energy_j

        # PUF contention and processing
        t1 = env.now
        with self.puf_cores.request() as req_puf:
            yield req_puf
            queue_wait_puf = env.now - t1
            yield env.timeout(cfg.puf_processing_time_s)
            puf_energy = cfg.puf_energy_j

        total_queue_wait = queue_wait_switch + queue_wait_puf
        total_energy = switch_energy + puf_energy

        if monitor is not None:
            # Optional fine-grain logging
            monitor.record_contention(total_queue_wait, total_energy)

        return total_queue_wait, total_energy

