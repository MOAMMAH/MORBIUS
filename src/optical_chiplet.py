"""
OpticalChiplet: traffic endpoint that runs the four-state handshake FSM:

  1. Challenge initiation (Rx -> Tx)
  2. Tx signature generation via shared switch + PUF
  3. Rx verification via shared switch + PUF
  4. Secure data transfer (Tx -> Rx)

The actual Rx chiplet entity is abstracted away; the process models the
end-to-end timing and energy from the perspective of a single Tx->Rx flow.
"""

from __future__ import annotations

import simpy

from . import puf_switch_constants as cfg
from .shared_puf_enclave import SharedSecurityEnclave
from .simulation_monitor import SimulationMonitor


class OpticalChiplet:
    def __init__(self, chiplet_id: int, enclave: SharedSecurityEnclave) -> None:
        self.chiplet_id = chiplet_id
        self.enclave = enclave

    def run_handshake_to(
        self,
        env: simpy.Environment,
        dest_chiplet_id: int,
        packet_size_bytes: int,
        monitor: SimulationMonitor,
    ):
        """
        SimPy process: run one full authenticated transfer from this chiplet
        (Tx) to dest_chiplet_id (Rx).

        All optical-link delays use:
          delay_s = optical_propagation_delay_s + (payload_bits / total_bandwidth_bps)
        where total_bandwidth_bps is derived from physical-layer parameters.
        """

        start_t = env.now
        total_queue_wait = 0.0
        total_enclave_energy = 0.0

        # --- State 1: Challenge Rx -> Tx (control packet) -----------------
        control_delay = (
            cfg.optical_propagation_delay_s
            + (cfg.control_packet_bits / cfg.total_bandwidth_bps)
        )
        yield env.timeout(control_delay)

        # --- State 2: Tx signature via shared switch + PUF ----------------
        queue_wait_2, energy_2 = yield from self.enclave.request_puf_operation(
            monitor=monitor
        )
        total_queue_wait += queue_wait_2
        total_enclave_energy += energy_2

        # MAC response Tx -> Rx (control packet)
        yield env.timeout(control_delay)

        # --- State 3: Rx verification via shared switch + PUF -------------
        queue_wait_3, energy_3 = yield from self.enclave.request_puf_operation(
            monitor=monitor
        )
        total_queue_wait += queue_wait_3
        total_enclave_energy += energy_3

        # AUTH OK Rx -> Tx (control packet)
        yield env.timeout(control_delay)

        # --- State 4: Secure data transfer Tx -> Rx -----------------------
        payload_bits = packet_size_bytes * 8
        tx_time_s = (
            cfg.optical_propagation_delay_s
            + (payload_bits / cfg.total_bandwidth_bps)
        )
        yield env.timeout(tx_time_s)
        data_transfer_energy_j = cfg.data_transfer_energy_per_bit_j * payload_bits

        # --- Record metrics -----------------------------------------------
        handshake_latency_s = env.now - start_t
        total_energy_j = total_enclave_energy + data_transfer_energy_j

        monitor.record_packet(
            handshake_latency_s=handshake_latency_s,
            queueing_delay_s=total_queue_wait,
            total_energy_j=total_energy_j,
        )

