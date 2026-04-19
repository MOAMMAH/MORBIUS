"""
PUFChipletAgent: SimPy process modelling a chiplet that authenticates and
communicates with another chiplet through the PUF tree network.

Four-state FSM (mirrors optical_chiplet.py but uses physical PUF timing):
  S1 CHALLENGE  – Rx sends challenge to Tx (control packet propagation delay)
  S2 PUF_SIGN   – Tx queries PUF node (LCA in tree), gets key_A
  S3 PUF_VERIFY – Rx queries same PUF node, gets key_B, compares with key_A
  S4 DATA_TX    – Authenticated data transfer Tx → Rx

Physical-layer parameters are taken from src/morbius_constants.py defaults
but can be overridden per agent.
"""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import simpy

from .puf_network_monitor import PUFNetworkMonitor

if TYPE_CHECKING:
    from .puf_tree_network import PUFTreeNetwork

# Physical-layer defaults (override via constructor kwargs)
_OPTICAL_PROP_DELAY_S = 10e-12      # 10 ps chip-to-chip propagation
_CONTROL_PACKET_BITS = 128          # challenge / MAC packet size
_DATA_BANDWIDTH_BPS = 100e9         # 100 Gbps WDM aggregate
_DATA_ENERGY_PER_BIT_J = 2e-12     # 2 pJ/bit


class PUFChipletAgent:
    """
    Represents one chiplet endpoint.

    Parameters
    ----------
    chiplet_id : int
    network : PUFTreeNetwork
        The tree network this chiplet belongs to.
    prop_delay_s : float
        One-way optical propagation delay between chiplets.
    control_packet_bits : int
        Size of challenge/ACK control packets.
    data_bandwidth_bps : float
        Aggregate WDM data bandwidth.
    data_energy_per_bit_j : float
        Energy cost per transmitted data bit.
    """

    def __init__(
        self,
        chiplet_id: int,
        network: "PUFTreeNetwork",
        prop_delay_s: float = _OPTICAL_PROP_DELAY_S,
        control_packet_bits: int = _CONTROL_PACKET_BITS,
        data_bandwidth_bps: float = _DATA_BANDWIDTH_BPS,
        data_energy_per_bit_j: float = _DATA_ENERGY_PER_BIT_J,
    ) -> None:
        self.chiplet_id = chiplet_id
        self.network = network
        self.prop_delay_s = prop_delay_s
        self.control_packet_bits = control_packet_bits
        self.data_bandwidth_bps = data_bandwidth_bps
        self.data_energy_per_bit_j = data_energy_per_bit_j

        self._control_link_delay_s: float = (
            prop_delay_s + control_packet_bits / data_bandwidth_bps
        )

    # ------------------------------------------------------------------
    # Main SimPy process
    # ------------------------------------------------------------------

    def run_authenticated_transfer(
        self,
        env: simpy.Environment,
        dst_chiplet_id: int,
        payload_bytes: int,
        monitor: PUFNetworkMonitor,
        seeds_per_channel: Optional[list] = None,
    ):
        """
        SimPy generator: authenticated data transfer from self → dst_chiplet_id.

        Records one SessionRecord in monitor on completion.
        """
        start_t = env.now
        src = self.chiplet_id
        dst = dst_chiplet_id

        # Route: find PUF node for this pair
        puf_node = self.network.route(src, dst)

        # ── S1: CHALLENGE  (Rx → Tx, control packet) ──────────────────
        yield env.timeout(self._control_link_delay_s)

        # ── S2: PUF_SIGN  (Tx acquires PUF, gets key_A) ───────────────
        t_hs_start = env.now
        q_wait, keys, puf_energy = yield from puf_node.request_session(
            monitor=monitor,
            seeds_per_channel=seeds_per_channel,
        )

        # ── S3: PUF_VERIFY  (Rx checks key_B vs key_A) ────────────────
        # MAC response Tx → Rx
        yield env.timeout(self._control_link_delay_s)

        # Rx calls same PUF to verify.  In the model the key is already
        # computed; we model the re-query latency and energy.
        q_wait_v, keys_v, puf_energy_v = yield from puf_node.request_session(
            monitor=monitor,
            seeds_per_channel=seeds_per_channel,
        )

        # Auth check: compare SHA-256 digests
        auth_ok = puf_node.puf_model.verify_key(
            keys["key_chip_a"], keys_v["key_chip_a"]
        )

        # AUTH-OK → Tx
        yield env.timeout(self._control_link_delay_s)

        t_hs_end = env.now
        handshake_latency_s = t_hs_end - t_hs_start
        total_puf_energy = puf_energy + puf_energy_v
        total_queue_wait = q_wait + q_wait_v

        # ── S4: DATA_TX (Tx → Rx) ─────────────────────────────────────
        payload_bits = payload_bytes * 8
        data_tx_latency_s = (
            self.prop_delay_s + payload_bits / self.data_bandwidth_bps
        )
        yield env.timeout(data_tx_latency_s)

        data_energy_j = self.data_energy_per_bit_j * payload_bits

        # ── Record ────────────────────────────────────────────────────
        end_to_end_s = env.now - start_t
        monitor.record_session(
            src_chiplet=src,
            dst_chiplet=dst,
            puf_node_id=puf_node.node_id,
            queue_wait_s=total_queue_wait,
            handshake_latency_s=handshake_latency_s,
            data_transfer_latency_s=data_tx_latency_s,
            end_to_end_latency_s=end_to_end_s,
            puf_energy_j=total_puf_energy,
            data_energy_j=data_energy_j,
            key_hamming_fraction=keys["fingerprint_hamming_fraction"],
            auth_success=auth_ok,
            start_time_s=start_t,
        )

    def __repr__(self) -> str:
        return f"PUFChipletAgent(id={self.chiplet_id})"
