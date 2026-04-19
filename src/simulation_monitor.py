"""
SimulationMonitor: collects per-packet latency, queuing delay, and energy
statistics for the shared PUF + optical switch DES.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class PacketRecord:
    handshake_latency_s: float
    queueing_delay_s: float
    total_energy_j: float


class SimulationMonitor:
    def __init__(self) -> None:
        self._packets: List[PacketRecord] = []
        self._contention_events: List[Dict[str, float]] = []

    # Packet-level API -----------------------------------------------------

    def record_packet(
        self,
        handshake_latency_s: float,
        queueing_delay_s: float,
        total_energy_j: float,
    ) -> None:
        self._packets.append(
            PacketRecord(
                handshake_latency_s=handshake_latency_s,
                queueing_delay_s=queueing_delay_s,
                total_energy_j=total_energy_j,
            )
        )

    # Optional, for fine-grain diagnostics --------------------------------

    def record_contention(self, queue_wait_s: float, energy_j: float) -> None:
        """Record a single switch+PUF operation's contention and energy."""
        self._contention_events.append(
            {"queue_wait_s": queue_wait_s, "energy_j": energy_j}
        )

    # Summary API ---------------------------------------------------------

    def get_summary(self) -> Dict[str, float]:
        """
        Return aggregate metrics for the run:
          - avg_handshake_latency_s
          - avg_queueing_delay_s
          - total_system_energy_j
        """
        if not self._packets:
            return {
                "avg_handshake_latency_s": 0.0,
                "avg_queueing_delay_s": 0.0,
                "total_system_energy_j": 0.0,
            }

        n = len(self._packets)
        sum_lat = sum(p.handshake_latency_s for p in self._packets)
        sum_q = sum(p.queueing_delay_s for p in self._packets)
        sum_e = sum(p.total_energy_j for p in self._packets)

        return {
            "avg_handshake_latency_s": sum_lat / n,
            "avg_queueing_delay_s": sum_q / n,
            "total_system_energy_j": sum_e,
        }

    def to_dataframe(self):
        """Return a pandas DataFrame of per-packet stats (if pandas available)."""
        try:
            import pandas as pd  # type: ignore
        except Exception:  # pragma: no cover - optional dependency
            return None

        data = [
            {
                "handshake_latency_s": p.handshake_latency_s,
                "queueing_delay_s": p.queueing_delay_s,
                "total_energy_j": p.total_energy_j,
            }
            for p in self._packets
        ]
        return pd.DataFrame(data)

