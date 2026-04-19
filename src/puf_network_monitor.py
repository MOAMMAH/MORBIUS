"""
PUFNetworkMonitor: event-level metrics for the PUF tree network simulation.

Collected per session:
  - src/dst chiplet IDs
  - PUF node that served the session
  - queue wait time at the PUF
  - handshake latency (challenge → key verified)
  - data transfer latency
  - total end-to-end latency
  - energy breakdown (PUF, data transfer)
  - key Hamming distance (intra-session mismatch metric)
  - whether authentication succeeded

Aggregated summaries and optional pandas export included.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


@dataclass
class SessionRecord:
    src_chiplet: int
    dst_chiplet: int
    puf_node_id: str
    queue_wait_s: float
    handshake_latency_s: float
    data_transfer_latency_s: float
    end_to_end_latency_s: float
    puf_energy_j: float
    data_energy_j: float
    key_hamming_fraction: float
    auth_success: bool
    start_time_s: float


@dataclass
class PUFSessionEvent:
    node_id: str
    queue_wait_s: float
    energy_j: float


class PUFNetworkMonitor:
    """Collects and aggregates simulation events."""

    def __init__(self) -> None:
        self._sessions: List[SessionRecord] = []
        self._puf_events: List[PUFSessionEvent] = []

    # ------------------------------------------------------------------
    # Record APIs (called from SimPy processes)
    # ------------------------------------------------------------------

    def record_session(
        self,
        src_chiplet: int,
        dst_chiplet: int,
        puf_node_id: str,
        queue_wait_s: float,
        handshake_latency_s: float,
        data_transfer_latency_s: float,
        end_to_end_latency_s: float,
        puf_energy_j: float,
        data_energy_j: float,
        key_hamming_fraction: float,
        auth_success: bool,
        start_time_s: float,
    ) -> None:
        self._sessions.append(
            SessionRecord(
                src_chiplet=src_chiplet,
                dst_chiplet=dst_chiplet,
                puf_node_id=puf_node_id,
                queue_wait_s=queue_wait_s,
                handshake_latency_s=handshake_latency_s,
                data_transfer_latency_s=data_transfer_latency_s,
                end_to_end_latency_s=end_to_end_latency_s,
                puf_energy_j=puf_energy_j,
                data_energy_j=data_energy_j,
                key_hamming_fraction=key_hamming_fraction,
                auth_success=auth_success,
                start_time_s=start_time_s,
            )
        )

    def record_puf_session(
        self,
        node_id: str,
        queue_wait_s: float,
        energy_j: float,
    ) -> None:
        self._puf_events.append(
            PUFSessionEvent(node_id=node_id, queue_wait_s=queue_wait_s, energy_j=energy_j)
        )

    # ------------------------------------------------------------------
    # Summary APIs
    # ------------------------------------------------------------------

    def get_summary(self) -> Dict[str, Any]:
        n = len(self._sessions)
        if n == 0:
            return {
                "n_sessions": 0,
                "auth_success_rate": 0.0,
                "avg_end_to_end_latency_s": 0.0,
                "avg_handshake_latency_s": 0.0,
                "avg_queue_wait_s": 0.0,
                "avg_data_transfer_latency_s": 0.0,
                "avg_puf_energy_j": 0.0,
                "avg_data_energy_j": 0.0,
                "total_energy_j": 0.0,
                "avg_key_hamming_fraction": 0.0,
            }

        def _avg(attr):
            return sum(getattr(r, attr) for r in self._sessions) / n

        n_success = sum(1 for r in self._sessions if r.auth_success)

        return {
            "n_sessions": n,
            "auth_success_rate": n_success / n,
            "avg_end_to_end_latency_s": _avg("end_to_end_latency_s"),
            "avg_handshake_latency_s": _avg("handshake_latency_s"),
            "avg_queue_wait_s": _avg("queue_wait_s"),
            "avg_data_transfer_latency_s": _avg("data_transfer_latency_s"),
            "avg_puf_energy_j": _avg("puf_energy_j"),
            "avg_data_energy_j": _avg("data_energy_j"),
            "total_energy_j": sum(r.puf_energy_j + r.data_energy_j for r in self._sessions),
            "avg_key_hamming_fraction": _avg("key_hamming_fraction"),
        }

    def per_puf_node_summary(self) -> Dict[str, Dict[str, Any]]:
        """Breakdown of sessions and latency per PUF node."""
        by_node: Dict[str, List[SessionRecord]] = {}
        for r in self._sessions:
            by_node.setdefault(r.puf_node_id, []).append(r)

        result = {}
        for node_id, records in by_node.items():
            n = len(records)
            result[node_id] = {
                "n_sessions": n,
                "avg_queue_wait_s": sum(r.queue_wait_s for r in records) / n,
                "avg_handshake_latency_s": sum(r.handshake_latency_s for r in records) / n,
                "total_energy_j": sum(r.puf_energy_j for r in records),
            }
        return result

    def to_dataframe(self):
        """Return pandas DataFrame of all session records (if pandas available)."""
        try:
            import pandas as pd  # type: ignore
        except ImportError:
            return None
        data = [
            {
                "src": r.src_chiplet,
                "dst": r.dst_chiplet,
                "puf_node": r.puf_node_id,
                "queue_wait_s": r.queue_wait_s,
                "handshake_latency_s": r.handshake_latency_s,
                "data_transfer_latency_s": r.data_transfer_latency_s,
                "end_to_end_latency_s": r.end_to_end_latency_s,
                "puf_energy_j": r.puf_energy_j,
                "data_energy_j": r.data_energy_j,
                "key_hamming_fraction": r.key_hamming_fraction,
                "auth_success": r.auth_success,
                "start_time_s": r.start_time_s,
            }
            for r in self._sessions
        ]
        return pd.DataFrame(data)

    def __len__(self) -> int:
        return len(self._sessions)
