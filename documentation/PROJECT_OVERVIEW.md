# MORBIUS Project – Overview

This document describes the MORBIUS codebase for future reference. The project contains **two separate SimPy discrete-event simulations** that model silicon photonic multi-chiplet systems with PUF-based authentication. They share the same repo but are independent models.

---

## 1. What MORBIUS Is

**MORBIUS** = Silicon Photonic **M**ulti-chiplet authentication architecture with a central **O**ptical/**R**esource security module. The theme is: chiplets communicate over an optical interposer; security is provided by a shared bank of Optical Physical Unclonable Functions (PUFs). Both simulations use **SimPy** for event-driven timing and **matplotlib** (and optionally pandas) for results and plots.

---

## 2. The Two Simulations

### 2.1 Simulation A: “MORBIUS” (transaction-based keying, 64 GB re-auth)

- **Purpose**: Model latency and power of a system where chiplet pairs establish session keys via a central Security Module (SM) with a **shared PUF bank**, then transmit AES-encrypted data on an optical data plane. Keys are **transaction-based**: they expire when a transmission ends or when a continuous stream exceeds a **64 GB volume threshold** (re-authentication).
- **FSM (per chiplet pair)**:
  - **S0 IDLE** → **S1 REQ_SYNC** (control-plane request, 10 ns, 5 mW) → queue for PUF → **S2 OPTICAL_MIX** (PUF key extraction 256 bit @ 180 Mbps, ~1.42 µs, 20 mW) → **S3 KEY_DIST** (AES-GCM, 20 ns, 50 mW) → **S4 KEY_VERIFY** (MAC + MRM, 15 ns, 10 mW) → **S5 SECURE_TX** (data at 100 Gbps, 2 pJ/bit). If volume &gt; 64 GB during S5 → **S6 REAUTH** (logical) then back to S1 for the next chunk.
- **Bottleneck**: One `simpy.Resource(env, capacity=4)` for the PUF bank; only 4 pairs can be in the PUF phase at once; the rest queue.
- **Workload**: Workload generator spawns transaction bursts (1 MB–200 GB, log-uniform) at Poisson arrivals; load levels Low / Medium / High (10 / 50 / 200 tps).
- **Outputs**: (1) Average setup latency vs load, (2) Energy breakdown Security vs Data, (3) Throughput efficiency vs transaction size (64 GB re-auth penalty).
- **No explicit connection network**: No (src,dst) chiplet map; no traffic matrix. Single 100 Gbps data plane; contention only at the PUF resource.

**Entry point**: `scripts/run_morbius_simulation.py` (run from repo root so `src` is importable; script adds repo root to `sys.path` at top).

**Key modules**: `src/morbius_constants.py`, `src/morbius_simulation.py`, `src/workload_generator.py`, `src/plotting.py`.

---

### 2.2 Simulation B: “Shared PUF via Optical Switch” (challenge–response handshake)

- **Purpose**: Model an optical interconnect where chiplets **do not have their own PUF**; they reach a **shared PUF core** through an **optical switch**. Each handshake is a 4-state FSM: challenge initiation → Tx signature (switch + PUF) → Rx verification (switch + PUF) → data transfer.
- **FSM (per Tx→Rx flow)**:
  - **State 1**: Challenge (Rx→Tx); control packet over optical link.
  - **State 2**: Tx requests **optical switch** then **PUF** (switch reconfig 2 ns, 0.5 nJ; PUF 50 ns, 15 nJ); then MAC Tx→Rx.
  - **State 3**: Rx requests switch then PUF; then “AUTH OK” Rx→Tx.
  - **State 4**: Secure data transfer Tx→Rx (payload).
- **Optical link**: Bandwidth is **computed dynamically**: `total_bandwidth_bps = num_wavelengths * modulation_baud_rate * bits_per_symbol` (e.g. 4 × 50 Gbaud × 2 = 400 Gbps). Every on-link message uses **propagation + serialization**: `delay_s = optical_propagation_delay_s + (payload_bits / total_bandwidth_bps)`.
- **Bottleneck**: Both the optical switch and the PUF core are `simpy.Resource` with capacity = number of PUF cores (swept 1, 2, 4, 8).
- **Workload**: Bursty: 16 chiplets; at t=0 each chiplet (as Tx) starts one handshake to a random other chiplet; fixed packet size (e.g. 4 KB).
- **Outputs**: Table of average handshake latency, average queuing delay, total system energy per PUF core count; bar chart of **queuing delay vs number of shared PUF cores**.

**Entry point**: `scripts/run_puf_switch_simulation.py` (adds repo root to `sys.path` before importing `src`).

**Key modules**: `src/puf_switch_constants.py`, `src/shared_puf_enclave.py`, `src/optical_chiplet.py`, `src/simulation_monitor.py`.

---

## 3. Relationship Between the Two

- **Simulation A (MORBIUS)** and **Simulation B (PUF switch)** do **not** call each other. They use different constants, different FSMs, and different scripts. Same repo, separate models.
---

## 4. Dependencies and Running

- **Requirements**: `simpy`, `matplotlib`, `numpy`, `pandas` (optional; used for DataFrame output in scripts). See `requirements.txt`.
- **Run from repo root** so that `src` is a package. Both run scripts insert the repo root into `sys.path` at the top; run as:
  - `python scripts/run_morbius_simulation.py`
  - `python scripts/run_puf_switch_simulation.py`
  (or `python -m scripts.run_morbius_simulation` etc. from repo root.)
- **Outputs**: Figures and CSVs go under `outputs/` (created if missing).

---

## 5. External Reference

- **docs/MARVEL_TRAFFIC_BW_LATENCY_MEMO.md**: Memo on how the older MARVEL project modeled traffic, bandwidth, and latency (traffic matrices, chiplet aggregation, lane scheduling, loss breakdown). Useful if you add traffic patterns or connection topologies to MORBIUS.
