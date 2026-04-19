# MORBIUS – File Reference

Quick reference for every relevant file: what it is and how it fits into the two simulations. Use this to know where to change constants, add metrics, or extend behavior.

---

## Root


| File               | Purpose                                                 |
| ------------------ | ------------------------------------------------------- |
| `requirements.txt` | Dependencies: `simpy`, `matplotlib`, `numpy`, `pandas`. |
| `readme.md`        | Project readme (currently minimal).                     |


---

## `src/` – Core simulation code

### Simulation A: MORBIUS (transaction-based keying)


| File                      | Purpose                                                                                                                                                                                                                                                                                                         |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **morbius_constants.py**  | All numeric constants for the MORBIUS FSM: S1–S4 latencies (s) and powers (W), S5 data rate (100 Gbps) and energy per bit, 64 GB volume limit, number of PUFs (4), chiplets (16), workload size bounds (1 MB–200 GB), load levels (Low/Medium/High tps). Single source of truth for that simulation.            |
| **morbius_simulation.py** | SimPy logic: `_run_setup_phases()` (S1→PUF request→S2→release→S3→S4), `chiplet_pair_process()` (loop: setup then S5 in 64 GB chunks; record setup latency, queue wait, security/data energy, throughput record). `create_metrics_store()`, `run_simulation()` (starts workload generator, runs until sim_time). |
| **workload_generator.py** | Poisson arrival process: `generate_transactions(env, load_level, sim_time, spawn_fn, rng)`; at each arrival spawns `spawn_fn(env, size_bytes)`. Transaction sizes log-uniform in [1 MB, 200 GB]. Load level = mean tps (low/medium/high).                                                                       |
| **plotting.py**           | Three plot functions for MORBIUS: (1) setup latency vs load (bar), (2) power breakdown Security vs Data (stacked bar or pie), (3) throughput efficiency vs transaction size (log-x, 64 GB threshold line). IEEE-style labels; optional save path.                                                               |


### Simulation B: Shared PUF via optical switch


| File                        | Purpose                                                                                                                                                                                                                                                                                                                                                                                                           |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **puf_switch_constants.py** | Constants for the PUF-switch DES: switch reconfig time (2 ns) and energy (0.5 nJ), PUF processing time (50 ns) and energy (15 nJ), num_chiplets (16). Optical: num_wavelengths, modulation_baud_rate, bits_per_symbol, optical_propagation_delay_s, control_packet_bits (256), data_transfer_energy_per_bit_j. **Computed**: `total_bandwidth_bps = num_wavelengths * modulation_baud_rate * bits_per_symbol`.    |
| **shared_puf_enclave.py**   | Class `SharedSecurityEnclave(env, num_puf_cores)`: two SimPy resources `optical_switch` and `puf_cores` (capacity = num_puf_cores). `request_puf_operation(monitor)` acquires switch → reconfig timeout → acquires PUF → processing timeout → returns (queue_wait_s, energy_j).                                                                                                                                   |
| **optical_chiplet.py**      | Class `OpticalChiplet(chiplet_id, enclave)`. `run_handshake_to(env, dest_chiplet_id, packet_size_bytes, monitor)`: 4-state FSM; control messages use propagation + (control_packet_bits / total_bandwidth_bps); State 4 uses propagation + (payload_bits / total_bandwidth_bps); data energy = data_transfer_energy_per_bit_j * payload_bits. Records handshake latency, queueing delay, total energy in monitor. |
| **simulation_monitor.py**   | Class `SimulationMonitor`: `record_packet(handshake_latency_s, queueing_delay_s, total_energy_j)`, optional `record_contention()`, `get_summary()` (avg handshake latency, avg queueing delay, total system energy), optional `to_dataframe()`.                                                                                                                                                                   |


### Shared

| File | Purpose |
|------|--------|
| **__init__.py** | Makes `src` a package so `from src.xxx import` works when repo root is on `sys.path`. |
| **morbius_logging.py** | Logging setup for runs: `setup_morbius_logging(output_dir)` returns logger and log path; used by both run scripts. |


---

## `scripts/` – Entry points


| File                             | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **run_morbius_simulation.py**    | Adds repo root to `sys.path`, then: for each load (low/medium/high) runs SimPy with workload generator and PUF resource, collects setup latencies; uses medium-load run for energy and throughput; calls plotting for (1) setup latency vs load, (2) power breakdown, (3) throughput efficiency vs size. Saves figures under `outputs/`.                                                                                                  |
| **run_puf_switch_simulation.py** | Adds repo root to `sys.path` first (so `src` imports work when run as script). Sweeps num_puf_cores in [1,2,4,8]; for each, creates env, enclave, monitor, 16 OpticalChiplets; at t=0 spawns one handshake per chiplet to random other chiplet; runs env; collects summary. Prints table (or pandas DataFrame); plots bar chart “Average queuing delay vs Number of shared PUF cores”, saves to `outputs/puf_cores_vs_queuing_delay.png`. |


---

## `outputs/`

Generated by the scripts (created if missing):

- From **run_morbius_simulation.py**: `plot1_setup_latency_vs_load.pdf/.png`, `plot2_power_breakdown.pdf/.png`, `plot3_throughput_efficiency_vs_size.pdf/.png`.
- From **run_puf_switch_simulation.py**: `puf_cores_vs_queuing_delay.png`.

---

## `docs/`


| File                                  | Purpose                                                                                                                                                                                                                      |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **MARVEL_TRAFFIC_BW_LATENCY_MEMO.md** | Memo from MARVEL project: traffic matrices, between-chiplet aggregation, lane/BW modeling, latency/energy formulas, plotting conventions. For reusing similar patterns in MORBIUS (e.g. (src,dst) traffic, connection maps). |


---

## `tests/`


| File                         | Purpose                                                                                                           |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| **latency_and_energy.ipynb** | Jupyter notebook (existing); may contain exploratory or older analysis. Not required by the two main simulations. |


---

## `documentation/` (this folder)


| File                    | Purpose                                                                                         |
| ----------------------- | ----------------------------------------------------------------------------------------------- |
| **PROJECT_OVERVIEW.md** | High-level description of MORBIUS, the two simulations, how to run, and pointer to MARVEL memo. |
| **FILE_REFERENCE.md**   | This file: list of files and their roles.                                                       |


