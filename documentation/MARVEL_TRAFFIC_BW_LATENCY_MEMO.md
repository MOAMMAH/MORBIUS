# MARVEL → MORBIUS Memo: Traffic, Bandwidth, and Latency Patterns

Reference: MARVEL project files (MARVEL_journal, Model_comparisons). This memo captures how traffic, bandwidth, and latency were modeled so we can apply similar approaches in MORBIUS.

---

## 1. Traffic Modeling

### 1.1 Node and chiplet abstraction
- **Nodes** = CPUs/cores: `TOTAL_NODES = CPU_per_CHIPLET * CHIPLET_COUNT`.
- **Node ID**: `get_node_id(chiplet_id, cpu_id) = cpu_id + CPU_per_CHIPLET * chiplet_id`.
- Traffic is generated at **node level** (core-to-core), then **aggregated to chiplet level**.

### 1.2 Traffic matrix (TM)
- **Shape**: `(nodes, nodes)` or `(chiplet_count, chiplet_count)` after aggregation.
- **Units**: Volume of data (e.g. arbitrary units 10–101, or Gb, or Mb); often scaled (e.g. ×100, ×150) to get Gb/s or realistic volumes.
- **Diagonal**: No self-traffic — `np.fill_diagonal(tm, 0)` or intra-chiplet block zeroed.

### 1.3 Traffic types (synthetic)
Defined in `traffic_matrix(nodes, traffic_type)` (e.g. `traffic_latency.py`, `comparing_schemes.py`):

| Type            | Description |
|-----------------|-------------|
| `cycle_shuffle` | Random (0/1) links; if 1, symmetric random volume 10–101. |
| `uniform`       | All pairs get random volume 10–101. |
| `hotspot`       | One random node is hotspot; all traffic to/from it. |
| `localized`     | Each node i sends only to (i+1) % nodes (ring). |
| `bit_reversal`  | Node i sends to bit-reversal(i) (power-of-2 nodes). |
| `complement`    | Node i sends to (~i) & (nodes-1). |

### 1.4 Between-chiplet traffic
- **Input**: Node-level TM `(nodes, nodes)`.
- **Step 1**: Zero out **intra-chiplet** blocks: for each chiplet `c`, set `tm[s:e, s:e] = 0` where `s,e = c*cpu_count, (c+1)*cpu_count`.
- **Step 2**: Aggregate to **chiplet-level TM** `(chiplet_count, chiplet_count)`:
  - For each (i, j), sum `tm[row_start:row_end, col_start:col_end]` over the block of chiplet i → chiplet j.
- **Output**: `chiplet_traffic[i,j]` = total volume from chiplet i to chiplet j (same units as TM).

### 1.5 PARSEC / real workloads
- Load matrix from file (e.g. `.npy`), crop to `(64,64)`.
- Convert to volume: e.g. `refs × 64 bytes × SCALING_FACTOR` → bits or Gb.
- Reuse same `between_chiplet_traffic(chiplet_count, cpu_count, tm)` to get chiplet-level TM in Gb.

---

## 2. Bandwidth Modeling

### 2.1 Per-lane and per-chiplet BW
- **Lanes per chiplet**: `lanes_per_chiplet` array, one value per chiplet (e.g. 1, 4, 8).
- **BW per lane**: `bw_per_lane_gbps` (e.g. `8*30`, `16*45` Gb/s = wavelengths × speed per λ).
- **Total BW per chiplet** (for scheduling): effectively `lanes × bw_per_lane_gbps` (Gb/s).

### 2.2 Bus vs switch
- **Bus**: Total loss/BW expressed as `N_WVL_bus * (MOD + FILTER + WG + OVL*crossings + XTALK)`, BW = `N_WVL_bus * MOD_SPEED_Gbps` per chiplet.
- **Switch**: `switch_lanes = CHIPLETS*(CHIPLETS-1)`; loss/BW scale with lanes and wavelength count.
- **MARVEL BW_analysis**: Bandwidth = `n_lambda * MOD_SPEED_Gbps * READERS_PER_CHIPLET * LANES_PER_CHIPLET`; compare bus vs MARVEL (switch) loss vs aggregate bandwidth.

### 2.3 Channel / wavelength counts
- Sweeps over `WAVELENGTH_COUNTS = [4, 8, 16, 32, 64]` (or similar) to study loss and BW tradeoffs.
- Crosstalk modeled as function of wavelength spacing (e.g. `FWHM / spacing`).

---

## 3. Latency Modeling

### 3.1 Static allocation (flow-level)
- **Inputs**: Chiplet TM (volume per src–dst), `lanes_per_chiplet`, `bw_per_lane_gbps`, optional `pmax_per_lane_w` for energy.
- **Idea**: For each source chiplet, sort flows by volume (largest first). Assign each flow a number of lanes via a **lane rule**; lanes have a “free at” time; flow duration = `volume / (assigned_lanes * bw)`.
- **Lane rules**:
  - **Greedy/size**: `lane_demand_greedy(volume_gb, bw_gbps, L, step=100)` → `min(L, max(1, ceil(volume_gb/step)))`.
  - **Target latency**: `lane_demand_target_latency(vol, bw, L, T_target)` → lanes needed to meet target time.
  - **Size step**: `lane_demand_size(vol_gb, bw_gbps, L, step=5)`.
- **Outputs**: Per-flow latency (duration or finish − start), per-flow energy, finish time per chiplet, chiplet total energy; then **average latency** and **average energy** over active flows.

### 3.2 Discrete-event style (time-step)
- **latency_from_matrix(tm, lanes_per_chiplet, bw_per_lane_gbps)**:
  - Each source has `L` lanes with `lane_free_at[]`.
  - Flows = (dst → remaining volume). At each time, assign idle lanes to largest remaining flow; send `min(bw, vol)`; update `lane_free_at`, record `first_start[dst]` and on completion `per_flow_lat[src,dst] = end - first_start[dst]`.
  - Returns `per_flow_lat`, `finish_time`, `avg_lat`.

### 3.3 Serialization + reconfig
- **Latency (ns)** = serialization + tuning:
  - `ser_ns = (payload_Mb * 1e-3) / (bw_path_Gb_s)` (payload in Mb, bw in Gb/s).
  - `tune_ns = stages * TUNE_US * 1e-3` (tuning per stage in µs).
  - Total = `ser_ns + tune_ns`; can plot vs wavelength count with twin axis (ns and cycles).

### 3.4 Units and reporting
- Latency in **seconds** or **ns**; sometimes **normalized** (e.g. / max latency) for bar plots.
- Comparisons: 1 lane vs N lanes; Bus vs Switch; by traffic type; by chiplet count; PARSEC benchmarks with “Average” bar.

---

## 4. Energy Modeling

- **Per-flow energy**: `E = needed_lanes * Pmax_per_lane * duration` (J).
- **Chiplet total**: Sum of E over all flows from that chiplet.
- **Static overhead**: e.g. `P_STATIC_W * T_RECONFIG_S` per chiplet (J) added once per run.
- **Total run energy**: `dynE.sum() + CHIPLET_COUNT * STATIC_E_PER_CH`.

---

## 5. Plotting Conventions (MARVEL)

- **Bar charts**: Grouped (e.g. 1 lane vs N lanes), often with `bar_width`, `x - width/2`, `x + width/2`; hatch for second group (e.g. `hatch='//'`).
- **Stacked bars**: Loss/energy breakdown; `bottom += component`; legend “Loss component” or category.
- **X-axis**: Number of chiplets, wavelength count, aggregate bandwidth (Gb/s), or “Chiplet count | Traffic type”.
- **Y-axis**: Mean loss (dB), latency (s or ns), normalized latency, total energy (J).
- **Error bars**: `yerr=std`, `capsize=5` when reporting mean ± std.
- **Twin axis**: e.g. latency in ns and in cycles (2 GHz).
- **CSV export**: Pandas DataFrame with columns e.g. `traffic_type`, `chiplet_count`, `lanes_per_chiplet`, `average_latency`, `std_latency`, etc., for later plotting.

---

## 6. What to Reuse in MORBIUS

| MARVEL concept              | MORBIUS usage |
|----------------------------|----------------|
| **Traffic matrix (node/chiplet)** | Add optional chiplet-level TM: (src_chiplet, dst_chiplet) → volume or rate; drive transaction sizes and (src,dst) from TM. |
| **Traffic types**          | Optional: synthetic patterns (uniform, hotspot, localized) for (src,dst) and size. |
| **between_chiplet_traffic**| If we have node-level or core-level traffic, aggregate to chiplet pairs and use as (src, dst, size) for MORBIUS transactions. |
| **Lanes / BW per chiplet** | MORBIUS has single 100 Gbps data plane; could later add per-chiplet or per-link BW caps. |
| **Lane scheduling / latency_from_matrix** | MORBIUS uses SimPy (event-driven) and PUF queue; MARVEL’s static “lane_free_at” is analogous to resource scheduling—we already do this with `simpy.Resource(4)` for PUFs. |
| **Serialization latency**  | Already in MORBIUS: `tx_time_s = chunk_bits / DATA_RATE_BPS`. |
| **Loss/energy breakdown**   | MORBIUS has security vs data energy; could add component breakdown (S1–S4 per state, or modulator/waveguide if we add physical layer). |
| **Sweeps + CSV + bar plots**| Run over load levels, chiplet counts, or traffic types; save metrics to CSV; plot mean ± std, grouped bars, same style as MARVEL. |

---

## 7. File Reference (MARVEL)

- **Traffic / TM / chiplet aggregation**: `traffic_latency.py`, `comparing_schemes.py`, `parsec_analysis.py`, `energy_results.py`.
- **Latency (static + discrete-event)**: `traffic_latency.py` (`latency_from_matrix`), `energy_results.py` (`latency_energy_static`).
- **Bandwidth / loss vs BW**: `BW_analysis.py`, `comparing_schemes.py`, `buss_waveguide_filter.py`.
- **Loss breakdown / Monte Carlo**: `loss_breakdown.py`, `marvel_loss.py`, `multi_lambda_breakdown.py`.
- **Latency vs wavelength / topology**: `latency.py`.
