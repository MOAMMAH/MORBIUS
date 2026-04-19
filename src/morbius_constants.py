"""
MORBIUS Silicon Photonic multi-chiplet authentication architecture constants.
All values for latency (s), power (W), and data rates (bps) for simulation.
"""

# --- FSM state latencies (convert to seconds for SimPy) ---
# S1 REQ_SYNC: Control-plane request
REQ_SYNC_LATENCY_S = 10e-9  # 10 ns
REQ_SYNC_POWER_W = 5e-3  # 5 mW

# S2 OPTICAL_MIX: PUF key extraction (256 bit @ 180 Mbps)
PUF_KEY_BITS = 256
PUF_KEY_RATE_BPS = 180e6  # 180 Mbps
OPTICAL_MIX_LATENCY_S = PUF_KEY_BITS / PUF_KEY_RATE_BPS  # ~1.42 us
OPTICAL_MIX_POWER_W = 20e-3  # 20 mW

# S3 KEY_DIST: AES-GCM encrypt and send
KEY_DIST_LATENCY_S = 20e-9  # 20 ns
KEY_DIST_POWER_W = 50e-3  # 50 mW

# S4 KEY_VERIFY: MAC + MRM switch
KEY_VERIFY_LATENCY_S = 15e-9  # 15 ns
KEY_VERIFY_POWER_W = 10e-3  # 10 mW

# S5 SECURE_TX: Optical data transmission
DATA_RATE_BPS = 100e9  # 100 Gbps
ENERGY_PER_BIT_J = 2e-12  # 2 pJ/bit

# Volume limit for re-authentication (bytes)
VOLUME_LIMIT_BYTES = 5 * (1024**3)  # 64 GB

# Security module: number of shared PUFs (resource capacity)
NUM_PUFS = 4

# Number of chiplets in the system
NUM_CHIPLETS = 16

# Workload: transaction size bounds (bytes)
MIN_TX_SIZE_BYTES = 1 * (1024**2)   # 1 MB
MAX_TX_SIZE_BYTES = 200 * (1024**3)  # 200 GB

# Load levels: mean arrival rate (transactions per second) for Low / Medium / High
LOAD_LOW_TPS = 10
LOAD_MEDIUM_TPS = 50
LOAD_HIGH_TPS = 200
