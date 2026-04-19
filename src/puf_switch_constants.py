"""
Constants for the shared PUF core + optical switch DES.

All times are in seconds, all energies in joules, and all data rates in bits/s.
Values are sourced from config/simulation_config.yaml via config_loader.
"""

from .config_loader import get_section

_C = get_section("puf_switch")

# --- Shared enclave (switch + PUF) timing / energy ---

switch_reconfig_time_s: float = float(_C["switch_reconfig_time_s"])
switch_energy_j: float = float(_C["switch_energy_j"])

puf_processing_time_s: float = float(_C["puf_processing_time_s"])
puf_energy_j: float = float(_C["puf_energy_j"])

num_chiplets: int = int(_C["num_chiplets"])

# --- Physical-layer optical parameters (DWDM + modulation) ---

num_wavelengths: int = int(_C["num_wavelengths"])
modulation_baud_rate: float = float(_C["modulation_baud_rate"])
bits_per_symbol: int = int(_C["bits_per_symbol"])

optical_propagation_delay_s: float = float(_C["optical_propagation_delay_s"])

control_packet_bits: int = int(_C["control_packet_bits"])

# Data transfer energy (laser / modulator driver) per transmitted bit
data_transfer_energy_per_bit_j: float = float(_C["data_transfer_energy_per_bit_j"])

# --- Derived bandwidth ---

total_bandwidth_bps: float = (
    num_wavelengths * modulation_baud_rate * bits_per_symbol
)

