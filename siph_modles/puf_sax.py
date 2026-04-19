"""
Microring Resonator in SAX — PUF Variation Demo
================================================
Models a single-bus microring resonator built from:
  - A directional coupler (bus ↔ ring coupling)
  - Two half-ring waveguides (top and bottom arcs)

Demonstrates how lithographic variation in waveguide width
shifts the effective index (neff), causing each "device" to
have a unique resonant wavelength — the physical basis of
the SiPh PUF.

Requirements:  pip install sax jax jaxlib numpy matplotlib
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import sax

sax.set_port_naming_strategy("optical")

# ─────────────────────────────────────────────
# 1. Component Models
# ─────────────────────────────────────────────

def waveguide(
    wl=1.55,
    wl0=1.55,
    neff=2.34,      # effective index at wl0
    ng=3.40,        # group index (controls dispersion)
    length=10.0,    # µm
    loss_dB_cm=3.0, # propagation loss
):
    """Dispersive waveguide with propagation loss."""
    wl  = jnp.asarray(wl)
    dwl = wl - wl0
    dneff_dwl  = (ng - neff) / wl0
    _neff      = neff - dwl * dneff_dwl          # dispersive neff
    phase      = 2 * jnp.pi * _neff * length / wl
    amplitude  = jnp.asarray(
        10 ** (-1e-4 * loss_dB_cm * length / 20), dtype=complex
    )
    transmission = amplitude * jnp.exp(1j * phase)
    return sax.reciprocal({("o1", "o2"): transmission})


def coupler(wl=1.55, coupling=0.2):
    """
    Ideal lossless 2×2 directional coupler.

    Port layout:
        o1 ──┐      ┌── o3   (through)
              ╞══════╡
        o2 ──┘      └── o4   (drop / ring)

    coupling = power fraction transferred to the cross port.
    """
    wl   = jnp.asarray(wl)
    one  = jnp.ones_like(wl)
    kappa = (coupling ** 0.5) * one          # cross amplitude
    tau   = ((1 - coupling) ** 0.5) * one    # through amplitude
    return sax.reciprocal({
        ("o1", "o3"): tau,       # bus through
        ("o1", "o4"): 1j * kappa,  # bus → ring
        ("o2", "o3"): 1j * kappa,  # ring → bus
        ("o2", "o4"): tau,       # ring through
    })


# ─────────────────────────────────────────────
# 2. Build the Ring Circuit
# ─────────────────────────────────────────────
#
#   in ──► [coupler] ──► through
#            │    ▲
#           o4   o2
#            │    │
#         [wg_top (half arc)]
#            │    │
#         [wg_bot (half arc)]
#

models = {
    "coupler": coupler,
    "wg_top":  waveguide,
    "wg_bot":  waveguide,
}

netlist = {
    "instances": {
        "coupler": "coupler",
        "wg_top":  "wg_top",
        "wg_bot":  "wg_bot",
    },
    "connections": {
        # ring loop: coupler drop → top arc → bottom arc → coupler ring-return
        "coupler,o4": "wg_top,o1",
        "wg_top,o2":  "wg_bot,o1",
        "wg_bot,o2":  "coupler,o2",
    },
    "ports": {
        "in":      "coupler,o1",
        "through": "coupler,o3",
    },
}

circuit, _ = sax.circuit(netlist=netlist, models=models)

# ─────────────────────────────────────────────
# 3. Simulation Parameters
# ─────────────────────────────────────────────

wl = jnp.linspace(1.50, 1.60, 8000)   # wavelength sweep (µm)

RADIUS      = 10.0                     # ring radius (µm)
HALF_CIRC   = jnp.pi * RADIUS         # each half-arc length (~31.4 µm)
COUPLING    = 0.2                      # power coupling coefficient
LOSS_DB_CM  = 3.0                      # waveguide loss (dB/cm)
NEFF_BASE   = 2.34                     # nominal effective index
NG          = 3.40                     # group index

def make_params(delta_neff=0.0, delta_coupling=0.0):
    """Build parameter dict with optional fabrication variation."""
    return {
        "coupler": {"coupling": COUPLING + delta_coupling},
        "wg_top":  {
            "length": HALF_CIRC,
            "neff": NEFF_BASE + delta_neff,
            "ng": NG,
            "loss_dB_cm": LOSS_DB_CM,
        },
        "wg_bot":  {
            "length": HALF_CIRC,
            "neff": NEFF_BASE + delta_neff,
            "ng": NG,
            "loss_dB_cm": LOSS_DB_CM,
        },
    }

def find_resonance(T, wl_array):
    """Return wavelength of deepest dip in transmission spectrum."""
    idx = jnp.argmin(T)
    return float(wl_array[idx])

# ─────────────────────────────────────────────
# 4. Simulate: Nominal + PUF Variation Devices
# ─────────────────────────────────────────────
#
# In a real PUF, Δneff comes from sub-nm width variation during
# lithography. A ±1 nm width change produces ~±0.003 Δneff in
# 220 nm SOI waveguides (from mode solver data).
#

devices = {
    "Device A (nominal)":    0.000,
    "Device B (Δw = +1 nm)": +0.003,
    "Device C (Δw = −1 nm)": -0.003,
    "Device D (Δw = +2 nm)": +0.006,
}

results = {}
print(f"\n{'Device':<28}  {'Resonance (µm)':>14}  {'Δλ from A (pm)':>15}")
print("─" * 62)

lambda_A = None
for name, delta in devices.items():
    S = circuit(wl=wl, **make_params(delta_neff=delta))
    T = jnp.abs(S[("in", "through")]) ** 2
    res = find_resonance(T, wl)
    results[name] = (T, res)
    if lambda_A is None:
        lambda_A = res
    shift_pm = (res - lambda_A) * 1e6   # µm → pm
    print(f"{name:<28}  {res:>14.6f}  {shift_pm:>+14.1f}")

# ─────────────────────────────────────────────
# 5. Plots
# ─────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(
    "Microring Resonator — SiPh PUF Variation Demo\n"
    "(each device = unique lithographic neff offset)",
    fontsize=13, fontweight="bold"
)

colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

# Left: full transmission spectra
ax = axes[0]
for (name, (T, res)), color in zip(results.items(), colors):
    ax.plot(wl * 1e3, T, label=name, color=color, lw=1.5)
    ax.axvline(res * 1e3, color=color, lw=0.8, linestyle="--", alpha=0.5)
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Through-port Transmission")
ax.set_title("Transmission Spectra")
ax.legend(fontsize=8)
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)

# Right: zoomed in around resonances to show PUF fingerprint separation
ax2 = axes[1]
wl_zoom = jnp.linspace(1.555, 1.585, 4000)
for (name, _), color, delta in zip(results.items(), colors, devices.values()):
    S = circuit(wl=wl_zoom, **make_params(delta_neff=delta))
    T_zoom = jnp.abs(S[("in", "through")]) ** 2
    ax2.plot(wl_zoom * 1e3, T_zoom, label=name, color=color, lw=2)

ax2.set_xlabel("Wavelength (nm)")
ax2.set_ylabel("Through-port Transmission")
ax2.set_title("Zoomed: Resonance Fingerprints\n(basis of PUF bit extraction)")
ax2.legend(fontsize=8)
ax2.set_ylim(0, 1.05)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/microring_puf_sax.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nPlot saved → microring_puf_sax.png")

# ─────────────────────────────────────────────
# 6. PUF Bit Extraction Demo
# ─────────────────────────────────────────────
# Simple scheme: compare resonant wavelength to a reference threshold.
# Above threshold → bit = 1,  below → bit = 0.

print("\n── PUF Bit Extraction (threshold = resonance of Device A) ──")
threshold = lambda_A
for name, (T, res) in results.items():
    bit = int(res > threshold)
    print(f"  {name:<28}  λ_res = {res*1e3:.4f} nm  →  bit = {bit}")

print("""
Notes
─────
• Δneff ≈ +0.003 per +1 nm waveguide width change (220 nm SOI).
• Each ~3 pm resonance shift is well above detector noise floors.
• In a real PUF array, N rings → N bits per device.
• Helper data corrects for temperature drift (thermo-optic: ~1.8e-4/°C).
""")