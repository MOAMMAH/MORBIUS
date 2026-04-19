# Inter-Device Hamming Distance Analysis — Contra-DC PUF Techniques

## Summary

Simulation comparing inter-device HD across 6 PUF design techniques.
Each technique: 10 device variants, C(10,2)=45 pairwise inter-HDs.
Ideal PUF: inter-HD ≈ 50% (statistically independent keys).

---

## Variation Model

Physical process variation applied per device before full transfer-matrix simulation:

| Parameter | Symbol | Value | Physical basis |
|---|---|---|---|
| Grating pitch | σ_Λ | 0.1 nm | ±0.5–1 nm waveguide width → ~0.1 nm effective pitch shift |
| Coupling coefficient | σ_κ | 12% (relative) | Sidewall roughness, etch depth spread |
| Effective index | σ_n | 0.001 | ±1 nm width tolerance → Δn_eff ≈ 0.001 |

Each device variant draws independent Gaussian samples for all three parameters and re-runs the full sectioned transfer-matrix simulation (`techniques_breakdown.simulate()`). This is physically correct — spectral features shift per device rather than adding post-hoc noise to a shared H_drop array.

Fabrication-defect technique uses piecewise CMT (`run_fabrication_defect_breakdown`) with distinct `chip_seed` per device — natural physics-level variation, no phenomenological noise.

---

## Results

| Technique | Mean HD (%) | σ (%) | Range (%) | Notes |
|---|---|---|---|---|
| Baseline | 19.3 | 6.0 | 6.5–30 | Uniform CDC, single broad feature |
| Chirp | 30.8 | 9.1 | 7.7–43 | Flat passband, mostly phase variation |
| Sampled | 36.7 | 26.1 | 8.6–91 | **Unstable** — see §Sampled anomaly |
| Phase Shifts | 44.9 | 17.3 | 15–82 | Resonances shift with n_eff |
| Combined | 50.9 | 24.1 | 0.8–92 | High mean but very wide spread |
| Fab Defects | **50.4** | **10.8** | 23–73 | Best: high mean, tightest spread |

WDM config: λ₀=1520 nm, Δλ=1.2 nm, 4 channels/comb (8 total), 128 samples/ch, 4-bit quantisation.

---

## Sampled Grating Anomaly

### Observation
Sampled technique shows extremely wide inter-HD range (8.6–90.9%) despite moderate mean (36.7%). All other structured-design techniques show similar or wider ranges. This is not a statistical artifact.

### Root Cause: Carrier Placement on Spectral Slope

The sampled grating (period=12 µm, depth=1.0) produces a passband/stopband transition region centred near 1510–1525 nm. WDM carriers at λ₀=1520 nm sit directly on this transition slope, where H_drop varies from −6 dB to 0 dB across the 1.2 nm carrier spacing.

Parameter isolation (varying one param at a time, 10 devices each):

| Isolated param | Mean HD (%) | σ (%) | Range (%) |
|---|---|---|---|
| σ_n = 0.001 only | 44.9 | 19.3 | 8.7–73 |
| σ_κ = 12% only | 7.8 | 3.4 | 0.7–14 |
| σ_Λ = 0.1 nm only | 1.2 | 1.0 | 0.0–3.2 |

**σ_n dominates.** An n_eff shift of 0.001 displaces the entire spectrum by:

```
Δλ_Bragg ≈ λ × Δn / n_eff = 1520 × 0.001 / 2.58 ≈ 0.6 nm
```

0.6 nm shift on a 1.2 nm channel grid moves carriers significantly along the steep slope → quantised fingerprint bits flip → HD jumps. This is **slope sensitivity**, not null-crossing.

### Implication for PUF Design

The Sampled technique is inherently unstable under n_eff process variation when carriers overlap the passband edge. Two remedies:

1. **Shift carrier grid** to a flat spectral region (e.g. λ₀=1500 nm, inside flat passband near 0 dB, or λ₀=1563 nm, next flat passband peak). This eliminates slope sensitivity.
2. **Accept the wide spread** as a design characterisation result: Sampled is not a robust PUF technique under the simulated foundry process window unless carrier placement is optimised.

---

## Fabrication Defects as Reference

Fab-defect technique consistently achieves inter-HD closest to ideal (50.4% ± 10.8%) across all tested conditions. This is because:

- Each chip's κ(z) profile is uniquely shaped by correlated Δw disorder (σ_Δw = 5.2%) and local Δn_eff at void sites (12% hole density)
- Variation is distributed across all 80 device sections — many independent sources of randomness
- No single parameter shift dominates (unlike n_eff shift in structured designs)

---

## Key Takeaways for Paper

1. **Physics-level variation must be modelled** — additive noise on H_drop underestimates inter-HD for techniques with structured spectral features (nulls, resonances) and overestimates stability.

2. **n_eff process spread is the dominant variation source** for structured-design PUFs (Sampled, Phase Shifts, Combined). κ variation and pitch variation are secondary.

3. **Carrier placement relative to spectral topology is critical.** Techniques with steep spectral slopes at the WDM carrier wavelengths will exhibit unpredictable inter-HD under process variation.

4. **Fabrication-defect PUFs are naturally robust** — disorder distributed over the full device length averages out local sensitivities. They achieve near-ideal 50% inter-HD without carrier placement tuning.

5. **Wide inter-HD range ≠ bad mean**: Combined and Phase Shifts have good means (~50%) but large σ, meaning some device pairs are nearly indistinguishable. A tight distribution around 50% (like Fab Defects) is the correct PUF quality metric.

---

## Files

| File | Description |
|---|---|
| `puf_responses.py` | Simulation script — variation model, WDM pipeline, inter-HD computation, plot |
| `inter_hd_comparison.png` | Output plot — strip chart + mean±σ per technique |
| `techniques_breakdown.py` | Physics engine — `simulate()`, `run_fabrication_defect_breakdown()` |
| `one_puf_two_chiplet.py` (parent dir) | WDM pipeline — `apply_puf()`, `make_key()`, `hamming_distance()` |
