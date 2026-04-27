# Paper Brief — Contra-DC Silicon-Photonic PUF Technique Study

> **Purpose of this document.** Self-contained technical brief for an AI co-author.
> It captures: the scientific claim, the device model, the six PUF-design techniques
> under test, the process-variation model, the WDM fingerprint pipeline, the
> evaluation protocol, and the measured inter-device Hamming-distance (inter-HD)
> results shown in `inter_hd_comparison.png`. No code needs to be read to use it.

---

## 1. One-paragraph summary (paper abstract seed)

We study six spatial/structural design techniques for turning a silicon-photonic
contra-directional coupler (contra-DC) drop-port filter into a wavelength-domain
PUF, and we compare them on a single figure of merit: the inter-device
Hamming-distance (inter-HD) distribution of WDM fingerprints extracted from the
drop-port spectrum. Each technique is a different way of engineering spectral
features — chirp, anti-apodization, sampled grating, π/2 phase shifts, all
combined, and uncontrolled fabrication defects (voids). Using a physically
correct process-variation model (Gaussian spread of grating pitch, coupling
coefficient, and effective index applied **inside** the transfer-matrix solve,
not as post-hoc noise on the spectrum), we show that (i) structured designs
whose spectrum has steep slopes at the WDM carrier grid exhibit inter-HD that is
high on average but has very wide spread, making some device pairs nearly
indistinguishable, and (ii) a piecewise-CMT model of stochastic fabrication
defects (correlated width disorder + random voids) achieves the
closest-to-ideal inter-HD (50.4% ± 10.8%) and the tightest spread, without
requiring carrier-placement tuning. n_eff process spread is identified as the
dominant variation source. Sampled-grating PUFs are shown to be slope-sensitive
at the nominal carrier wavelength, which explains a bimodal-looking inter-HD
distribution that disappears if the carrier comb is moved to a flat spectral
region.

Headline numbers (mean inter-HD, 10 devices, 45 pairs each, ideal 50%):

| Technique     | Mean (%) | σ (%) | Range (%) |
|---------------|---------:|------:|----------:|
| Baseline      | 19.3     | 6.0   | 6.5–30    |
| Chirp         | 30.8     | 9.1   | 7.7–43    |
| Sampled       | 36.7     | 26.1  | 8.6–91    |
| Phase Shifts  | 44.9     | 17.3  | 15–82     |
| Combined      | 50.9     | 24.1  | 0.8–92    |
| **Fab Defects** | **50.4** | **10.8** | 23–73 |

---

## 2. Where this sits (system context, one paragraph)

This PUF study is the device-level underpinning of the MORBIUS project — SimPy
discrete-event simulations of silicon-photonic multi-chiplet systems that
authenticate peer chiplets using a **shared optical PUF** resource. The
high-level MORBIUS simulation treats the PUF as a latency/power/queueing
element; the work documented here provides the **optical-physics justification**
for the PUF primitive itself: which on-chip contra-DC design gives the best
device-unique spectral fingerprint under realistic foundry process variation.
The paper is a standalone device paper (no SimPy results are needed), but can
cite MORBIUS as the deployment context.

---

## 3. Device under test — baseline contra-DC

A four-port contra-directional coupler on SOI: two parallel Bragg-coupled
waveguides WG1 and WG2 with a sidewall grating of pitch Λ. Contra-DC phasing
sets where the drop resonance lies; at the reference wavelength this is
around λ ≈ Λ (n₁ + n₂). The through/drop pair forms a compact wavelength
filter.

Baseline parameters (Shi et al. 2013, Table 1 fit; paper-reproducible):

| Symbol     | Value       | Meaning |
|------------|-------------|---------|
| n₁₀, n₂₀   | 2.580, 2.490 | Effective indices at λ₀ |
| n_g1, n_g2 | 3.65, 3.55   | Group indices (linear dispersion) |
| λ₀         | 1.550 µm    | Reference wavelength for dispersion model |
| κ₁₁, κ₂₂   | 5000, 6200 m⁻¹ | Self-coupling |
| κ₁₂ nominal | 22 000 m⁻¹ | Inter-guide contra-coupling (×3 scale used for aggressive PUF spectra) |
| Λ₀         | 300 nm      | Grating pitch |
| L          | 280 µm      | Device length (tuned so the baseline drop peak lies near 1550 nm) |
| loss       | 5 dB/cm     | Waveguide propagation loss |
| ka1, ka2   | 0.99, 0.14  | Input port amplitude split (WG1/WG2) |
| Sections N | 80          | Transfer-matrix sectioning |

Wavelength sweep: **1500–1580 nm**, 300 points.

---

## 4. Physics / solver

### 4.1 Transfer-matrix (all techniques except fabrication defects)
The device is divided into `N = 80` sections of length `dL = L/N`. For each
section the 4×4 coupled-mode matrix is built with local values of Λ(z) and
κ₁₂(z), and the section propagator is `expm(S1·dL) · expm(S2·dL)`, where:

- `S1 = diag(jδ₁, jδ₂, −jδ₁, −jδ₂)`, `δᵢ = βᵢ − π/Λ`
- `S2` contains κ₁₁, κ₂₂ self-coupling and κ₁₂ contra-coupling phases

Attenuation enters through `β = 2π n/λ − jα`, with `α = (loss_dBcm · 100) / (20 log₁₀ e)` Np/m.

π/2 phase-shift defects (used by the "Phase Shifts" technique) are inserted
as diagonal matrices `diag(e^{−jπ/2}, e^{−jπ/2}, e^{+jπ/2}, e^{+jπ/2})` between
sections.

BVP (single-input drop power): given `M = ∏ Mᵢ`, solve the 2×2 system
`M[0:2,0:2] · E_f = E_in` and compute `E_b = M[2:4,0:2] · E_f`.
Drop transmittance: `T_drop = (|E_b1|² + |E_b2|²) / (ka1² + ka2²)`.
Complex transfer: `H(λ) = √T_drop · exp(j·∠(E_b1 + E_b2))`.

### 4.2 Piecewise CMT (fabrication-defect technique only)
Equivalent solver using the same 4×4 coupled-mode section matrix but with:
(a) a correlated width-disorder field Δw(z) that scales κ₁₁, κ₁₂, κ₂₂ per
section and (b) a random hole mask that adds a local Δn_eff offset to n₁ and
n₂ at a subset of sections. Boundary condition uses back-reflection form
`a_b0 = −T_bb⁻¹ T_bf a_f0`, which is numerically equivalent to the Shi BVP
and is what the paper refers to as "piecewise CMT" throughout.

---

## 5. The six PUF design techniques

All run the same solver with different Λ(z), κ₁₂(z), and phase-shift inserts.
"Combined" is all four structured techniques stacked; "Fab Defects" uses the
piecewise-CMT model above. Whenever a structured technique is on,
`kappa_mult = 3×` (for strong, feature-rich spectra); the bare baseline uses 1×.

### 5.1 Baseline (reference)
Uniform Λ, uniform κ₁₂, no phase shifts. Produces a single broad drop feature
centred near 1550 nm. Spectrum has little structure → low inter-HD by
construction. It is included as the null hypothesis.

### 5.2 Chirp Λ(z) — `rate = 1.5 nm` across L
Linear pitch ramp: `Λ(z) = Λ₀ + linspace(−rate/2, +rate/2, N)`. Flattens and
broadens the passband; features are phase-dominated. Low average entropy but
better than baseline.

### 5.3 Anti-apodize κ(z)
`apo(z) = (1 − cd·cos²(π z_norm/2)) · (1 + eb·sin²(π z_norm/2))`
with `cd` = centre dip (0.90–0.95) and `eb` = edge boost (2.0–2.5).
Suppresses coupling in the middle and amplifies it at the ends, redistributing
energy into sidelobes → higher-peak sidelobes, sharper local ER. (Not in the
inter-HD comparison as a separate bar — it is rolled into "Combined".)

### 5.4 Sampled grating — `period = 12 µm, depth = 1.0`
`samp(z) = |1 + depth·cos(2π z/period)|`. At depth 1.0 the envelope touches
**zero** periodically → exact coupling nulls → deep transmission nulls in the
spectrum (−30 dB class). Local ER ≈ 20–25 dB. **Caveat:** at the nominal
carrier (1520 nm) the resulting spectrum sits on a steep transition slope
(see §9).

### 5.5 π/2 phase shifts — `N_ps = 5` equally spaced
Inserts five π/2 phase defect matrices into the section chain, each creating
a sharp transmission resonance inside the stopband. Narrow, isolated features
(local ER ≈ 30–45 dB).

### 5.6 Combined (all spatial techniques ON)
Chirp (1.2 nm) + anti-apo (cd 0.90, eb 2.0) + sampled (15 µm, depth 1.0) +
phase shifts (n = 4), all with κ×3. Cascade is **off** in the inter-HD bar
shown in the figure. Produces the richest spectrum but also the widest
inter-HD spread (see §7).

### 5.7 Fabrication defects (piecewise CMT)
Three knobs, all physics-level:

- Correlated width disorder: `σ_Δw = 5.2%`, correlation length 3 sections →
  each section's κ₁₁, κ₁₂, κ₂₂ is scaled by `1 + Δw(z)`.
- Random void mask: `p_hole = 12%` of sections, fixed layout across chips.
- Per-chip local Δn_eff at hole sites: three variants studied in the
  breakdown figures (void = negative Δn, positive excess, and signed
  zero-sum). The inter-HD result uses the **negative/void** variant
  with per-chip uniform strength in [−0.001, −0.086].
- Global per-chip n_eff offsets: `σ_neff = 0.019` on n₁₀, n₂₀, clipped to
  ±1.5 σ.

One chip's identity is the tuple (chip_seed, global_seed hole_mask). Across
chips only the chip_seed changes, so the hole **sites** are shared (a realistic
die-level defect map) but their per-site Δn values are redrawn per chip.

---

## 6. Process-variation model for the inter-HD study

The inter-HD figure uses a **physical** variation model, not additive
noise on the final spectrum. Per device, three independent Gaussian samples
are drawn and the full transfer-matrix simulation is re-run with perturbed
values:

| Parameter         | Symbol | Value        | Physical source |
|-------------------|--------|--------------|-----------------|
| Grating pitch     | σ_Λ    | 0.1 nm       | ±0.5–1 nm waveguide width variation → effective pitch shift |
| Coupling κ₁₂      | σ_κ    | 12% relative | Sidewall roughness, etch-depth spread |
| Effective index   | σ_n    | 0.001        | ±1 nm width tolerance → Δn_eff |

`Λ ← Λ₀ + N(0, σ_Λ)`, `κ₁₂ ← κ₁₂ · (1 + N(0, σ_κ))`,
`n₁₀, n₂₀ ← n_nom + N(0, σ_n)` (independently drawn).

**Why this matters** (claim #1 of the paper). Additive noise on the pre-computed
H_drop array underestimates inter-HD for techniques with structured spectral
features (nulls, resonances) because it smears amplitudes without moving
features in wavelength. Spectral features actually translate and re-shape
under real process spread, particularly under n_eff drift. Re-running the
solver per device captures this correctly.

For "Fab Defects" there is no phenomenological σ at all: variation comes from
the chip_seed alone, i.e. distinct realisations of Δw(z) and the per-hole
Δn sequence.

---

## 7. WDM fingerprint pipeline (shared by all six techniques)

Taken from `one_puf_two_chiplet.py` (`apply_puf` / `make_key`); identical to
the pipeline used elsewhere in MORBIUS.

1. **Carrier comb.** Two interleaved WDM combs with `λ₀ = 1520 nm`,
   channel spacing `Δλ = 1.2 nm`, `N_ch = 4` per chip (8 total).
   Chip A carriers: j = 0…3; chip B carriers: j = 4…7.
2. **Challenge.** Per channel, a 128-bit random NRZ bit sequence
   (channel seeds {42, 137, 256, 999}), upsampled to 32 samples/bit at
   25 Gb/s, raised-cosine pulse shaped (β = 0.3, span = 6 symbols).
3. **Optical response.** The baseband waveform is frequency-shifted about
   the WDM carrier, mapped to optical wavelength via `λ = c / (c/λ_c + f)`,
   multiplied by the device's complex `H_drop(λ)` (interpolated on the
   simulation grid), and inverse-FFT'd to time domain. This is a linear,
   time-invariant drop-port model.
4. **Fingerprint extraction.** 128 uniformly spaced samples per channel.
5. **Quantisation.** 4 bits per sample (16 levels, min-max normalised per
   channel). Bit strings per channel concatenated into a fingerprint vector.
6. **Key.** SHA-256 over the packed fingerprint bytes (architectural hook;
   the inter-HD analysis uses the raw fingerprint, not the hash, so the
   bits we compare reflect the actual optical physics).
7. **Both combs.** Per device we compute fingerprint_A (from chip-A
   carriers) and fingerprint_B (from chip-B carriers) and concatenate them
   before comparison. This roughly doubles the bit budget and averages
   spectral sensitivities on two offset carrier grids.

Total bits per device: `N_ch · N_samp · N_bits_quant · 2 = 4·128·4·2 = 4096`.

---

## 8. Inter-HD evaluation protocol

For each of six techniques:

1. Draw `N_devices = 10` independent parameter sets from the variation model
   (or 10 chip_seeds for Fab Defects).
2. Simulate `H_drop(λ)` per device on the 1500–1580 nm grid (300 points).
3. Normalise each `H` by its peak magnitude (so amplitude spread does not
   masquerade as phase/wavelength spread).
4. Run the WDM pipeline on each device → 4096-bit fingerprint.
5. Compute the `C(10, 2) = 45` pairwise bit-wise Hamming distances, in %.

Metric reported: mean, σ, and range of the 45-point distribution per
technique. Ideal PUF: inter-HD ≈ 50% (independent keys). Visualised as a
jittered strip plot with mean±σ diamond overlays plus a shaded ±5% band
around 50% (see `inter_hd_comparison.png`).

---

## 9. Results and interpretation

### 9.1 Ranking (same table as §1, annotated)

- **Baseline (19.3% ± 6%)** — mean far from 50% because variation shifts a
  single broad feature without flipping many bits. Tight, low, as expected.
- **Chirp (30.8% ± 9%)** — flat passband dilutes feature-specific sensitivity;
  mostly amplitude/phase variation. Still a long way from ideal.
- **Sampled (36.7% ± 26%)** — the only technique whose σ exceeds its mean.
  Explained in §9.2.
- **Phase Shifts (44.9% ± 17%)** — narrow resonances move with n_eff; good
  average, still wide spread.
- **Combined (50.9% ± 24%)** — ideal mean but the **widest** spread (some
  pairs at 0.8%, some at 92%). This is the subtle failure mode the paper
  highlights: a good mean inter-HD is not sufficient; a PUF with wide
  inter-HD spread has device pairs that are essentially clones.
- **Fab Defects (50.4% ± 10.8%)** — the only technique with both near-ideal
  mean **and** tight spread. This is the recommendation of the paper.

### 9.2 Sampled-grating anomaly (§worth a figure in the paper)

Parameter isolation (vary one parameter at a time, 10 devices each):

| Isolated param | Mean HD (%) | σ (%) | Range (%) |
|----------------|-------------|-------|-----------|
| σ_n = 0.001    | 44.9        | 19.3  | 8.7–73    |
| σ_κ = 12%      | 7.8         | 3.4   | 0.7–14    |
| σ_Λ = 0.1 nm   | 1.2         | 1.0   | 0.0–3.2   |

n_eff variation is by far the dominant source. The root cause is spectral
topology:

    Δλ_Bragg ≈ λ · Δn_eff / n_eff ≈ 1520 · 0.001 / 2.58 ≈ 0.6 nm

A 0.6 nm spectral translation on a 1.2 nm-spaced carrier grid slides the
comb by half a channel. The sampled grating (12 µm period, depth 1.0)
produces a passband-to-stopband transition near 1510–1525 nm where
`|H_drop|` goes from 0 dB to −6 dB across ~1 nm. WDM carriers at 1520 nm
thus sit on the **steepest slope** of the transfer function, so tiny
per-device n_eff shifts move carriers into regions with very different
amplitude → many quantisation bits flip → inter-HD jumps. This is
**slope sensitivity**, not null-crossing, and it is why the Sampled technique
shows a high σ with a wide range even though some pairs are near ideal.

Two mitigations (paper-worthy):

1. Move the carrier comb to a flat region of the spectrum (1500 nm inside
   the flat passband, or the next flat peak around 1563 nm).
2. Accept the instability as a design-window result: sampled PUFs are
   non-robust under the simulated foundry process without carrier tuning.

### 9.3 Why fabrication defects win

- Disorder is distributed across all 80 sections → no single-mode failure.
- Many independent sources of randomness (correlated Δw, sparse holes,
  global n-shift) average the per-feature sensitivities.
- No steep-slope structure at the carrier grid to begin with — the
  spectrum is "noisy broadband" rather than "sharp features on a slope",
  so process variation does not couple through a single sensitivity axis.

---

## 10. Key claims for the paper

1. Physics-level variation must be modelled — additive noise on the
   spectrum misranks techniques.
2. n_eff process spread dominates inter-HD for structured-design PUFs.
3. Carrier placement relative to spectral topology is critical; steep
   slopes at carrier wavelengths break PUF repeatability even when the
   spectrum looks feature-rich.
4. Fabrication-defect PUFs are naturally robust: a tight distribution
   around 50% is achieved without carrier tuning because disorder is
   distributed and there is no single dominant sensitivity.
5. Mean inter-HD alone is not a quality metric. Combined achieves the
   highest mean (50.9%) but has the widest spread (0.8%–92%). A tight
   distribution around 50% — as delivered by Fab Defects — is the
   correct figure of merit.

---

## 11. Suggested paper outline

1. **Introduction / motivation** — optical PUFs for chiplet authentication,
   MORBIUS context in one paragraph, why contra-DC drop port (compact,
   CMOS-compatible, WDM-friendly).
2. **Device and simulation framework** — Shi contra-DC with parameters
   (§3), section-wise transfer-matrix solve (§4.1), piecewise CMT for the
   defect model (§4.2, §5.7).
3. **PUF design techniques** — §5, one paragraph each with a breakdown
   figure (each figure already exists: `technique_breakdown_00…09_*.png`).
4. **Process-variation model** — §6, emphasising the physics-level
   perturbation inside the solver.
5. **WDM fingerprint pipeline** — §7.
6. **Inter-HD experiment** — §8, summary figure `inter_hd_comparison.png`,
   results table (§1 or §9.1).
7. **Slope-sensitivity analysis** — §9.2, with the parameter-isolation
   table. This section is the main methodological contribution.
8. **Discussion** — §9.3, §10.
9. **Conclusion** — Fab-defect PUFs recommended; slope-aware carrier
   placement required for structured designs.

---

## 12. Symbols and acronyms

| Symbol | Meaning |
|--------|---------|
| contra-DC | Contra-directional coupler (Bragg-assisted 4-port filter) |
| CMT | Coupled-mode theory (section-wise, exponential propagator) |
| BVP | Boundary-value problem (single-input solve for drop) |
| PUF | Physical Unclonable Function |
| HD | Hamming distance |
| WDM | Wavelength-division multiplexing |
| NRZ | Non-return-to-zero line code |
| SPS | Samples per symbol |
| H_drop(λ) | Complex drop-port transfer function vs optical wavelength |
| κ₁₁, κ₂₂, κ₁₂ | Self / inter-guide coupling coefficients (m⁻¹) |
| Λ, Λ(z) | Grating pitch, possibly spatially varying |
| n₁, n₂ | Effective indices of WG1, WG2 |
| n_g1, n_g2 | Group indices (linear dispersion model) |
| α | Field amplitude loss (Np/m) |
| σ_Λ, σ_κ, σ_n | Standard deviations of pitch, coupling, index variation |
| Δw | Waveguide-width disorder field |
| cd, eb | Anti-apodisation centre-dip and edge-boost knobs |

---

## 13. Reproducibility — files in `siph_modles/dev/puf_techniques/`

| File | Role |
|------|------|
| `techniques_breakdown.py` | Physics engine. `simulate(tech)` runs the transfer-matrix solver with any combination of techniques. `run_fabrication_defect_breakdown(...)` runs the piecewise-CMT defect model. `generate_technique_figures()` regenerates the per-technique breakdown PNGs. `generate_comparison()` regenerates the 6-panel comparison. |
| `puf_responses.py` | Inter-HD experiment. Applies the process-variation model, runs the WDM fingerprint pipeline, computes the 45 pairwise HDs per technique, and draws `inter_hd_comparison.png`. |
| `inter_hd_comparison.png` | Paper figure: strip chart + mean±σ diamonds for six techniques. |
| `inter_hd_analysis.md` | Human-written companion analysis (source for §9 above). |
| `technique_breakdown_00…09_*.png` | Per-technique figures (spectrum + κ envelope + phase slip / Δn profile). Use these as the technique-walkthrough figures in the paper. |
| `drop_port_techniques.png` | 6-panel comparison of drop-port spectra (useful as a before/after overview figure). |

Entry points (run from repo root):

```bash
python siph_modles/dev/puf_techniques/techniques_breakdown.py   # generates breakdown + comparison PNGs
python siph_modles/dev/puf_techniques/puf_responses.py          # regenerates inter_hd_comparison.png
```

The WDM pipeline helpers (`apply_puf`, `make_key`, `nrz`,
`make_interleaved_wavelength_grids_nm`) live one directory up in
`siph_modles/dev/one_puf_two_chiplet.py` and are imported by `puf_responses.py`.

---

## 14. Things to double-check before submission

- **Defect-model parameters.** `σ_Δw = 5.2%`, `p_hole = 12%`,
  `Δn_hole ∈ [−0.001, −0.086]`, `σ_neff = 0.019`, `corr_len = 3`. These
  should be traceable to a foundry DRM / a citable void-density figure; if
  they're not, state them as a sensitivity study rather than a calibration.
- **Hash in the pipeline.** SHA-256 is computed over the fingerprint but
  **not** used for the HD comparison (we compare raw fingerprint bits).
  State this explicitly; a one-bit physical flip would otherwise appear as
  ~50% key HD through avalanche, which is not what we measure.
- **Device count (10).** Small, statistical-robustness caveat belongs in
  the results section. The inter-HD σ values are stable across seeds in
  our runs, but 10 devices × 45 pairs is the minimum defensible number
  and a reviewer will ask.
- **"Combined" cascade off.** The breakdown figures include a cascade
  variant (05), but the Combined bar in the inter-HD figure has cascade
  OFF. Mention this in the methods so the figure and the technique table
  stay consistent.
- **Carrier grid choice.** All numbers are at λ₀ = 1520 nm, 1.2 nm spacing.
  The slope-sensitivity mitigation (move comb to 1500 nm or 1563 nm) is
  a prediction — if we want to make it a result we should run the
  inter-HD sweep at two carrier choices and plot the difference.
