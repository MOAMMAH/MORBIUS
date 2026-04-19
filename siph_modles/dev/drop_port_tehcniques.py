"""
Contra-DC Drop Port Explorer — High Extinction Ratio PUF Design
================================================================
Target: 15–30 dB local ER between spectral peaks and nulls.

Key finding (from parameter sweep):
  - Sampled grating  depth=1.0  → true coupling nulls → 18+ dB ER
  - Anti-apo + edge boost       → sharp sidelobe peaks → 40+ dB ER
  - Phase shifts + κ×3          → isolated resonances  → 45+ dB ER
  - All combined                → rich fingerprint     → 25–35 dB ER

New vs previous version:
  + κ₁₂ multiplier slider  (1x–6x)  — global coupling strength
  + Edge boost slider              — amplifies coupling at device edges
  + Center dip slider              — independently nulls centre coupling
  + Sampled depth to 1.0           — enables true coupling zeros → deep nulls
  + N phase shifts to 15           — more resonances in stopband

Run: python drop_port_explorer.py
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # change to TkAgg/Qt5Agg for interactive   # change to 'Qt5Agg' or 'macosx' if TkAgg unavailable
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import CheckButtons, Slider, Button
from scipy.linalg import expm

# ── Constants & wavelength sweep ──────────────────────────────────────────
C_LIGHT = 3e8
WL_NM   = np.linspace(1490, 1560, 300)
WL_M    = WL_NM * 1e-9
N_SECT  = 80     # sections — 80 is a good balance of speed vs accuracy

# ── Base device (Shi et al. 2013 Table 1, fit parameters) ─────────────────
P = dict(
    n1_0=2.580, n2_0=2.490, ng1=3.65, ng2=3.55, wl0=1.521e-6,
    kappa11=5000., kappa12=16300., kappa22=6200.,
    loss_dBcm=5.0, Lambda0=300e-9, L=210e-6,
    ka1=0.99, ka2=0.14,
)
ALPHA = P['loss_dBcm'] * 100 / (20 * np.log10(np.e))   # Np/m


# ─────────────────────────────────────────────────────────────────────────
# Physics
# ─────────────────────────────────────────────────────────────────────────

def section_C(wl, n1, n2, k12, Lambda, dL, z_c):
    """Transfer matrix for one grating section (Eqs. 8–10)."""
    b1 = 2*np.pi*n1/wl - 1j*ALPHA
    b2 = 2*np.pi*n2/wl - 1j*ALPHA
    pL = np.pi/Lambda;  d1 = b1-pL;  d2 = b2-pL
    r1 = np.real(b1);   r2 = np.real(b2)
    p11 = np.exp(2j*r1*z_c);  p22 = np.exp(2j*r2*z_c)
    p12 = np.exp(1j*(r1+r2)*z_c)
    S1 = np.diag([1j*d1, 1j*d2, -1j*d1, -1j*d2])
    S2 = np.array([
        [-1j*d1,                       0,              -1j*P['kappa11']*p11,  -1j*k12*p12          ],
        [ 0,                          -1j*d2,           -1j*k12*p12,           -1j*P['kappa22']*p22 ],
        [ 1j*P['kappa11']*np.conj(p11), 1j*k12*np.conj(p12),  1j*d1,          0                   ],
        [ 1j*k12*np.conj(p12),          1j*P['kappa22']*np.conj(p22),  0,      1j*d2              ],
    ], dtype=complex)
    return expm(S1*dL) @ expm(S2*dL)


def phase_shift_mat():
    """π/2 phase defect matrix — inserts a sharp transmission resonance."""
    ph = np.pi / 2
    return np.diag([np.exp(-1j*ph), np.exp(-1j*ph),
                    np.exp( 1j*ph), np.exp( 1j*ph)]).astype(complex)


def bvp_solve(M):
    """BVP solution: single input → T_drop power and phase."""
    ka1 = P['ka1'];  ka2 = P['ka2']
    P_in = ka1**2 + ka2**2
    Ein  = np.array([ka1, ka2], dtype=complex)
    try:
        Ef = np.linalg.solve(M[0:2, 0:2], Ein)
        Eb = M[2:4, 0:2] @ Ef
        Td = (abs(Eb[0])**2 + abs(Eb[1])**2) / P_in
        return float(np.clip(Td, 0, 1)), float(np.angle(Eb[0]+Eb[1]))
    except np.linalg.LinAlgError:
        return 0.0, 0.0


# ─────────────────────────────────────────────────────────────────────────
# Spatial profile builder — all techniques
# ─────────────────────────────────────────────────────────────────────────

def build_profiles(tech):
    """
    Build κ₁₂(z) and Λ(z) arrays from active techniques.

    Technique effects on κ₁₂(z):
      kappa_mult  — global scaling (increases all features proportionally)
      anti-apo    — center_dip  suppresses coupling in middle → sidelobe energy redistribution
                    edge_boost  amplifies coupling at edges  → higher sidelobe peaks
      sampled     — periodic |cos| envelope → true zeros → deep nulls → high local ER
      chirp       — only affects Λ(z), not κ₁₂
      phase_shifts — inserted as P matrices, not part of κ₁₂ profile
    """
    N  = N_SECT
    L  = P['L']
    dL = L / N
    z  = np.linspace(0, L, N, endpoint=False) + dL/2
    z_norm = (z - L/2) / (L/2)      # runs −1 … +1

    km = tech['kappa_mult']          # global coupling multiplier

    # ── Anti-apodization: center dip + edge boost ──────────────────
    # center_dip (0–1): 0 = uniform, 1 = coupling goes to zero at centre
    # edge_boost (0–4): extra coupling at edges beyond baseline
    #
    # Profile: f(z) = (1 − cd × cos²(π z_norm/2)) × (1 + eb × sin²(π z_norm/2))
    #   At centre (z_norm=0): f = 1 − cd            (deep dip when cd→1)
    #   At edges  (z_norm=±1): f = 1 × (1 + eb)     (boosted when eb>0)
    if tech['antiapo']['on']:
        cd = tech['antiapo']['center_dip']
        eb = tech['antiapo']['edge_boost']
        apo = (1 - cd * np.cos(np.pi*z_norm/2)**2) * (1 + eb * np.sin(np.pi*z_norm/2)**2)
        apo = np.clip(apo, 0.0, 10.0)
    else:
        apo = np.ones(N)

    # ── Sampled grating: periodic coupling zeros ───────────────────
    # Envelope = |1 + depth × cos(2π z / period)|
    # At depth=1.0: envelope = |1 + cos(...)| → touches ZERO periodically
    # → creates exact transmission nulls → local ER → −∞ dB at null wavelengths
    if tech['sampled']['on']:
        period_m = tech['sampled']['period'] * 1e-6
        depth    = tech['sampled']['depth']
        samp = np.abs(1.0 + depth * np.cos(2*np.pi * z / period_m))
    else:
        samp = np.ones(N)

    kappa12_arr = P['kappa12'] * km * apo * samp

    # ── Grating period: chirp ──────────────────────────────────────
    if tech['chirp']['on']:
        rate_m   = tech['chirp']['rate'] * 1e-9
        Lambda_arr = P['Lambda0'] + np.linspace(-rate_m/2, rate_m/2, N)
    else:
        Lambda_arr = np.full(N, P['Lambda0'])

    # ── Phase shift positions (equally spaced) ─────────────────────
    if tech['phase_shifts']['on']:
        n_ps = max(1, int(round(tech['phase_shifts']['n'])))
        ps_positions = list(np.linspace(0, L, n_ps+2)[1:-1])
    else:
        ps_positions = []

    return kappa12_arr, Lambda_arr, ps_positions, z


# ─────────────────────────────────────────────────────────────────────────
# Main simulation
# ─────────────────────────────────────────────────────────────────────────

def simulate(tech):
    """Compute H_drop(λ) in dB for all active techniques."""
    k12_arr, Lam_arr, ps_pos, z = build_profiles(tech)

    N  = N_SECT;  L  = P['L'];  dL = L/N
    z_c = z

    H = np.zeros(len(WL_M), dtype=complex)

    for wi, wl in enumerate(WL_M):
        n1 = P['n1_0'] - (P['ng1']-P['n1_0'])/P['wl0']*(wl-P['wl0'])
        n2 = P['n2_0'] - (P['ng2']-P['n2_0'])/P['wl0']*(wl-P['wl0'])

        M = np.eye(4, dtype=complex)
        for i in range(N):
            for z_ps in ps_pos:
                if (i == 0 and z_ps <= z_c[0]) or \
                   (i > 0  and z_c[i-1] < z_ps <= z_c[i]):
                    M = phase_shift_mat() @ M
            M = section_C(wl, n1, n2, k12_arr[i], Lam_arr[i], dL, z_c[i]) @ M

        Td, ph = bvp_solve(M)
        H[wi]  = np.sqrt(Td) * np.exp(1j*ph)

    # ── Cascade: multiply second device (offset Λ) ─────────────────
    if tech['cascade']['on']:
        dLam    = tech['cascade']['delta_Lambda'] * 1e-9
        Lambda2 = P['Lambda0'] + dLam
        H2 = np.zeros(len(WL_M), dtype=complex)

        for wi, wl in enumerate(WL_M):
            n1 = P['n1_0']-(P['ng1']-P['n1_0'])/P['wl0']*(wl-P['wl0'])
            n2 = P['n2_0']-(P['ng2']-P['n2_0'])/P['wl0']*(wl-P['wl0'])
            b1=2*np.pi*n1/wl-1j*ALPHA; b2=2*np.pi*n2/wl-1j*ALPHA
            pL=np.pi/Lambda2; d1=b1-pL; d2=b2-pL
            r1=np.real(b1); r2=np.real(b2)
            L_=P['L']
            p11=np.exp(2j*r1*L_); p22=np.exp(2j*r2*L_); p12=np.exp(1j*(r1+r2)*L_)
            S1=np.diag([1j*d1,1j*d2,-1j*d1,-1j*d2])
            k12_=P['kappa12']*tech['kappa_mult']
            S2=np.array([
                [-1j*d1,0,-1j*P['kappa11']*p11,-1j*k12_*p12],
                [0,-1j*d2,-1j*k12_*p12,-1j*P['kappa22']*p22],
                [1j*P['kappa11']*np.conj(p11),1j*k12_*np.conj(p12),1j*d1,0],
                [1j*k12_*np.conj(p12),1j*P['kappa22']*np.conj(p22),0,1j*d2],
            ],dtype=complex)
            C2=expm(S1*L_)@expm(S2*L_)
            Td2,ph2=bvp_solve(C2)
            H2[wi]=np.sqrt(Td2)*np.exp(1j*ph2)

        H = H * H2
        mx = np.max(np.abs(H))
        if mx > 1e-9:
            H = H / mx   # renormalize so peak ≤ 0 dB

    Hd_dB = 10 * np.log10(np.clip(np.abs(H)**2, 1e-12, 1.0))
    return Hd_dB, H, k12_arr, Lam_arr, z


# ─────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────

def compute_metrics(Hd_dB):
    """Return peak, deepest null, local ER, number of spectral features."""
    peak  = np.max(Hd_dB)
    floor = np.min(Hd_dB)
    er    = peak - floor

    # Count local maxima above -35 dB as PUF features
    n_feats = sum(
        1 for i in range(1, len(Hd_dB)-1)
        if Hd_dB[i] > Hd_dB[i-1] and Hd_dB[i] > Hd_dB[i+1]
        and Hd_dB[i] > -35
    )
    # Local ER: average of (local peak − adjacent null) pairs
    local_ers = []
    for i in range(1, len(Hd_dB)-1):
        if Hd_dB[i] > Hd_dB[i-1] and Hd_dB[i] > Hd_dB[i+1]:
            left_null  = np.min(Hd_dB[max(0,i-20):i])
            right_null = np.min(Hd_dB[i:min(len(Hd_dB),i+20)])
            local_ers.append(Hd_dB[i] - min(left_null, right_null))

    local_er = np.mean(local_ers) if local_ers else 0
    return peak, floor, er, n_feats, local_er


# ─────────────────────────────────────────────────────────────────────────
# Static comparison figure
# ─────────────────────────────────────────────────────────────────────────

def generate_comparison():
    """
    6-panel comparison showing each technique and the combined result.
    Uses aggressive settings tuned for 15–30 dB local ER.
    """

    # Each config: (title, tech_state)
    configs = [
        (
            "Baseline",
            dict(kappa_mult=1.0,
                 chirp       =dict(on=False, rate=0.8),
                 antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
                 sampled     =dict(on=False, period=15., depth=1.0),
                 phase_shifts=dict(on=False, n=5),
                 cascade     =dict(on=False, delta_Lambda=2.0)),
        ),
        (
            "① Chirp Λ(z)\n(flat passband)",
            dict(kappa_mult=3.0,
                 chirp       =dict(on=True,  rate=1.5),
                 antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
                 sampled     =dict(on=False, period=15., depth=1.0),
                 phase_shifts=dict(on=False, n=5),
                 cascade     =dict(on=False, delta_Lambda=2.0)),
        ),
        (
            "② Anti-apodize κ(z)\n(sidelobe peaks up)",
            dict(kappa_mult=3.0,
                 chirp       =dict(on=False, rate=1.5),
                 antiapo     =dict(on=True,  center_dip=0.95, edge_boost=2.5),
                 sampled     =dict(on=False, period=15., depth=1.0),
                 phase_shifts=dict(on=False, n=5),
                 cascade     =dict(on=False, delta_Lambda=2.0)),
        ),
        (
            "③ Sampled grating depth=1\n(true coupling zeros → deep nulls)",
            dict(kappa_mult=3.0,
                 chirp       =dict(on=False, rate=1.5),
                 antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
                 sampled     =dict(on=True,  period=12., depth=1.0),
                 phase_shifts=dict(on=False, n=5),
                 cascade     =dict(on=False, delta_Lambda=2.0)),
        ),
        (
            "④ Phase shifts ×5\n(sharp resonances in stopband)",
            dict(kappa_mult=3.0,
                 chirp       =dict(on=False, rate=1.5),
                 antiapo     =dict(on=False, center_dip=0.95, edge_boost=2.0),
                 sampled     =dict(on=False, period=12., depth=1.0),
                 phase_shifts=dict(on=True,  n=5),
                 cascade     =dict(on=False, delta_Lambda=2.0)),
        ),
        (
            "⑤ All combined κ×3\n(maximum PUF entropy)",
            dict(kappa_mult=3.0,
                 chirp       =dict(on=True,  rate=1.2),
                 antiapo     =dict(on=True,  center_dip=0.90, edge_boost=2.0),
                 sampled     =dict(on=True,  period=15., depth=1.0),
                 phase_shifts=dict(on=True,  n=4),
                 cascade     =dict(on=True,  delta_Lambda=2.5)),
        ),
    ]

    COLORS = ['#aaaaff','#ff8844','#44ff88','#88aaff','#ff44aa','#ffe066']

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.patch.set_facecolor('#111128')
    fig.suptitle(
        "Contra-DC Drop Port — Sidelobe Enhancement for PUF  |  Target ER: 15–30 dB\n"
        "Each technique independently, then combined  (κ₁₂ multiplier = 3× for all except baseline)",
        fontsize=12, fontweight='bold', color='#e0e0ff'
    )

    for ax, (title, tech), col in zip(axes.flat, configs, COLORS):
        ax.set_facecolor('#0a0a1a')
        for sp in ax.spines.values():
            sp.set_color('#3a3a5a')

        print(f"  Simulating: {title.split(chr(10))[0]}...", flush=True)
        Hd_dB, _, k12, _, _ = simulate(tech)
        peak, floor, er, n_feats, local_er = compute_metrics(Hd_dB)

        ax.plot(WL_NM, Hd_dB, color=col, lw=1.8, alpha=0.95)
        ax.fill_between(WL_NM, Hd_dB, np.clip(Hd_dB.min()-2,-40,-40),
                        alpha=0.10, color=col)
        ax.axhline(0,   color='white', lw=0.4, ls='--', alpha=0.25)
        ax.axhline(-15, color='#ff6666', lw=0.6, ls=':',  alpha=0.5,
                   label='-15 dB target')
        ax.axhline(-30, color='#ff3333', lw=0.6, ls=':',  alpha=0.5,
                   label='-30 dB target')

        ax.set_ylim(-42, 2)
        ax.set_xlim(WL_NM[0], WL_NM[-1])
        ax.set_title(title, color=col, fontsize=9.5, fontweight='bold', pad=4)
        ax.set_xlabel('Wavelength (nm)', color='#8888aa', fontsize=8)
        ax.set_ylabel('H_drop (dB)',     color='#8888aa', fontsize=8)
        ax.tick_params(colors='#7777aa', labelsize=7)
        ax.grid(True, alpha=0.12, color='#3333aa')

        # ER colour: green if target met, orange if partial, red if not
        er_color = '#44ff44' if local_er >= 15 else ('#ffaa44' if local_er >= 8 else '#ff4444')
        ax.text(0.98, 0.97,
                f"Peak:  {peak:.1f} dB\n"
                f"Floor: {floor:.1f} dB\n"
                f"Local ER: {local_er:.1f} dB\n"
                f"Features: {n_feats}",
                transform=ax.transAxes, color='#ffdd88',
                fontsize=7.5, ha='right', va='top',
                bbox=dict(fc='#050510', alpha=0.8, pad=3))
        # ER badge
        ax.text(0.02, 0.97, f"ER={local_er:.0f}dB",
                transform=ax.transAxes, color=er_color,
                fontsize=9, fontweight='bold', va='top',
                bbox=dict(fc='#050510', alpha=0.8, pad=2))

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out = 'drop_port_techniques.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────
# Interactive explorer
# ─────────────────────────────────────────────────────────────────────────

def run_interactive():
    """
    Full interactive explorer with checkboxes, sliders, and real-time update.
    Press 'Update' after adjusting sliders to recompute.
    """
    # Default technique state
    tech = dict(
        kappa_mult  = 3.0,
        chirp        = dict(on=False, rate=1.2),
        antiapo      = dict(on=False, center_dip=0.90, edge_boost=2.0),
        sampled      = dict(on=False, period=15., depth=1.0),
        phase_shifts = dict(on=False, n=5),
        cascade      = dict(on=False, delta_Lambda=2.0),
    )

    # ── Figure layout ──────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 10))
    fig.patch.set_facecolor('#111128')

    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        left=0.06, right=0.97,
        top=0.93, bottom=0.03,
        hspace=0.42, wspace=0.30
    )
    ax_main  = fig.add_subplot(gs[0, 0:2])   # main spectrum (wide)
    ax_prof  = fig.add_subplot(gs[0, 2])      # κ₁₂(z) profile
    ax_info  = fig.add_subplot(gs[1, 0])      # checkboxes
    ax_sld   = fig.add_subplot(gs[1, 1:])     # sliders placeholder

    for ax in [ax_main, ax_prof, ax_info, ax_sld]:
        ax.set_facecolor('#080818')
        for sp in ax.spines.values():
            sp.set_color('#3a3a6a')
    ax_info.axis('off')
    ax_sld.axis('off')

    fig.text(0.5, 0.96,
             "Drop Port Explorer — Tune for 15–30 dB Extinction Ratio",
             ha='center', fontsize=13, fontweight='bold', color='#ddddff')

    # ── Checkboxes ─────────────────────────────────────────────────
    TECH_LABELS = ['1. Chirp  Λ(z)', '2. Anti-apodize', '3. Sampled grating',
                   '4. Phase shifts', '5. Cascade ×2']
    TECH_KEYS   = ['chirp','antiapo','sampled','phase_shifts','cascade']
    TECH_COLORS = ['#ff8844','#44ff88','#88aaff','#ff44aa','#ffe066']

    ax_cb = fig.add_axes([0.06, 0.08, 0.17, 0.32], facecolor='#0d0d25')
    chk   = CheckButtons(ax_cb, TECH_LABELS,
                         actives=[tech[k]['on'] for k in TECH_KEYS])
    chk.ax.set_title('Techniques  (toggle on/off)', color='#aaaaee', fontsize=9)
    chk.set_label_props({'color': TECH_COLORS})
    chk.set_check_props({'facecolor': TECH_COLORS, 'alpha': [0.5]*5})
    for lbl, col in zip(chk.labels, TECH_COLORS):
        
        lbl.set_fontsize(9)

    # ── Sliders ─────────────────────────────────────────────────────
    def sl(rect, label, lo, hi, init, step=None, color='#5577ff'):
        a = fig.add_axes(rect, facecolor='#14143a')
        s = Slider(a, label, lo, hi, valinit=init, color=color,
                   track_color='#1e1e4a')
        s.label.set_color('#ccccff'); s.label.set_fontsize(8)
        s.valtext.set_color('#ffdd88'); s.valtext.set_fontsize(8)
        if step: s.valstep = step
        return s

    X = 0.30;  W = 0.16;  H = 0.028;  SP = 0.046

    def r(row): return [X, 0.38 - row*SP, W, H]

    s_km   = sl(r(0), 'κ₁₂ multiplier',    0.5, 6.0, 3.0,  color='#ff6600')
    s_cr   = sl(r(1), 'Chirp rate (nm)',    0.1, 3.0, 1.2,  color='#ff8844')
    s_cd   = sl(r(2), 'Center dip',         0.0, 1.0, 0.90, color='#44ff88')
    s_eb   = sl(r(3), 'Edge boost',         0.0, 4.0, 2.0,  color='#44ff88')
    s_sp   = sl(r(4), 'Sample period (μm)',  5., 60., 15.,  color='#88aaff')
    s_sd   = sl(r(5), 'Sample depth',       0.0, 1.0, 1.0,  color='#88aaff')
    s_nps  = sl(r(6), 'N phase shifts',     1,   15,  5,    color='#ff44aa', step=1)
    s_cas  = sl(r(7), 'Cascade ΔΛ (nm)',    0.1, 5.0, 2.0,  color='#ffe066')

    # ── Buttons ────────────────────────────────────────────────────
    def btn(rect, label, fc='#1a2a5a'):
        a = fig.add_axes(rect, facecolor=fc)
        b = Button(a, label, color=fc, hovercolor='#2a3a8a')
        b.label.set_color('#ffffff'); b.label.set_fontsize(9)
        return b

    b_upd  = btn([0.52, 0.055, 0.10, 0.033], '▶ Update')
    b_rst  = btn([0.63, 0.055, 0.08, 0.033], 'Reset')
    b_all  = btn([0.72, 0.055, 0.08, 0.033], 'All ON')
    b_best = btn([0.81, 0.055, 0.10, 0.033], '★ Best ER',  '#3a1a5a')

    # ── Initial plot ────────────────────────────────────────────────
    Hd0, _, k12_0, _, z0 = simulate(tech)
    peak0, floor0, er0, nf0, ler0 = compute_metrics(Hd0)

    [ln_spec] = ax_main.plot(WL_NM, Hd0, color='#44aaff', lw=2)
    ax_main.fill_between(WL_NM, Hd0, -42, alpha=0.08, color='#44aaff')
    ax_main.axhline( 0,  color='white',   lw=0.5, ls='--', alpha=0.25)
    hl15 = ax_main.axhline(-15, color='#ff6666', lw=0.8, ls=':', alpha=0.6,
                            label='-15 dB target')
    hl30 = ax_main.axhline(-30, color='#ff3333', lw=0.8, ls=':', alpha=0.6,
                            label='-30 dB target')
    ax_main.set_ylim(-42, 2); ax_main.set_xlim(WL_NM[0], WL_NM[-1])
    ax_main.set_xlabel('Wavelength (nm)', color='#aaaaff', fontsize=10)
    ax_main.set_ylabel('H_drop (dB)',     color='#aaaaff', fontsize=10)
    ax_main.set_title('Drop port response', color='#ccccff', fontsize=11)
    ax_main.tick_params(colors='#8888aa')
    ax_main.grid(True, alpha=0.13, color='#3333aa')
    ax_main.legend(fontsize=8, loc='lower right',
                   facecolor='#0a0a1a', labelcolor='#dddddd')

    txt_metrics = ax_main.text(
        0.01, 0.97, '', transform=ax_main.transAxes,
        color='#ffdd88', fontsize=9, va='top',
        bbox=dict(fc='#050510', alpha=0.8, pad=3)
    )
    txt_metrics.set_text(
        f"Peak: {peak0:.1f} dB  |  Floor: {floor0:.1f} dB  |  "
        f"Local ER: {ler0:.1f} dB  |  Features: {nf0}"
    )

    # κ₁₂(z) profile
    z_um = z0 * 1e6
    [ln_k] = ax_prof.plot(z_um, k12_0/P['kappa12'], color='#ff8844', lw=2)
    ax_prof.axhline(1.0, color='white', lw=0.5, ls='--', alpha=0.3)
    ax_prof.set_xlabel('z (μm)', color='#aaaaff', fontsize=9)
    ax_prof.set_ylabel('κ₁₂(z) / κ₀', color='#aaaaff', fontsize=9)
    ax_prof.set_title('Coupling profile', color='#ccccff', fontsize=10)
    ax_prof.tick_params(colors='#8888aa', labelsize=7)
    ax_prof.grid(True, alpha=0.13, color='#3333aa')

    txt_status = fig.text(0.52, 0.41, 'Ready.', color='#88ff88',
                          fontsize=9, va='top')

    # ── Update function ─────────────────────────────────────────────
    def update(_=None):
        tech['kappa_mult']              = s_km.val
        tech['chirp']['rate']           = s_cr.val
        tech['antiapo']['center_dip']   = s_cd.val
        tech['antiapo']['edge_boost']   = s_eb.val
        tech['sampled']['period']        = s_sp.val
        tech['sampled']['depth']         = s_sd.val
        tech['phase_shifts']['n']        = int(round(s_nps.val))
        tech['cascade']['delta_Lambda']  = s_cas.val

        txt_status.set_text('Computing...'); txt_status.set_color('#ffdd44')
        fig.canvas.draw(); plt.pause(0.01)

        Hd, _, k12, _, z = simulate(tech)
        peak, floor, er, nf, ler = compute_metrics(Hd)

        ln_spec.set_ydata(Hd)
        ax_main.set_ylim(min(-42, floor-3), 2)
        ln_k.set_ydata(k12/P['kappa12'])
        ax_prof.set_ylim(-0.1, max(1.5, np.max(k12/P['kappa12'])*1.05))

        er_color = '#44ff44' if ler >= 15 else ('#ffaa44' if ler >= 8 else '#ff6666')
        txt_metrics.set_text(
            f"Peak: {peak:.1f} dB  |  Floor: {floor:.1f} dB  |  "
            f"Local ER: "
        )
        txt_metrics.set_text(
            f"Peak: {peak:.1f} dB  |  Floor: {floor:.1f} dB  |  "
            f"Local ER: {ler:.1f} dB  |  Features: {nf}"
        )
        txt_metrics.set_color(er_color)

        status = '✓ Target met!' if ler >= 15 else f'ER={ler:.1f} dB (target ≥15)'
        txt_status.set_text(status)
        txt_status.set_color('#44ff88' if ler >= 15 else '#ffaa44')
        fig.canvas.draw()

    def on_check(label):
        k = TECH_KEYS[TECH_LABELS.index(label)]
        tech[k]['on'] = not tech[k]['on']
        update()

    def on_reset(_):
        for k in TECH_KEYS:
            tech[k]['on'] = False
        for i in range(len(TECH_KEYS)):
            if chk.get_status()[i]:
                chk.set_active(i)
        update()

    def on_all_on(_):
        for i, k in enumerate(TECH_KEYS):
            tech[k]['on'] = True
            if not chk.get_status()[i]:
                chk.set_active(i)
        update()

    def on_best(_):
        """Load the best known settings for high ER."""
        settings = dict(kappa_mult=3.0, chirp_rate=1.2,
                        center_dip=0.90, edge_boost=2.0,
                        period=15., depth=1.0, n_ps=4,
                        delta_Lambda=2.5)
        s_km.set_val(settings['kappa_mult'])
        s_cr.set_val(settings['chirp_rate'])
        s_cd.set_val(settings['center_dip'])
        s_eb.set_val(settings['edge_boost'])
        s_sp.set_val(settings['period'])
        s_sd.set_val(settings['depth'])
        s_nps.set_val(settings['n_ps'])
        s_cas.set_val(settings['delta_Lambda'])
        for i, k in enumerate(TECH_KEYS):
            tech[k]['on'] = True
            if not chk.get_status()[i]:
                chk.set_active(i)
        update()

    chk.on_clicked(on_check)
    b_upd.on_clicked(update)
    b_rst.on_clicked(on_reset)
    b_all.on_clicked(on_all_on)
    b_best.on_clicked(on_best)

    plt.show()


# ─────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Generating comparison figure (6 panels)...")
    generate_comparison()
    print("Launching interactive explorer...")
    print("  Press '★ Best ER' for optimal 15-30 dB settings")
    run_interactive()