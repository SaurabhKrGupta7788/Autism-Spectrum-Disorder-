import os
import math
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from pathlib import Path
OUT_DIR = str(Path(__file__).resolve().parent.parent / "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------------------------------------------
# Editorial publication style (colorblind-safe Okabe-Ito inspired)
# Designed at ~1.4x target width so LaTeX scaling produces crisp 6.5-8pt type
# ------------------------------------------------------------------
INK = "#1F2937"
CRIMSON = "#B83227"
BLUE = "#1B6CA8"
AMBER = "#C97A10"
TEAL = "#0F766E"
SLATE = "#64748B"

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.75,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.8,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "legend.borderpad": 0.35,
    "grid.color": "#CBD5E1",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

def wilson_err(k, n, z=1.959963984540054):
    p = k / n
    denom = 1 + z**2 / n
    c = (p + z**2 / (2*n)) / denom
    h = z * math.sqrt((p*(1-p) + z**2/(4*n)) / n) / denom
    return p, p - max(0.0, c-h), min(1.0, c+h) - p

def hm_se(auc, n1, n0):
    q1 = auc / (2 - auc)
    q2 = (2 * auc**2) / (1 + auc)
    v = (auc*(1-auc) + (n1-1)*(q1-auc**2) + (n0-1)*(q2-auc**2)) / (n1*n0)
    return math.sqrt(max(v, 0.0))

def save(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=220)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


# ==================================================================
# FIGURE 1: Cross-Modality Audit Overview & Attrition Schematic
# ==================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(10.6, 4.15))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#FFFFFF", ec=SLATE, tc=INK, lw=1.05):
        rect = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w/2, y + h - 1.35, title, ha="center", va="top",
                fontsize=7.6, fontweight="bold", color=tc)
        ax.text(x + w/2, y + (h - 2.35)/2 + 0.15, body, ha="center", va="center",
                fontsize=6.5, color="#334155", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#475569"):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>,head_length=4.5,head_width=2.8",
                              color=color, linewidth=1.1, mutation_scale=1.0)
        ax.add_patch(arr)

    cols = [
        (1.0,  24.0, "1. Public Datasets (Disjoint)"),
        (28.0, 24.5, "2. Integrity & Provenance Audit"),
        (55.5, 24.0, "3. Controlled Evaluation"),
        (82.5, 24.5, "4. Primary Audit Finding"),
    ]
    for hx, hw, htxt in cols:
        ax.text(hx + hw/2, 40.0, htxt, ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=INK)
        ax.plot([hx, hx + hw], [38.5, 38.5], color="#94A3B8", lw=0.9)

    # Track A
    box(1.0, 29.4, 24.0, 7.6, "Track A: Static Faces",
        "Piosenka / Mendeley (nfcv6x8n7h.1)\n2,936 RGB imgs (1,468 / 1,468)\nSplit: 2,536 tr / 100 val / 300 te",
        fc="#FEF2F2", ec=CRIMSON, tc=CRIMSON)
    box(28.0, 29.4, 24.5, 7.6, "Provenance & Mask Audit",
        "Web-scraped; no consent or IDs\nMediaPipe 468 lm: 2,933 / 2,936\n3 failed images dropped in ViT-R",
        fc="#FFFFFF", ec=CRIMSON)
    box(55.5, 29.4, 24.0, 7.6, "ViT-B vs. ViT-R Ablation",
        "Layers 0–7 frozen (33.5% train.)\nPlain ViT-B: 90.00% (n=300)\nViT-R: 87.33% → 89.33% (n_tr=2,533)",
        fc="#FFFFFF", ec=SLATE)
    box(82.5, 29.4, 24.5, 7.6, "Null Gain + Ethical Flag",
        "Δ = −0.67 pp (2/300 imgs, noise)\nλ stagnates at shared LR (Δ=0.0007)\n2023–26 retraction context",
        fc="#FEF2F2", ec=CRIMSON, tc=CRIMSON)
    for x1, x2 in [(25.35, 27.65), (52.85, 55.15), (79.85, 82.15)]:
        arrow(x1, 33.2, x2, 33.2, CRIMSON)

    # Track B
    box(1.0, 19.6, 24.0, 7.6, "Track B: Eye Tracking",
        "Cilia et al. (2022), Figshare\nSMI RED-M 60 Hz; 25 CSVs\n59 reg. (29 ASD / 30 TD); 1.35M rows",
        fc="#EFF6FF", ec=BLUE, tc=BLUE)
    box(28.0, 19.6, 24.5, 7.6, "Schema, Dropout & Sex Audit",
        "File 8 ≡ File 11; 15/23 copy L/R\n73 time reversals; F22: 0 ASD win.\nSex OR=8.17; loss 34% vs 10%",
        fc="#FFFFFF", ec=BLUE)
    box(55.5, 19.6, 24.0, 7.6, "Confounder-Controlled CV",
        "Resid. LR (n=56, 20×5-fold)\nUnmatched GRU (n=55, 2,693 win.)\nMatched loss≤0.10 (n=44, 1,172 win.)",
        fc="#FFFFFF", ec=SLATE)
    box(82.5, 19.6, 24.5, 7.6, "Collapse Under Control",
        "Lost-only AUC 0.846 > GRU 0.811\nResid. drops 0.879 → 0.677\nMatched GRU: AUC 0.468 (chance)",
        fc="#EFF6FF", ec=BLUE, tc=BLUE)
    for x1, x2 in [(25.35, 27.65), (52.85, 55.15), (79.85, 82.15)]:
        arrow(x1, 23.4, x2, 23.4, BLUE)

    # Track C
    box(1.0, 9.8, 24.0, 7.6, "Track C: 3D Gait (Kinect v2)",
        "Al-Jubouri et al. (2021), Dryad\n800 rows × 1,259 feat. (0 NaN)\n100 purp. children (50/50) × 8",
        fc="#ECFDF5", ec=TEAL, tc=TEAL)
    box(28.0, 9.8, 24.5, 7.6, "Bijection & Dup. Forensics",
        "800-to-800 raw map (6 ε-tol.)\n45 cross-child groups (119 rows)\nUnion-Find: 100 → 88 clusters",
        fc="#FFFFFF", ec=TEAL)
    box(55.5, 9.8, 24.0, 7.6, "Dup.-Aware CV & Transfer",
        "Naive vs 88-cluster 5-fold CV\nCP09 w/o 12 gait sum. (1,247 f.)\n10 phone clips + 100 Kinect vid.",
        fc="#FFFFFF", ec=SLATE)
    box(82.5, 9.8, 24.5, 7.6, "Leakage & Transfer Penalty",
        "LR 92.5% → 87.6% (2.5× SD)\nT_1 = 40/64 Fold 5 errors (62.5%)\n0-overlap 10%; 2D-harm. 70.0%",
        fc="#ECFDF5", ec=TEAL, tc=TEAL)
    for x1, x2 in [(25.35, 27.65), (52.85, 55.15), (79.85, 82.15)]:
        arrow(x1, 13.6, x2, 13.6, TEAL)

    # Bottom barrier banner
    banner = FancyBboxPatch(
        (1.0, 1.0), 106.0, 6.4, boxstyle="round,pad=0.3,rounding_size=0.8",
        facecolor="#FFFBEB", edgecolor=AMBER, linewidth=1.2, linestyle="--"
    )
    ax.add_patch(banner)
    ax.text(54.0, 5.2, "Cross-Modal Integration Barrier: Zero Overlapping Participants Across Tracks A, B, and C",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400E")
    ax.text(54.0, 2.7, "Data-level, feature-level (0/1,259 shared Kinect–MediaPipe names), and empirical decision-level late fusion are infeasible on public data;\nlate fusion is deferred to a powered prospective synchronized cohort (N = 202–234, Section VII).",
            ha="center", va="center", fontsize=6.6, color="#78350F", linespacing=1.35)

    save(fig, "fig1_audit_overview")


# ==================================================================
# FIGURE 2: Track A Training Dynamics, Lambda, Test Comparison
# ==================================================================
def make_fig2():
    ep = np.arange(1, 11)
    vitb_tr_l = [0.6056, 0.4056, 0.3019, 0.2235, 0.1507, 0.0951, 0.0628, 0.0428, 0.0327, 0.0252]
    vitb_va_l = [0.4869, 0.3860, 0.3276, 0.3116, 0.3306, 0.3378, 0.3390, 0.3387, 0.3135, 0.3356]
    r1_va_l   = [0.4992, 0.3984, 0.3623, 0.3324, 0.3883, 0.4442, 0.6515, 0.5489, 0.5673, 0.6264]
    r1_lam    = [0.5004, 0.5006, 0.5005, 0.5006, 0.5006, 0.5006, 0.5006, 0.5007, 0.5007, 0.5007]
    r2_va_l   = [0.4881, 0.4012, 0.4286, 0.3936, 0.4130, 0.3646, 0.3835, 0.4057, 0.4109, 0.4464]
    r2_lam    = [0.5611, 0.4797, 0.4733, 0.4568, 0.5672, 0.5502, 0.5510, 0.5395, 0.5545, 0.5556]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2),
                             gridspec_kw={"width_ratios": [1.12, 1.02, 1.08], "wspace": 0.32})

    # (a)
    ax = axes[0]
    ax.plot(ep, vitb_tr_l, color=BLUE, ls="--", lw=1.35, marker="o", ms=3.5, label="ViT-B train")
    ax.plot(ep, vitb_va_l, color=BLUE, ls="-",  lw=1.6, marker="o", ms=3.8, label="ViT-B val")
    ax.plot(ep, r1_va_l,   color=AMBER, ls="-", lw=1.45, marker="^", ms=3.8, label="ViT-R (shared) val")
    ax.plot(ep, r2_va_l,   color=CRIMSON, ls="-", lw=1.5, marker="s", ms=3.3, label="ViT-R (500× LR) val")
    ax.axvline(9, color=BLUE, ls=":", lw=0.9, alpha=0.65)
    ax.annotate("Best ViT-B\n(ep 9, 91%)", xy=(9, 0.3135), xytext=(6.2, 0.195),
                fontsize=6.4, color=BLUE, ha="center",
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("(a) Train–Val Loss Divergence", pad=7)
    ax.set_xticks(ep)
    ax.set_ylim(0, 0.72)
    ax.grid(axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), fontsize=6.1, ncol=1)

    # (b)
    ax = axes[1]
    ax.axhline(0.5, color=SLATE, ls="--", lw=1.0, label=r"Init $\lambda_0=0.500$")
    ax.plot(ep, r1_lam, color=AMBER, lw=1.6, marker="^", ms=3.8, label=r"Shared ($\eta_\lambda=2\times10^{-5}$)")
    ax.plot(ep, r2_lam, color=CRIMSON, lw=1.6, marker="s", ms=3.5, label=r"Dedicated ($\eta_\lambda=10^{-2}$)")
    ax.scatter([7], [0.5510], s=78, marker="*", color=TEAL, zorder=6, label="Best val (ep 7, 0.551)")
    ax.annotate(r"$\Delta = +0.0007$", xy=(8.0, 0.501), xytext=(7.2, 0.520),
                fontsize=6.5, color="#92400E", ha="center", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.8))
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Region-weight scalar $\lambda$")
    ax.set_title(r"(b) Dynamics of $\lambda$", pad=7)
    ax.set_xticks(ep)
    ax.set_ylim(0.432, 0.605)
    ax.grid(axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, fontsize=6.1)

    # (c)
    ax = axes[2]
    labels = ["Plain\nViT-B", "ViT-R\n(shared LR)", "ViT-R\n(500× LR)"]
    x = np.arange(3)
    w = 0.35
    accs, alo, ahi = zip(*[wilson_err(270, 300), wilson_err(262, 300), wilson_err(268, 300)])
    aucs = [0.9599, 0.9432, 0.9601]
    ause = [1.959964 * hm_se(a, 150, 150) for a in aucs]

    ax.bar(x - w/2, accs, w, color=BLUE, edgecolor="white", lw=0.6,
           yerr=[alo, ahi], capsize=2.8, error_kw=dict(lw=0.95, ecolor=INK), label="Accuracy (Wilson 95% CI)")
    ax.bar(x + w/2, aucs, w, color=TEAL, edgecolor="white", lw=0.6,
           yerr=ause, capsize=2.8, error_kw=dict(lw=0.95, ecolor=INK), label="ROC-AUC (HM 95% CI)")
    for i in range(3):
        ax.text(x[i] - w/2, accs[i] + ahi[i] + 0.008, f"{accs[i]*100:.1f}%", ha="center", va="bottom",
                fontsize=6.2, color=BLUE, fontweight="bold")
        ax.text(x[i] + w/2, aucs[i] + ause[i] + 0.008, f"{aucs[i]:.3f}", ha="center", va="bottom",
                fontsize=6.2, color=TEAL, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylabel("Held-out test score (n = 300)")
    ax.set_title("(c) Overlapping Test 95% CIs", pad=7)
    ax.set_ylim(0.78, 1.035)
    ax.grid(axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=1, fontsize=6.2)

    save(fig, "fig2_track_a_vit")


# ==================================================================
# FIGURE 3: Track B Confounder Decomposition & GRU Collapse
# Sized at 1:1 IEEE full text width (7.25 in) — 2-row zero-overlap layout
# ==================================================================
def make_fig3():
    fig = plt.figure(figsize=(7.25, 5.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.06],
                          width_ratios=[1.30, 0.90],
                          hspace=0.46, wspace=0.30,
                          left=0.25, right=0.97, top=0.94, bottom=0.10)

    # (a) Per-file ASD vs TD missing-gaze rate (24 deduplicated CSVs, FYP_2 Cell 25)
    ax = fig.add_axes([0.075, 0.56, 0.495, 0.38])
    files_data = [
        (1, 0.44, 0.16), (2, 0.38, 0.04), (3, 0.38, 0.12), (4, 0.42, 0.09),
        (5, 0.49, 0.06), (6, 0.38, 0.10), (7, 0.22, 0.06), (9, 0.20, 0.05),
        (10, 0.41, 0.09), (11, 0.24, 0.09), (12, 0.23, 0.03), (13, 0.23, 0.03),
        (14, 0.35, np.nan), (15, np.nan, 0.02), (16, 0.40, 0.16), (17, 0.37, 0.20),
        (18, 0.32, 0.06), (19, 0.32, 0.05), (20, 0.43, 0.25), (21, 0.41, 0.16),
        (22, 0.38, 0.05), (23, 0.31, 0.16), (24, 0.40, 0.08), (25, 0.37, 0.12),
    ]
    mixed = [d for d in files_data if not (np.isnan(d[1]) or np.isnan(d[2]))]
    single = [d for d in files_data if (np.isnan(d[1]) or np.isnan(d[2]))]
    mixed.sort(key=lambda d: d[1] - d[2])
    ordered = single + mixed
    ys = np.arange(len(ordered))
    for i, (fid, asd_l, td_l) in enumerate(ordered):
        if not np.isnan(asd_l) and not np.isnan(td_l):
            ax.plot([td_l, asd_l], [i, i], color="#94A3B8", lw=1.05, zorder=1)
        if not np.isnan(asd_l):
            ax.scatter([asd_l], [i], color=CRIMSON, s=22, zorder=3, label="ASD" if i == 10 else None)
        if not np.isnan(td_l):
            ax.scatter([td_l], [i], color=BLUE, s=20, marker="s", zorder=3, label="TD" if i == 10 else None)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"F{d[0]}{'*' if d[0]==22 else ''}" for d in ordered], fontsize=6.0)
    ax.set_xlabel("Mean missing-gaze fraction (lost)", fontsize=8.0, labelpad=3)
    ax.set_title("(a) Dropout Gap (24 Dedup. CSVs)", fontsize=9.0, pad=6)
    ax.tick_params(axis="x", labelsize=7.4)
    ax.set_xlim(-0.02, 0.56)
    ax.set_ylim(-0.9, 25.3)
    ax.grid(axis="x")
    ax.text(0.545, 0.7, "F14/F15:\nsingle-class", fontsize=6.4, ha="right", va="center", color=SLATE)
    ax.text(0.01, 24.15, "22/22 mixed: ASD > TD", fontsize=6.5, ha="left", va="center",
            color=CRIMSON, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#FECACA", lw=0.65))
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.14), ncol=1, fontsize=6.8,
              framealpha=0.95)

    # (b) Sex imbalance
    ax = fig.add_axes([0.655, 0.56, 0.315, 0.38])
    cohorts = ["Reg.\n(n=59)", "Good-12\n(n=56)", "Matched\n(n=44)"]
    asd_m = [100*25/29, 100*23/27, 100*16/17]
    td_m  = [100*13/30, 100*13/29, 100*12/27]
    xc = np.arange(3)
    w = 0.36
    ax.bar(xc - w/2, asd_m, w, color=CRIMSON, edgecolor="white", lw=0.6, label="ASD")
    ax.bar(xc + w/2, td_m,  w, color=BLUE, edgecolor="white", lw=0.6, label="TD")
    ors = ["OR=8.2\np<.001", "OR=7.1\np=.002", "OR=20.0\np=.001"]
    for i in range(3):
        ax.text(xc[i]-w/2, asd_m[i]+2.2, f"{asd_m[i]:.0f}%", ha="center", va="bottom",
                fontsize=6.6, color=CRIMSON, fontweight="bold")
        ax.text(xc[i]+w/2, td_m[i]/2.0,  f"{td_m[i]:.0f}%",  ha="center", va="center",
                fontsize=6.6, color="white", fontweight="bold")
        ax.text(xc[i], 116.5, ors[i], ha="center", va="center", fontsize=6.2, color=INK,
                linespacing=1.18)
    ax.axhline(50, color=SLATE, ls=":", lw=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(cohorts, fontsize=7.2)
    ax.set_ylabel("Percent male (%)", fontsize=8.0, labelpad=2)
    ax.tick_params(axis="y", labelsize=7.2)
    ax.set_ylim(0, 132)
    ax.set_title("(b) Sex Confounder", fontsize=9.0, pad=6)
    ax.grid(axis="y")

    # (c) Full-width ROC-AUC forest plot
    ax = fig.add_axes([0.305, 0.105, 0.655, 0.34])
    items = [
        ("Matched GRU 4-ch (n=44)",      0.468, 17, 27, CRIMSON),
        ("Matched lost direct (n=44)",   0.460, 17, 27, SLATE),
        ("Matched gender direct (n=44)", 0.748, 17, 27, AMBER),
        ("GRU 4-ch, no mask (n=55)",     0.801, 27, 28, BLUE),
        ("GRU 5-ch, w/ mask (n=55)",     0.811, 27, 28, BLUE),
        ("Lost-only LR CV (n=55)",       0.846, 27, 28, TEAL),
        ("Male-only lost direct (n=36)", 0.910, 23, 13, TEAL),
        ("Lost + sex LR CV (n=56)",      0.884, 27, 29, AMBER),
        ("Lost + resid. LR CV (n=56)",   0.858, 27, 29, TEAL),
        ("Resid. 9 feat. LR CV (n=56)",  0.677, 27, 29, CRIMSON),
        ("9 eye feat. LR CV (n=56)",     0.879, 27, 29, BLUE),
        ("Lost-only LR CV (n=56)",       0.853, 27, 29, TEAL),
    ]
    y_pos = np.arange(len(items))
    ax.axvline(0.5, color=CRIMSON, ls="--", lw=1.1, alpha=0.85)
    for i, (lbl, auc, n1, n0, col) in enumerate(items):
        se = hm_se(auc, n1, n0)
        lo = max(0.0, auc - 1.959964*se)
        hi = min(1.0, auc + 1.959964*se)
        ax.plot([lo, hi], [i, i], color=col, lw=1.8)
        ax.scatter([auc], [i], color=col, s=30, zorder=4)
        if hi < 0.96:
            ax.text(hi + 0.012, i, f"{auc:.3f}", va="center", ha="left", fontsize=6.7, color=col, fontweight="bold")
        else:
            ax.text(lo - 0.012, i, f"{auc:.3f}", va="center", ha="right", fontsize=6.7, color=col, fontweight="bold")
    ax.axhline(2.5, color="#CBD5E1", lw=0.85)
    ax.axhline(5.5, color="#CBD5E1", lw=0.85)
    ax.axhline(6.5, color="#CBD5E1", lw=0.85)
    ax.text(0.50, 11.95, "Chance (0.50)", ha="center", va="bottom", fontsize=6.6,
            color=CRIMSON, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.9))
    ax.set_yticks(y_pos)
    ax.set_yticklabels([it[0] for it in items], fontsize=7.2)
    ax.tick_params(axis="x", labelsize=7.4)
    ax.set_xlim(0.24, 1.06)
    ax.set_ylim(-0.7, 12.6)
    ax.set_xlabel("ROC-AUC (95% Hanley–McNeil CI)", fontsize=8.0, labelpad=3)
    ax.set_title("(c) Collapse Under Confounder Control", fontsize=9.0, pad=6)
    ax.grid(axis="x")

    handles = [
        mpatches.Patch(color=TEAL, label="Dropout baseline"),
        mpatches.Patch(color=BLUE, label="Gaze / GRU"),
        mpatches.Patch(color=AMBER, label="Sex / +sex"),
        mpatches.Patch(color=CRIMSON, label="Resid. / collapsed"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=4, fontsize=6.8)

    fig.savefig(os.path.join(OUT_DIR, "fig3_track_b_confounders.pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(OUT_DIR, "fig3_track_b_confounders.png"), dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig3_track_b_confounders.pdf/.png")


# ==================================================================
# FIGURE 4: Track C Duplicate Topology, Leakage Penalty, Ablation
# Sized at 1:1 IEEE full text width (7.25 in) — spacious 2-row layout
# ==================================================================
def make_fig4():
    fig = plt.figure(figsize=(7.25, 5.15))

    # (a) Full-width spacious topology graph (top row)
    ax = fig.add_axes([0.02, 0.50, 0.96, 0.45])
    ax.set_xlim(0, 14.8)
    ax.set_ylim(0, 5.15)
    ax.axis("off")
    ax.set_title("(a) Exact Topology of All 7 Cloned-Child Clusters (19 Purported IDs → 7 Disjoint Clusters)",
                 fontsize=9.2, fontweight="bold", pad=4)

    def draw_cluster(nodes, edges, color, fc, title, box_rect, title_fs=7.0, rad=0.35, edge_fs=6.1, node_fs=6.5):
        bx, by, bw, bh = box_rect
        r = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.08,rounding_size=0.22",
                           facecolor=fc, edgecolor=color, lw=1.1, alpha=0.95)
        ax.add_patch(r)
        ax.text(bx + bw/2, by + bh - 0.16, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=color)
        for u, v, w_lbl in edges:
            x1, y1 = nodes[u]
            x2, y2 = nodes[v]
            ax.plot([x1, x2], [y1, y2], color=color, lw=1.25, alpha=0.72, zorder=2)
            if w_lbl:
                mx, my = (x1+x2)/2, (y1+y2)/2
                ax.text(mx, my, w_lbl, fontsize=edge_fs, ha="center", va="center", color=INK, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.92), zorder=3)
        for name, (nx, ny) in nodes.items():
            circ = plt.Circle((nx, ny), rad, facecolor="white", edgecolor=color, lw=1.25, zorder=4)
            ax.add_patch(circ)
            ax.text(nx, ny, name, ha="center", va="center", fontsize=node_fs, fontweight="bold", color=INK, zorder=5)

    # TD 5-child mega-cluster {T1, T7, T16, T20, T29} -> 40 rows
    n_t1 = {"T1": (2.30, 3.65), "T7": (0.85, 2.55), "T16": (3.75, 2.55),
            "T20": (1.35, 1.25), "T29": (3.25, 1.25)}
    e_t1 = [
        ("T1","T7","5"), ("T1","T16","5"), ("T1","T20",""), ("T1","T29",""),
        ("T7","T16","6"), ("T7","T20",""), ("T7","T29",""), ("T16","T20",""), ("T16","T29",""), ("T20","T29","6")
    ]
    draw_cluster(n_t1, e_t1, CRIMSON, "#FEF2F2", r"TD $T_1$ ($k{=}5$, 40 rows)", (0.18, 0.68, 4.24, 4.02),
                 title_fs=7.1, rad=0.36, edge_fs=6.0, node_fs=6.4)

    # TD triple T2 (clean gap above T4)
    n_t2 = {"T2": (6.40, 3.92), "T26": (5.38, 3.16), "T40": (7.42, 3.16)}
    e_t2 = [("T2","T26","5"), ("T2","T40","5"), ("T26","T40","6")]
    draw_cluster(n_t2, e_t2, BLUE, "#EFF6FF", r"TD $T_2$ ($k{=}3$, 24 rows)", (4.82, 2.76, 3.16, 1.94),
                 title_fs=6.8, rad=0.31, edge_fs=5.9, node_fs=6.1)

    # TD triple T4
    n_t4 = {"T4": (6.40, 1.80), "T23": (5.38, 1.06), "T28": (7.42, 1.06)}
    e_t4 = [("T4","T23","7"), ("T4","T28","7"), ("T23","T28","7")]
    draw_cluster(n_t4, e_t4, BLUE, "#EFF6FF", r"TD $T_4$ ($k{=}3$, 24 rows)", (4.82, 0.68, 3.16, 1.84),
                 title_fs=6.8, rad=0.31, edge_fs=5.9, node_fs=6.1)

    # Four pairs cleanly separated in a generous 2x2 grid (zero overlap!)
    pairs = [
        ("T13", "T14", "7", BLUE, "#EFF6FF", 8.42, 2.78, r"TD $T_{13}$ ($k{=}2$, 16 rows)"),
        ("A1",  "A34", "6", TEAL, "#ECFDF5", 11.68, 2.78, r"ASD $A_1$ ($k{=}2$, 16 rows)"),
        ("A7",  "A18", "6", TEAL, "#ECFDF5", 8.42, 0.68, r"ASD $A_7$ ($k{=}2$, 16 rows)"),
        ("A30", "A40", "7", TEAL, "#ECFDF5", 11.68, 0.68, r"ASD $A_{30}$ ($k{=}2$, 16 rows)"),
    ]
    for u, v, w_lbl, col, fc, bx, by, ttl in pairs:
        draw_cluster({u: (bx+0.78, by+0.76), v: (bx+2.14, by+0.76)}, [(u, v, w_lbl)], col, fc, ttl,
                     (bx, by, 2.92, 1.92), title_fs=6.6, rad=0.34, edge_fs=6.1, node_fs=6.3)

    ax.text(7.40, 0.25, "Edge labels = exact shared rows out of 8.  + 81 singleton IDs (648 rows) = 88 disjoint clusters (47 ASD, 41 TD).",
            ha="center", va="center", fontsize=6.7, color=SLATE)

    # (b) Naive vs Duplicate-aware CV (bottom-left)
    ax = fig.add_axes([0.085, 0.12, 0.365, 0.30])
    models = ["Dummy\n(prior)", "Random\nForest", "Logistic\nReg. (L2)"]
    naive_a = [0.5000, 0.9000, 0.9250]
    naive_s = [0.0000, 0.0247, 0.0420]
    dup_a   = [0.4612, 0.8136, 0.8760]
    dup_s   = [0.0375, 0.0811, 0.1031]
    xm = np.arange(3)
    w = 0.35
    ax.bar(xm - w/2, naive_a, w, color=SLATE, edgecolor="white", lw=0.6,
           yerr=naive_s, capsize=3.0, error_kw=dict(lw=1.0, ecolor=INK), label="Naive (100 IDs)")
    ax.bar(xm + w/2, dup_a,   w, color=TEAL, edgecolor="white", lw=0.6,
           yerr=dup_s, capsize=3.0, error_kw=dict(lw=1.0, ecolor=INK), label="Dup.-aware (88 cl.)")
    ax.annotate("−8.6 pp\n(3.3× SD)", xy=(1+w/2, 0.72), xytext=(1.02, 0.50),
                ha="center", fontsize=6.5, color=CRIMSON, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#FECACA", lw=0.65, alpha=0.95))
    ax.annotate("−4.9 pp\n(2.5× SD)", xy=(2+w/2, 0.76), xytext=(2.02, 0.50),
                ha="center", fontsize=6.5, color=CRIMSON, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#FECACA", lw=0.65, alpha=0.95))
    ax.set_xticks(xm)
    ax.set_xticklabels(models, fontsize=7.4)
    ax.tick_params(axis="y", labelsize=7.2)
    ax.set_ylabel("5-fold CV accuracy (± fold SD)", fontsize=7.9)
    ax.set_title("(b) Partition-Leakage Penalty", fontsize=9.0, pad=6)
    ax.set_ylim(0.32, 1.05)
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=6.8)

    # (c) Feature-group ablation (bottom-right)
    ax = fig.add_axes([0.60, 0.12, 0.37, 0.30])
    groups = [
        ("ROM (50)",              0.6536, 0.7291),
        ("Gait sum. (12)",        0.7847, 0.8460),
        ("3D coords (225)",       0.8341, 0.9090),
        ("Other stat. (972)",     0.8611, 0.9236),
        ("No gait (1,247)*",      0.8711, 0.9365),
        ("All feat. (1,259)",     0.8760, 0.9415),
    ]
    yg = np.arange(len(groups))
    h = 0.36
    ax.barh(yg - h/2, [g[1] for g in groups], h, color=BLUE, label="Accuracy")
    ax.barh(yg + h/2, [g[2] for g in groups], h, color=TEAL, label="ROC-AUC")
    for i, (_, acc, auc) in enumerate(groups):
        ax.text(acc + 0.008, i - h/2, f"{acc:.3f}", va="center", fontsize=6.5, color=BLUE, fontweight="bold")
        ax.text(auc + 0.008, i + h/2, f"{auc:.3f}", va="center", fontsize=6.5, color=TEAL, fontweight="bold")
    ax.set_yticks(yg)
    ax.set_yticklabels([g[0] for g in groups], fontsize=7.3)
    ax.tick_params(axis="x", labelsize=7.2)
    ax.set_xlim(0.55, 1.05)
    ax.set_xlabel("88-cluster 5-fold CV score", fontsize=7.9)
    ax.set_title("(c) Feature-Group Ablation", fontsize=9.0, pad=6)
    ax.grid(axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=6.8)

    fig.savefig(os.path.join(OUT_DIR, "fig4_track_c_duplicates.pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(OUT_DIR, "fig4_track_c_duplicates.png"), dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig4_track_c_duplicates.pdf/.png")


# ==================================================================
# FIGURE 5: Track C Fold-5 Error Anatomy & Cross-Sensor Transfer
# ==================================================================
def make_fig5():
    fig = plt.figure(figsize=(10.5, 3.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.06, 1.24], wspace=0.40)

    # (a) Fold-wise variance
    ax = fig.add_subplot(gs[0, 0])
    folds = np.array([1, 2, 3, 4, 5])
    f_acc = [0.9167, 0.9931, 0.8472, 0.9062, 0.6923]
    f_auc = [0.9813, 1.0000, 0.9240, 0.9823, 0.7951]
    ax.axvspan(4.60, 5.40, color="#FEE2E2", alpha=0.8, zorder=0)
    ax.plot(folds, f_auc, color=TEAL, lw=1.7, marker="s", ms=4.5, label="ROC-AUC (mean 0.937)")
    ax.plot(folds, f_acc, color=BLUE, lw=1.7, marker="o", ms=4.5, label="Accuracy (mean 0.871)")
    ax.axhline(0.8711, color=BLUE, ls=":", lw=0.9, alpha=0.7)
    for i in range(5):
        dy_a = -0.028 if i != 3 else -0.044
        ax.text(folds[i], f_acc[i]+dy_a, f"{f_acc[i]:.3f}", ha="center", va="top",
                fontsize=5.8, color=BLUE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.78) if i==3 else None)
        ax.text(folds[i], f_auc[i]+0.014, f"{f_auc[i]:.3f}", ha="center", va="bottom",
                fontsize=5.8, color=TEAL, fontweight="bold")
    ax.set_xticks(folds)
    ax.set_xticklabels([f"F{i}\n({n})" for i, n in zip(folds, [144,144,144,160,208])], fontsize=6.8)
    ax.set_ylabel("Score (CP09, 1,247 feat.)")
    ax.set_title("(a) Fold-Wise Variance", pad=7)
    ax.set_ylim(0.58, 1.07)
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=6.1)

    # (b) Error anatomy stacked bar
    ax = fig.add_subplot(gs[0, 1])
    t1_err = np.array([0, 0, 0, 0, 40])
    other_err = np.array([12, 1, 22, 15, 24])
    ax.bar(folds, other_err, width=0.58, color=SLATE, edgecolor="white", lw=0.6, label="Other clusters (74 err.)")
    ax.bar(folds, t1_err, width=0.58, bottom=other_err, color=CRIMSON, edgecolor="white", lw=0.6, label=r"TD cluster $T_1$ (k=5, 40 err.)")
    tot = t1_err + other_err
    for i in range(5):
        ax.text(folds[i], tot[i] + 1.6, f"{tot[i]}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK)
    ax.annotate("62.5% of F5\n(35.1% of all\n800-row err.)", xy=(4.70, 44), xytext=(2.85, 50),
                ha="center", va="center", fontsize=6.2, color=CRIMSON, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.85))
    ax.set_xticks(folds)
    ax.set_xticklabels([f"F{i}" for i in folds], fontsize=7.2)
    ax.set_ylabel("Misclassified recordings")
    ax.set_title("(b) Error Anatomy (114 / 800)", pad=7)
    ax.set_ylim(0, 86)
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=6.1)

    # (c) Sensor transfer comparison + miniature confusion matrices
    sub = gs[0, 2].subgridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.62, wspace=0.52)
    ax_bar = fig.add_subplot(sub[0, :])
    regimes = ["Kinect 3D\n(1,259 f.)", "Harm. 2D\n(110 vid.)", "Naive\n(10 clips)"]
    vals = [0.876, 0.700, 0.100]
    cols = [TEAL, AMBER, CRIMSON]
    xr = np.arange(3)
    ax_bar.bar(xr, vals, width=0.52, color=cols, edgecolor="white", lw=0.6)
    for i, v in enumerate(vals):
        ax_bar.text(xr[i], v + 0.035, f"{v*100:.1f}%", ha="center", va="bottom",
                    fontsize=6.8, fontweight="bold", color=cols[i])
    ax_bar.axhline(0.5, color=SLATE, ls=":", lw=0.85)
    ax_bar.set_xticks(xr)
    ax_bar.set_xticklabels(regimes, fontsize=6.6)
    ax_bar.set_ylabel("Accuracy")
    ax_bar.set_ylim(0, 1.15)
    ax_bar.set_title("(c) Cross-Sensor Transfer Gap", pad=7)
    ax_bar.grid(axis="y")

    def plot_cm(ax_c, cm, title, cmap="Blues"):
        ax_c.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max()*1.18)
        ax_c.set_xticks([0, 1]); ax_c.set_xticklabels(["TD", "ASD"], fontsize=6.2)
        ax_c.set_yticks([0, 1]); ax_c.set_yticklabels(["TD", "ASD"], fontsize=6.2)
        ax_c.set_title(title, fontsize=6.6, fontweight="bold", pad=3)
        ax_c.set_xlabel("Pred.", fontsize=6.2, labelpad=2)
        ax_c.set_ylabel("True", fontsize=6.2, labelpad=2)
        for r in range(2):
            for c in range(2):
                v = cm[r, c]
                ax_c.text(c, r, f"{v}", ha="center", va="center", fontsize=7.6, fontweight="bold",
                          color="white" if v > cm.max()*0.55 else INK)
        for sp in ax_c.spines.values():
            sp.set_visible(True); sp.set_color("#64748B"); sp.set_linewidth(0.6)

    plot_cm(fig.add_subplot(sub[1, 0]), np.array([[0, 5], [4, 1]]), "Naive 10-clip CM", "Reds")
    plot_cm(fig.add_subplot(sub[1, 1]), np.array([[32, 23], [10, 45]]), "Harm. 110-vid. CM", "Blues")

    save(fig, "fig5_track_c_fold_error")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Refined figures 1-5.")
