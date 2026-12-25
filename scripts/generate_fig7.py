import os
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats

OUT_DIR = str(Path(__file__).resolve().parent.parent / "figures")
os.makedirs(OUT_DIR, exist_ok=True)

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
    "font.size": 8.0,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.75,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.6,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "grid.color": "#CBD5E1",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig7():
    # Sized 1:1 for full IEEE text width (7.25 in) — 2-row spacious zero-overlap layout
    fig = plt.figure(figsize=(7.25, 6.00))

    # (a) Track B Shortcut-Line Law: top-left
    ax = fig.add_axes([0.095, 0.605, 0.395, 0.34])
    feats = [
        ("fix_rate",       0.26, -0.70),
        ("sac_rate",       0.26, -0.69),
        ("fix_dur_mean",   0.20, -0.60),
        ("fix_dur_med.",   0.20, -0.60),
        ("sac_dur_mean",   0.57,  0.30),
        ("step_med.",      0.62,  0.29),
        ("step_mean",      0.70,  0.39),
        ("x_std",          0.66,  0.46),
        ("y_std",          0.82,  0.74),
    ]
    rho = np.array([f[2] for f in feats])
    auc = np.array([f[1] for f in feats])
    slope, intercept, r_val, _, _ = stats.linregress(rho, auc)
    xs = np.linspace(-0.84, 0.88, 100)
    ys = slope * xs + intercept

    n = len(rho)
    t_crit = stats.t.ppf(0.975, n - 2)
    s_err = np.sqrt(np.sum((auc - (slope * rho + intercept))**2) / (n - 2))
    ci = t_crit * s_err * np.sqrt(1/n + (xs - rho.mean())**2 / np.sum((rho - rho.mean())**2))

    ax.axhline(0.5, color=SLATE, ls=":", lw=0.85)
    ax.axvline(0.0, color=SLATE, ls=":", lw=0.85)
    ax.fill_between(xs, ys - ci, ys + ci, color=CRIMSON, alpha=0.14, label="95% OLS band")
    ax.plot(xs, ys, color=CRIMSON, lw=1.45, ls="--",
            label=f"OLS fit ($r={r_val:.3f}$, $R^2={r_val**2:.3f}$)")
    ax.scatter(rho, auc, color=BLUE, s=34, edgecolor="white", lw=0.6, zorder=5)

    # Every label verified to sit in clear whitespace with zero regression-line overlap
    ann = [
        ("fix_rate,\nsac_rate",  (-0.695, 0.26), (-0.79, 0.43),  "left"),
        ("fix_dur\n(mean, med.)",(-0.60,  0.20), (-0.28, 0.19),  "left"),
        ("sac_dur_mean",         ( 0.30,  0.57), ( 0.25, 0.43),  "left"),
        ("step_med.",            ( 0.29,  0.62), (-0.06, 0.62),  "center"),
        ("step_mean",            ( 0.39,  0.70), ( 0.02, 0.76),  "center"),
        ("x_std",                ( 0.46,  0.66), ( 0.63, 0.59),  "center"),
        ("y_std",                ( 0.74,  0.82), ( 0.45, 0.87),  "center"),
    ]
    for label, xy, xytext, ha in ann:
        ax.annotate(label, xy=xy, xytext=xytext, ha=ha, va="center",
                    fontsize=6.1, color=INK, fontweight="bold", linespacing=1.1,
                    arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65))

    ax.text(-0.83, 0.90,
            f"Pearson $r = {r_val:.3f}$\n$R^2 = {r_val**2:.3f}$\n$p = 1.7\\times10^{{-6}}$ ($n=9$)",
            fontsize=6.4, color=CRIMSON, fontweight="bold", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FECACA", lw=0.7))

    ax.set_xlabel(r"Spearman $\rho$ with missing-gaze rate ($\rho_{\mathrm{loss}}$)", fontsize=7.9, labelpad=3)
    ax.set_ylabel("Univariate feature ROC-AUC (n = 56)", fontsize=7.9, labelpad=2)
    ax.set_title("(a) Track B Dropout Shortcut Line", fontsize=9.0, pad=6)
    ax.set_xlim(-0.88, 0.92)
    ax.set_ylim(0.10, 0.94)
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.4)

    # (b) Track C CP05 -> CP06 Fold-SD Expansion Multiplier: top-right
    ax = fig.add_axes([0.585, 0.605, 0.39, 0.34])
    metrics = ["Acc.", "Prec.", "Rec.", "F1", "AUC"]
    lr_mult = [0.1031/0.0420, 0.1299/0.0352, 0.1048/0.0824, 0.1047/0.0466, 0.0729/0.0360]
    rf_mult = [0.0811/0.0247, 0.1206/0.0419, 0.1038/0.0650, 0.0676/0.0280, 0.0640/0.0140]
    xm = np.arange(len(metrics))
    w = 0.37
    ax.axhline(1.0, color=SLATE, ls="--", lw=0.9, label="No inflation (1.0×)")
    ax.bar(xm - w/2, lr_mult, w, color=BLUE, edgecolor="white", lw=0.6, label="Logistic Reg. (L2)")
    ax.bar(xm + w/2, rf_mult, w, color=CRIMSON, edgecolor="white", lw=0.6, label="Random Forest")
    for i in range(len(metrics)):
        ax.text(xm[i] - w/2, lr_mult[i] + 0.12, f"{lr_mult[i]:.1f}×", ha="center", va="bottom",
                fontsize=6.4, color=BLUE, fontweight="bold")
        ax.text(xm[i] + w/2, rf_mult[i] + 0.12, f"{rf_mult[i]:.1f}×", ha="center", va="bottom",
                fontsize=6.4, color=CRIMSON, fontweight="bold")
    ax.text(2.0, 5.75, "Precision drop: LR −7.5 pp  |  RF −13.3 pp", ha="center", va="center",
            fontsize=6.4, color=INK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#FDE68A", lw=0.7))
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics, fontsize=7.6)
    ax.set_ylabel("Fold-SD inflation ratio (CP06 / CP05)", fontsize=7.9, labelpad=2)
    ax.set_title("(b) Track C Variance Explosion", fontsize=9.0, pad=6)
    ax.set_ylim(0, 6.28)
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.4)

    # (c) Track C CP08 Top-10 Coefficient Stability: full-width bottom row (zero collision!)
    ax = fig.add_axes([0.23, 0.085, 0.725, 0.315])
    coefs = [
        ("var THHTIR (4/5)",   -0.3779, 0.2782, TEAL),
        ("std HIANL (5/5)",    -0.4390, 0.1179, BLUE),
        ("mean ELHAR (5/5)",   -0.4497, 0.1603, BLUE),
        ("mean HESHL (5/5)",   -0.4994, 0.1536, BLUE),
        ("Threshold (5/5)*",    0.5233, 0.2346, AMBER),
        ("mean HIANR (5/5)",    0.5429, 0.2027, CRIMSON),
        ("mean THHAR (5/5)",   -0.5441, 0.1886, BLUE),
        ("mean THHTIR (5/5)",  -0.6542, 0.2363, BLUE),
        ("mean THHAL (5/5)",   -0.7880, 0.1862, BLUE),
        ("mean HESHR (5/5)",    0.9410, 0.1734, CRIMSON),
    ]
    yc = np.arange(len(coefs))
    ax.axvline(0.0, color=INK, lw=0.85)
    ax.barh(yc, [c[1] for c in coefs], height=0.62,
            color=[c[3] for c in coefs], alpha=0.92, edgecolor="white", lw=0.5,
            xerr=[c[2] for c in coefs], capsize=2.6, error_kw=dict(lw=0.9, ecolor=INK))
    for i, (_, m, s, col) in enumerate(coefs):
        if m >= 0:
            ax.text(m + s + 0.035, i, f"+{m:.2f}", va="center", ha="left", fontsize=6.8, color=col, fontweight="bold")
        else:
            ax.text(m - s - 0.035, i, f"{m:.2f}", va="center", ha="right", fontsize=6.8, color=col, fontweight="bold")
    ax.set_yticks(yc)
    ax.set_yticklabels([c[0] for c in coefs], fontsize=7.4)
    ax.set_xlim(-1.24, 1.32)
    ax.set_xlabel(r"Standardized L2-LR coefficient ($\bar{\beta} \pm$ fold SD)", fontsize=7.9, labelpad=3)
    ax.set_title("(c) Track C Top-10 Standardized L2-LR Coefficients (CP08, Majority-Sign Fold Consistency)",
                 fontsize=9.0, pad=6)
    ax.grid(axis="x")
    ax.text(1.28, 0.7, "*Heuristic parameter\n(removed in CP09 sensitivity run)",
            fontsize=6.5, color="#92400E", va="center", ha="right",
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec="#FDE68A", lw=0.7))

    fig.savefig(os.path.join(OUT_DIR, "fig7_forensic_deep_dive.pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(OUT_DIR, "fig7_forensic_deep_dive.png"), dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig7_forensic_deep_dive.pdf/.png")


if __name__ == "__main__":
    make_fig7()
