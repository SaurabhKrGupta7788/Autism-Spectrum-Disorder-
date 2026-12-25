import math
import numpy as np
from scipy import stats

def wilson_ci(k, n, z=1.959963984540054):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return p, max(0.0, center - half), min(1.0, center + half)

def hanley_mcneil_ci(auc, n1, n0, z=1.959963984540054):
    q1 = auc / (2 - auc)
    q2 = (2 * auc**2) / (1 + auc)
    var = (auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n0 - 1) * (q2 - auc**2)) / (n1 * n0)
    se = math.sqrt(max(var, 0.0))
    return se, max(0.0, auc - z * se), min(1.0, auc + z * se)

def odds_ratio_ci(a, b, c, d):
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_val = (a * d) / (b * c)
    se = math.sqrt(1/a + 1/b + 1/c + 1/d)
    return or_val, math.exp(math.log(or_val) - 1.959964 * se), math.exp(math.log(or_val) + 1.959964 * se)

print("==== TRACK A: EXACT WILSON, HM CIs & MCNEMAR LOWER-BOUND THEOREM ====")
for name, k, n, auc in [
    ("Plain ViT-B (test)", 270, 300, 0.9599),
    ("ViT-R shared (test)", 262, 300, 0.9432),
    ("ViT-R 500x (test)", 268, 300, 0.9601),
]:
    p, lo, hi = wilson_ci(k, n)
    se, alo, ahi = hanley_mcneil_ci(auc, 150, 150)
    print(f"  {name:22s}: {k}/{n}={p:.4f} [{lo:.4f},{hi:.4f}] | AUC={auc:.4f} [{alo:.4f},{ahi:.4f}]")
for lbl, k1, k2 in [("ViT-B vs ViT-R 500x", 270, 268), ("ViT-B vs ViT-R shared", 270, 262)]:
    d = abs(k1 - k2)
    print(f"  McNemar lower bound ({lbl}, |b-c|={d}): min p={stats.binomtest(0, d, 0.5).pvalue:.4f}")
    first_ns = next(c for c in range(20) if stats.binomtest(c, d + 2*c, 0.5).pvalue >= 0.05)
    print(f"    First c with p>=0.05: c={first_ns} (total discordant d={d+2*first_ns})")

print("\n==== TRACK B: 22-CSV PAIRED TESTS, SHORTCUT LINE & SEX SKEW ====")
mixed = [
    (1, 0.44, 0.16), (2, 0.38, 0.04), (3, 0.38, 0.12), (4, 0.42, 0.09),
    (5, 0.49, 0.06), (6, 0.38, 0.10), (7, 0.22, 0.06), (9, 0.20, 0.05),
    (10, 0.41, 0.09), (11, 0.24, 0.09), (12, 0.23, 0.03), (13, 0.23, 0.03),
    (16, 0.40, 0.16), (17, 0.37, 0.20), (18, 0.32, 0.06), (19, 0.32, 0.05),
    (20, 0.43, 0.25), (21, 0.41, 0.16), (22, 0.38, 0.05), (23, 0.31, 0.16),
    (24, 0.40, 0.08), (25, 0.37, 0.12),
]
asd_f = np.array([m[1] for m in mixed])
td_f = np.array([m[2] for m in mixed])
df_ = asd_f - td_f
print(f"  22 mixed CSVs: ASD={asd_f.mean():.3f}+/-{asd_f.std(ddof=1):.3f}, TD={td_f.mean():.3f}+/-{td_f.std(ddof=1):.3f}, diff={df_.mean():.3f}+/-{df_.std(ddof=1):.3f} (med {np.median(df_):.3f})")
print(f"  Sign test (22/22) p={stats.binomtest(22,22,0.5).pvalue:.3e} | Wilcoxon p={stats.wilcoxon(asd_f,td_f).pvalue:.3e} | dz={df_.mean()/df_.std(ddof=1):.2f}")

feats = [(0.26,-0.70),(0.26,-0.69),(0.20,-0.60),(0.20,-0.60),(0.57,0.30),(0.70,0.39),(0.62,0.29),(0.66,0.46),(0.82,0.74)]
r_p, p_p = stats.pearsonr([x[1] for x in feats], [x[0]-0.5 for x in feats])
print(f"  Shortcut line (n=9 feat): Pearson r={r_p:.4f}, R^2={r_p**2:.4f}, p={p_p:.3e}")

for lbl, tbl in [("n=59", [[25,4],[13,17]]), ("n=56", [[23,4],[13,16]]), ("n=44", [[16,1],[12,15]]), ("Attr 56->44", [[10,17],[2,27]])]:
    orv, pf = stats.fisher_exact(tbl)
    _, lo, hi = odds_ratio_ci(tbl[0][0], tbl[0][1], tbl[1][0], tbl[1][1])
    print(f"  {lbl:12s}: OR={orv:.2f} [{lo:.2f},{hi:.2f}], Fisher p={pf:.6f}")

print("  Residualization margin removed: (0.879-0.677)/(0.879-0.500) =", round((0.879-0.677)/(0.879-0.500), 4))
print("  Matched GRU 3-rep AUC mean/SD(ddof=1):", round(np.mean([0.486,0.464,0.453]),4), round(np.std([0.486,0.464,0.453],ddof=1),4))

print("\n==== TRACK C: CP05->CP06 FULL METRIC & SD RATIOS ====")
cp = {
    "LR Acc": (0.9250,0.0420,0.8760,0.1031), "LR Prec": (0.9688,0.0352,0.8940,0.1299),
    "LR Rec": (0.8800,0.0824,0.8632,0.1048), "LR F1":   (0.9197,0.0466,0.8739,0.1047),
    "LR AUC": (0.9650,0.0360,0.9415,0.0729),
    "RF Acc": (0.9000,0.0247,0.8136,0.0811), "RF Prec": (0.9432,0.0419,0.8102,0.1206),
    "RF Rec": (0.8550,0.0650,0.8674,0.1038), "RF F1":   (0.8943,0.0280,0.8267,0.0676),
    "RF AUC": (0.9637,0.0140,0.9224,0.0640),
}
for k, (m1, s1, m2, s2) in cp.items():
    print(f"  {k:8s}: {m1:.4f}+/-{s1:.4f} -> {m2:.4f}+/-{s2:.4f} | d={m2-m1:+.4f} | SDx={s2/s1:.2f}x")
print("  CP10 top-9 error share: 105/114 =", round(105/114, 4), "| T_1 in F5: 40/64 =", 40/64, "| T_1 all: 40/114 =", round(40/114, 4))

print("\n==== PROSPECTIVE POWER TARGETS (AUC=0.85, BALANCED) ====")
for tw in [0.10, 0.075, 0.05]:
    for n in range(10, 1000):
        if 1.959964 * hanley_mcneil_ci(0.85, n, n)[0] <= tw:
            print(f"  CI +/-{tw:.3f}: n={n}/class (N={2*n})")
            break
for rho in [0.3, 0.5, 0.7]:
    for n in range(20, 2000):
        s1 = hanley_mcneil_ci(0.80, n, n)[0]
        s2 = hanley_mcneil_ci(0.88, n, n)[0]
        sd = math.sqrt(max(s1**2 + s2**2 - 2*rho*s1*s2, 1e-12))
        if (1.959964 + 0.841621) * sd <= 0.08:
            print(f"  dAUC=0.08 (r={rho}, 80% power): n={n}/class (N={2*n})")
            break
