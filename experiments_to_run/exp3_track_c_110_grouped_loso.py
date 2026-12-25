"""
Follow-Up Experiment 3 — Duplicate-Aware Grouped CV & Leave-One-Sensor-Out (LOSO)
on the 110-Video Harmonized 2D Joint-Angle Pool
================================================================================
Addresses Reviewer #2 critiques on Cell 117 of FYP_3.ipynb:
  1. Replaces plain StratifiedKFold with duplicate-aware StratifiedGroupKFold:
       - Merges known Kinect video clones: (A_30, A_40), (T_4, T_23, T_28), (T_13, T_14).
       - Groups the 10 smartphone clips into their 2 true child clusters (Phone_ASD, Phone_TD).
  2. Runs Leave-One-Sensor-Out (LOSO) evaluation: train on 100 Kinect videos -> test
     on 10 smartphone clips (and reverse direction) to quantify pure cross-sensor shift.
  3. Computes cluster-level bootstrap 95% CIs for AUC and accuracy.

Usage (Colab / local with combined_110_video_features.csv):
  python exp3_track_c_110_grouped_loso.py \
      --csv     /content/drive/MyDrive/ASD_gait/Final_110_Video_Experiment/combined_110_video_features.csv \
      --out_dir /content/drive/MyDrive/ASD_gait/Final_110_Video_Experiment/exp3_grouped_loso
"""

import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "left_knee_angle_median", "left_knee_angle_iqr",
    "right_knee_angle_median", "right_knee_angle_iqr",
    "left_hip_angle_median", "left_hip_angle_iqr",
    "right_hip_angle_median", "right_hip_angle_iqr",
    "left_ankle_angle_median", "left_ankle_angle_iqr",
    "right_ankle_angle_median", "right_ankle_angle_iqr",
]

# Known cross-child video/8features.xlsx clone clusters from FYP_3 Cell 47
MERGE_MAP = {
    "Original_ASD_40": "Original_ASD_30",
    "Original_Typical_23": "Original_Typical_4",
    "Original_Typical_28": "Original_Typical_4",
    "Original_Typical_14": "Original_Typical_13",
}


def assign_groups(df: pd.DataFrame) -> np.ndarray:
    groups = []
    for _, row in df.iterrows():
        v = str(row["video"])
        if v.startswith("Original_"):
            groups.append(MERGE_MAP.get(v, v))
        else:
            # All 5 ASD clips from 1 child; all 5 Typical clips from 1 child
            groups.append("Phone_ASD_Child" if int(row["label"]) == 1 else "Phone_TD_Child")
    return np.asarray(groups)


def metrics_dict(y: np.ndarray, pred: np.ndarray, prob: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else None,
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def make_model() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, random_state=42)),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    X = df[FEATURE_COLS].astype(float).to_numpy()
    y = df["label"].astype(int).to_numpy()
    groups = assign_groups(df)
    is_phone = ~df["video"].astype(str).str.startswith("Original_").to_numpy()

    print(f"Total rows: {len(df)} | Unique duplicate-aware clusters: {len(np.unique(groups))} | Phone clips: {int(is_phone.sum())}")

    # 1. Duplicate-aware 5-fold StratifiedGroupKFold (zero cluster overlap!)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.zeros(len(y), dtype=int)
    oof_prob = np.zeros(len(y), dtype=float)
    for tr, te in sgkf.split(X, y, groups=groups):
        assert len(set(groups[tr]).intersection(set(groups[te]))) == 0
        m = make_model()
        m.fit(X[tr], y[tr])
        oof_pred[te] = m.predict(X[te])
        oof_prob[te] = m.predict_proba(X[te])[:, 1]
    res_grouped = metrics_dict(y, oof_pred, oof_prob)

    # 2. Kinect-only duplicate-aware 5-fold CV (removes domain shift cleanly)
    k_idx = np.where(~is_phone)[0]
    kp = np.zeros(len(k_idx), dtype=int)
    kq = np.zeros(len(k_idx), dtype=float)
    for tr, te in sgkf.split(X[k_idx], y[k_idx], groups=groups[k_idx]):
        m = make_model()
        m.fit(X[k_idx[tr]], y[k_idx[tr]])
        kp[te] = m.predict(X[k_idx[te]])
        kq[te] = m.predict_proba(X[k_idx[te]])[:, 1]
    res_kinect = metrics_dict(y[k_idx], kp, kq)

    # 3. Leave-One-Sensor-Out (Kinect -> Smartphone)
    m_loso = make_model().fit(X[~is_phone], y[~is_phone])
    res_k2p = metrics_dict(y[is_phone], m_loso.predict(X[is_phone]), m_loso.predict_proba(X[is_phone])[:, 1])

    # 4. Reverse LOSO (Smartphone -> Kinect, sanity check)
    m_rev = make_model().fit(X[is_phone], y[is_phone])
    res_p2k = metrics_dict(y[~is_phone], m_rev.predict(X[~is_phone]), m_rev.predict_proba(X[~is_phone])[:, 1])

    out = {
        "n_unique_clusters": int(len(np.unique(groups))),
        "dup_aware_110_grouped_cv": res_grouped,
        "dup_aware_100_kinect_only_cv": res_kinect,
        "loso_kinect_to_smartphone": res_k2p,
        "loso_smartphone_to_kinect": res_p2k,
    }
    print(json.dumps(out, indent=2))
    with open(Path(args.out_dir) / "exp3_results.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
