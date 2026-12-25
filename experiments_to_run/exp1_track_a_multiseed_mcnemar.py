"""
Follow-Up Experiment 1 — Track A Multi-Seed ViT-B vs. ViT-R with Parity & McNemar Test
=====================================================================================
Addresses Reviewer #2 critiques:
  1. Keeps all 2,536 training images in BOTH ViT-B and ViT-R (zero blank mask for
     the 3 no-face images instead of dropping them from ViT-R).
  2. Runs 5 random seeds (0..4) for ViT-B and ViT-R (dedicated lambda LR = 1e-2).
  3. Persists per-image test probabilities and binary predictions (.npz / .csv).
  4. Computes exact paired McNemar's test (two-sided exact binomial) and paired
     bootstrap 95% CIs for dAUC and dAccuracy.

Usage (Colab / local GPU with original Google Drive manifest):
  python exp1_track_a_multiseed_mcnemar.py \
      --manifest /content/drive/MyDrive/FYP/outputs/manifest_with_landmarks.csv \
      --out_dir  /content/drive/MyDrive/FYP/outputs/exp1_multiseed
"""

import argparse, json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import ViTImageProcessor, ViTModel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ASDFaceParityDataset(Dataset):
    """Loads image + binary eye/mouth mask; uses all-zero mask if face_detected==False."""
    def __init__(self, df: pd.DataFrame, processor: ViTImageProcessor):
        self.df = df.reset_index(drop=True)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = Image.open(row["filepath"]).convert("RGB")
        px = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        if bool(row["face_detected"]) and isinstance(row["landmark_npz"], str) and os.path.exists(row["landmark_npz"]):
            mask = np.load(row["landmark_npz"])["mask"].astype(np.float32)
            # Resize mask to match processor output (224x224) if needed
            if mask.shape != (px.shape[1], px.shape[2]):
                mask = np.array(Image.fromarray(mask).resize((px.shape[2], px.shape[1]), Image.NEAREST), dtype=np.float32)
        else:
            mask = np.zeros((px.shape[1], px.shape[2]), dtype=np.float32)
        return px, torch.from_numpy(mask).unsqueeze(0), int(row["label"])


class ViTClassifier(nn.Module):
    def __init__(self, model_name: str, use_mask: bool = False, freeze_up_to: int = 8, init_lambda: float = 0.5):
        super().__init__()
        self.vit = ViTModel.from_pretrained(model_name)
        self.classifier = nn.Linear(self.vit.config.hidden_size, 2)
        self.use_mask = use_mask
        if use_mask:
            self.lambda_param = nn.Parameter(torch.tensor(float(init_lambda)))
        for p in self.vit.embeddings.parameters():
            p.requires_grad = False
        layers = getattr(self.vit, "layers", None)
        if layers is None:
            layers = self.vit.encoder.layer
        for i, layer in enumerate(layers):
            if i < freeze_up_to:
                for p in layer.parameters():
                    p.requires_grad = False

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.use_mask:
            x = x * (1.0 + self.lambda_param * mask)
        cls = self.vit(pixel_values=x).last_hidden_state[:, 0, :]
        return self.classifier(cls)


def exact_mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray):
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    b = int(np.sum(ok_a & ~ok_b))  # A right, B wrong
    c = int(np.sum(~ok_a & ok_b))  # A wrong, B right
    p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    return {"a_only": b, "b_only": c, "exact_p": p}


def paired_bootstrap_delta(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    d_auc, d_acc = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        d_auc.append(roc_auc_score(y_true[idx], p_b[idx]) - roc_auc_score(y_true[idx], p_a[idx]))
        d_acc.append(accuracy_score(y_true[idx], p_b[idx] >= 0.5) - accuracy_score(y_true[idx], p_a[idx] >= 0.5))
    return {
        "d_auc_mean": float(np.mean(d_auc)),
        "d_auc_ci95": [float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))],
        "d_acc_mean": float(np.mean(d_acc)),
        "d_acc_ci95": [float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5))],
    }


def run_one(df: pd.DataFrame, model_name: str, processor, device, use_mask: bool, seed: int, epochs: int, batch_size: int):
    seed_everything(seed)
    tr_loader = DataLoader(ASDFaceParityDataset(df[df["split"] == "Train"], processor), batch_size=batch_size, shuffle=True, num_workers=2)
    va_loader = DataLoader(ASDFaceParityDataset(df[df["split"] == "valid"], processor), batch_size=batch_size, shuffle=False, num_workers=2)
    te_loader = DataLoader(ASDFaceParityDataset(df[df["split"] == "Test"], processor), batch_size=batch_size, shuffle=False, num_workers=2)

    model = ViTClassifier(model_name, use_mask=use_mask).to(device)
    if use_mask:
        base_params = [p for n, p in model.named_parameters() if p.requires_grad and n != "lambda_param"]
        opt = torch.optim.AdamW([
            {"params": base_params, "lr": 2e-5, "weight_decay": 1e-4},
            {"params": [model.lambda_param], "lr": 1e-2, "weight_decay": 0.0},
        ])
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=1e-4)

    crit = nn.CrossEntropyLoss()
    best_val, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for px, m, y in tr_loader:
            px, m, y = px.to(device), m.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(px, m), y)
            loss.backward()
            opt.step()
        model.eval()
        ok = tot = 0
        with torch.no_grad():
            for px, m, y in va_loader:
                preds = model(px.to(device), m.to(device)).argmax(dim=1).cpu()
                ok += int((preds == y).sum())
                tot += len(y)
        if ok / tot > best_val:
            best_val = ok / tot
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for px, m, y in te_loader:
            logits = model(px.to(device), m.to(device))
            probs.extend(F.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
            ys.extend(y.numpy().tolist())
    probs, ys = np.asarray(probs), np.asarray(ys)
    preds = (probs >= 0.5).astype(int)
    lam = float(model.lambda_param.item()) if use_mask else None
    return ys, probs, preds, {
        "seed": seed, "use_mask": use_mask, "best_val_acc": best_val, "final_lambda": lam,
        "test_acc": float(accuracy_score(ys, preds)),
        "macro_f1": float(f1_score(ys, preds, average="macro")),
        "sens": float(recall_score(ys, preds, pos_label=1)),
        "spec": float(recall_score(ys, preds, pos_label=0)),
        "roc_auc": float(roc_auc_score(ys, probs)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_name", default="google/vit-base-patch16-224-in21k")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.manifest)
    processor = ViTImageProcessor.from_pretrained(args.model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary, paired = [], []
    for s in args.seeds:
        y_b, pb, hb, mb = run_one(df, args.model_name, processor, device, False, s, args.epochs, args.batch_size)
        y_r, pr, hr, mr = run_one(df, args.model_name, processor, device, True, s, args.epochs, args.batch_size)
        assert np.array_equal(y_b, y_r)
        np.savez_compressed(Path(args.out_dir) / f"logits_seed{s}.npz", y=y_b, prob_vitb=pb, prob_vitr=pr)
        summary.extend([mb, mr])
        paired.append({"seed": s, **exact_mcnemar(y_b, hb, hr), **paired_bootstrap_delta(y_b, pb, pr, seed=s)})
        print(f"Seed {s}: ViT-B={mb['test_acc']:.4f} (AUC {mb['roc_auc']:.4f}) | ViT-R={mr['test_acc']:.4f} (AUC {mr['roc_auc']:.4f}) | McNemar p={paired[-1]['exact_p']:.4f}")

    pd.DataFrame(summary).to_csv(Path(args.out_dir) / "multiseed_summary.csv", index=False)
    with open(Path(args.out_dir) / "paired_tests.json", "w") as f:
        json.dump(paired, f, indent=2)
    print("Saved outputs to", args.out_dir)


if __name__ == "__main__":
    main()
