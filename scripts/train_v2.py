# Corrected training run for the domain classifier (v2).
#
# This is a new script rather than an edit of train.py, so the original v1 run stays
# reconstructable as the documented before-state. Every defect it fixes is listed in
# CLASSIFIER_AUDIT.md:
#   DEF-1  val/test ran at a 512 crop while everything else used 224
#   DEF-2  the warmup zeroed the learning rate, so the effective LR was ~1e-6
#   DEF-3  rotation/affine/perspective/erasing filled with black
#   DEF-4  WeightedRandomSampler resampled a balanced set with replacement
#   DEF-5  config.json did not record the configuration
#   DEF-6  per-sample test predictions were computed and thrown away
#   DEF-7  unqualified squeeze() crashes on a batch of size 1
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/train_v2.py

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v2 import DomainData, load_splits
from model import create_model
from preprocess_v2 import CROP, MEAN, STD

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/v2"

CFG = {
    "seed": 42,
    "splits": "splits.json",
    "preprocess": {
        "mode": "resize_short_side_then_crop",
        "crop": CROP,
        "train_crop": "random horizontal offset, full height",
        "eval_crop": "centre",
        "mean": MEAN,
        "std": STD,
        "mask_resample": "nearest",
    },
    "augmentation": {
        "hflip": 0.5,
        "brightness": [0.9, 1.1, 0.5],
        "contrast": [0.9, 1.1, 0.5],
        "saturation": [0.9, 1.1, 0.5],
        "gaussian_blur_k3": 0.3,
        "removed": ["rotation", "affine", "perspective", "random_erasing"],
        "jitter_range_note": "+/-10% not +/-20%: at +/-20% contrast clipped darks to "
                             "pure black almost only on GTA5 (domain-asymmetric artefact)",
    },
    "model": {"backbone": "resnet18", "pretrained": True, "hidden_dim": 512, "dropout": 0.3},
    "train": {
        "batch_size": 32,
        "epochs": 30,
        "lr_head": 1e-4,
        "lr_backbone": 1e-5,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "scheduler": "CosineAnnealingLR",
        "eta_min": 1e-6,
        "warmup": "none (removed - see DEF-2)",
        "sampler": "shuffle (no WeightedRandomSampler)",
        "early_stopping_patience": 7,
        "checkpoint_criterion": "lowest validation loss",
        "amp": False,
        "num_workers": 4,
    },
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def worker_init(wid):
    s = CFG["seed"] + wid
    random.seed(s)
    np.random.seed(s)


def run_epoch(model, loader, device, crit, opt=None, scaler_lrs=None):
    train = opt is not None
    model.train(train)
    tot_loss, correct, n = 0.0, 0, 0

    for batch in loader:
        x = batch["image"].to(device)
        y = batch["label"].to(device).unsqueeze(1)

        with torch.set_grad_enabled(train):
            out = model(x)
            loss = crit(out, y)

        if train:
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG["train"]["grad_clip"])
            opt.step()
            # Record the LR that was actually used for this step. DEF-2 went unnoticed
            # because nobody checked the realised schedule against the configured one.
            scaler_lrs.append([g["lr"] for g in opt.param_groups])

        tot_loss += loss.item() * x.size(0)
        correct += ((torch.sigmoid(out) > 0.5).float() == y).sum().item()
        n += x.size(0)

    return tot_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels, paths = [], [], []
    for batch in loader:
        out = model(batch["image"].to(device))
        logits.append(out.squeeze(1).cpu())      # squeeze(1), not squeeze() - DEF-7
        labels.append(batch["label"])
        paths += batch["path"]
    return torch.cat(logits), torch.cat(labels), paths


def main():
    # Additive only. Without arguments this reproduces the original run byte-for-byte:
    # seed 42 into outputs/v2. The arguments exist so the seed-robustness experiment can
    # train additional models without touching the frozen main checkpoint.
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=CFG["seed"])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    CFG["seed"] = args.seed
    OUT = Path(args.out)

    set_seed(CFG["seed"])
    OUT.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    splits = load_splits(ROOT / CFG["splits"])
    print(f"device: {device}")
    print(f"splits: " + "  ".join(f"{k}={len(v)}" for k, v in splits.items()))

    train_set = DomainData(splits["train"], train=True, seed=CFG["seed"])
    val_set = DomainData(splits["val"])
    test_set = DomainData(splits["test"])

    g = torch.Generator()
    g.manual_seed(CFG["seed"])
    bs, nw = CFG["train"]["batch_size"], CFG["train"]["num_workers"]
    train_loader = DataLoader(train_set, batch_size=bs, shuffle=True, num_workers=nw,
                              worker_init_fn=worker_init, generator=g)
    val_loader = DataLoader(val_set, batch_size=bs, num_workers=nw)
    test_loader = DataLoader(test_set, batch_size=bs, num_workers=nw)

    model = create_model(backbone=CFG["model"]["backbone"], pretrained=CFG["model"]["pretrained"],
                         hidden_dim=CFG["model"]["hidden_dim"],
                         dropout_rate=CFG["model"]["dropout"]).to(device)

    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone")]
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    opt = AdamW([{"params": backbone, "lr": CFG["train"]["lr_backbone"]},
                 {"params": head, "lr": CFG["train"]["lr_head"]}],
                weight_decay=CFG["train"]["weight_decay"])
    sched = CosineAnnealingLR(opt, T_max=CFG["train"]["epochs"], eta_min=CFG["train"]["eta_min"])
    crit = nn.BCEWithLogitsLoss()

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
            "lr_backbone": [], "lr_head": [], "epoch_seconds": []}
    step_lrs = []
    best = {"val_loss": float("inf"), "epoch": -1}
    bad = 0
    t0 = time.time()

    for epoch in range(CFG["train"]["epochs"]):
        te = time.time()
        train_set.set_epoch(epoch)
        lr_b, lr_h = opt.param_groups[0]["lr"], opt.param_groups[1]["lr"]

        tr_loss, tr_acc = run_epoch(model, train_loader, device, crit, opt, step_lrs)
        va_loss, va_acc = run_epoch(model, val_loader, device, crit)
        sched.step()

        hist["train_loss"].append(tr_loss); hist["train_acc"].append(tr_acc)
        hist["val_loss"].append(va_loss); hist["val_acc"].append(va_acc)
        hist["lr_backbone"].append(lr_b); hist["lr_head"].append(lr_h)
        hist["epoch_seconds"].append(time.time() - te)

        star = ""
        if va_loss < best["val_loss"]:
            best = {"val_loss": va_loss, "val_acc": va_acc, "epoch": epoch}
            bad = 0
            star = "  <- best"
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_loss": va_loss, "val_acc": va_acc, "config": CFG},
                       OUT / "best_model_v2.pt")
        else:
            bad += 1

        print(f"epoch {epoch+1:2d}/{CFG['train']['epochs']}  "
              f"train {tr_loss:.4f}/{tr_acc:.4f}   val {va_loss:.4f}/{va_acc:.4f}   "
              f"lr_head {lr_h:.2e}  ({hist['epoch_seconds'][-1]:.0f}s){star}")

        if bad >= CFG["train"]["early_stopping_patience"]:
            print(f"early stopping after epoch {epoch+1}")
            break

    print(f"\ntraining done in {(time.time()-t0)/60:.1f} min; "
          f"best epoch {best['epoch']+1} (val_loss {best['val_loss']:.4f})")

    # Evaluate the selected checkpoint, not the last one.
    ck = torch.load(OUT / "best_model_v2.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])

    results = {}
    for name, loader in [("val", val_loader), ("test", test_loader)]:
        logit, y, paths = predict(model, loader, device)
        prob = torch.sigmoid(logit)
        pred = (prob > 0.5).float()
        tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tp = int(((pred == 1) & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        results[name] = {
            "accuracy": float((pred == y).float().mean()),
            "loss": float(nn.BCEWithLogitsLoss()(logit, y)),
            "real_accuracy": tn / max(1, tn + fp),
            "synthetic_accuracy": tp / max(1, tp + fn),
            "precision": prec, "recall": rec,
            "f1_score": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "total_samples": len(y),
            "correct_predictions": int((pred == y).sum()),
        }
        # DEF-6: keep every per-sample number so any reported figure is traceable.
        with open(OUT / f"per_sample_{name}.csv", "w") as f:
            f.write("path,label,logit,probability,prediction,correct\n")
            for p, l, lo, pr, pd in zip(paths, y.tolist(), logit.tolist(), prob.tolist(), pred.tolist()):
                f.write(f"{p},{int(l)},{lo:.6f},{pr:.6f},{int(pd)},{int(pd == l)}\n")
        print(f"{name}: acc={results[name]['accuracy']:.4f}  loss={results[name]['loss']:.4f}")

    json.dump(CFG, open(OUT / "run_config.json", "w"), indent=2)
    json.dump(hist, open(OUT / "training_history_v2.json", "w"), indent=2)
    json.dump({"per_step_lr": step_lrs, "order": ["backbone", "head"]},
              open(OUT / "lr_schedule_realised.json", "w"), indent=2)
    json.dump({"best_epoch_0based": best["epoch"], "best_val_loss": best["val_loss"],
               "metrics": results}, open(OUT / "test_results_v2.json", "w"), indent=2)
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
