# Full validation of the corrected classifier, before any xAI work is allowed to start.
#
# Nothing here touches Grad-CAM or the DGS. The point is to establish, with traceable
# evidence, whether the retrained classifier is sound enough to explain at all:
#   - did the learning rate fix actually take effect
#   - training / validation curves and the selected epoch
#   - test and validation metrics, confusion matrix, per-domain accuracy
#   - logit and probability distributions (the v1 model sat near 0.5, which is why its
#     insertion/deletion curves were flat)
#   - performance on images that were in NO split at all
#   - shortcut probes: can trivial low-level statistics do the same job?
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/validate_v2.py

import csv
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v2 import DomainData, load_splits, local_index
from model import create_model
from preprocess_v2 import load_image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/v2"
FIG = ROOT / "outputs/figures/v2_classifier"
HOLDOUT_N = 300          # per domain, from images that appear in no split
SEED = 42


def load_model(device):
    ck = torch.load(OUT / "best_model_v2.pt", map_location=device, weights_only=False)
    m = create_model(backbone="resnet18", pretrained=False, hidden_dim=512, dropout_rate=0.3)
    m.load_state_dict(ck["model_state_dict"])
    return m.to(device).eval(), ck


@torch.no_grad()
def run(model, items, device, bs=32):
    logits = []
    for i in range(0, len(items), bs):
        x = torch.stack([load_image(p) for p, _ in items[i:i + bs]]).to(device)
        logits.append(model(x).squeeze(1).cpu())
    logit = torch.cat(logits)
    y = torch.tensor([float(l) for _, l in items])
    return logit, y


def metrics(logit, y):
    prob = torch.sigmoid(logit)
    pred = (prob > 0.5).float()
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tp = int(((pred == 1) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(y),
        "accuracy": float((pred == y).float().mean()),
        "loss": float(nn.BCEWithLogitsLoss()(logit, y)),
        "real_accuracy": tn / max(1, tn + fp),
        "synthetic_accuracy": tp / max(1, tp + fn),
        "f1_score": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "mean_abs_logit": float(logit.abs().mean()),
        "mean_prob_real": float(prob[y == 0].mean()),
        "mean_prob_synth": float(prob[y == 1].mean()),
        "min_logit": float(logit.min()), "max_logit": float(logit.max()),
    }


def lowlevel(path):
    """Trivial statistics a model could use instead of learning anything."""
    from PIL import Image
    import torchvision.transforms.functional as TF
    from preprocess_v2 import CROP, crop_left, resized_size
    im = Image.open(path).convert("RGB")
    w, h = im.size
    nw, nh = resized_size(w, h)
    im = TF.resize(im, [nh, nw])
    l = crop_left(nw)
    a = np.array(im.crop((l, 0, l + CROP, CROP))).astype(np.float32)
    return {
        "luminance": float(a.mean()),
        "sat_white_frac": float((a.min(2) == 255).mean()),
        "contrast_std": float(a.std()),
        "r_mean": float(a[:, :, 0].mean()),
        "g_mean": float(a[:, :, 1].mean()),
        "b_mean": float(a[:, :, 2].mean()),
    }


def auc(scores, y):
    """Rank-based AUC; 0.5 = uninformative, 1.0 = the feature alone separates domains."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, ck = load_model(device)
    hist = json.load(open(OUT / "training_history_v2.json"))
    cfg = json.load(open(OUT / "run_config.json"))
    splits = load_splits()
    report = {"checkpoint": "outputs/v2/best_model_v2.pt",
              "best_epoch_1based": ck["epoch"] + 1,
              "checkpoint_val_loss": ck["val_loss"], "checkpoint_val_acc": ck["val_acc"]}

    print("=" * 74)
    print("1. LEARNING RATE — did the DEF-2 fix take effect?")
    print("=" * 74)
    lr = json.load(open(OUT / "lr_schedule_realised.json"))["per_step_lr"]
    lr_head = [s[1] for s in lr]
    print(f"  optimizer steps recorded : {len(lr_head)}")
    print(f"  head LR at first step    : {lr_head[0]:.3e}   (configured {cfg['train']['lr_head']:.0e})")
    print(f"  head LR at last step     : {lr_head[-1]:.3e}")
    print(f"  minimum head LR seen     : {min(lr_head):.3e}")
    print(f"  v1 for comparison        : 0.000e+00 for the first 2 epochs, max 1.0e-06")
    report["lr"] = {"steps": len(lr_head), "first": lr_head[0], "last": lr_head[-1],
                    "min": min(lr_head), "configured": cfg["train"]["lr_head"]}

    print("\n" + "=" * 74)
    print("2. TRAINING CURVES")
    print("=" * 74)
    n = len(hist["train_loss"])
    print(f"  epochs run: {n}   best epoch (lowest val loss): {ck['epoch']+1}")
    print(f"  {'ep':>3} {'train_loss':>11} {'train_acc':>10} {'val_loss':>10} {'val_acc':>8} {'lr_head':>10}")
    for e in range(n):
        star = " <- best" if e == ck["epoch"] else ""
        print(f"  {e+1:3d} {hist['train_loss'][e]:11.4f} {hist['train_acc'][e]:10.4f} "
              f"{hist['val_loss'][e]:10.4f} {hist['val_acc'][e]:8.4f} {hist['lr_head'][e]:10.2e}{star}")
    gap = hist["train_acc"][ck["epoch"]] - hist["val_acc"][ck["epoch"]]
    print(f"\n  train-val accuracy gap at best epoch: {gap:+.4f}"
          f"   ({'no overfitting signal' if gap < 0.05 else 'possible overfitting'})")
    report["train_val_gap_at_best"] = gap

    print("\n" + "=" * 74)
    print("3. METRICS ON EACH SPLIT")
    print("=" * 74)
    per_split = {}
    for name in ["train", "val", "test"]:
        logit, y = run(model, splits[name], device)
        per_split[name] = metrics(logit, y)
        m = per_split[name]
        print(f"  {name:5s} n={m['n']:4d}  acc={m['accuracy']:.4f}  loss={m['loss']:.4f}  "
              f"real={m['real_accuracy']:.4f}  synth={m['synthetic_accuracy']:.4f}  "
              f"|logit|={m['mean_abs_logit']:.3f}")
        if name == "test":
            test_logit, test_y = logit, y
    report["splits"] = per_split
    cm = per_split["test"]["confusion_matrix"]
    print(f"\n  test confusion matrix        predicted real   predicted synth")
    print(f"    actual real (Cityscapes)   {cm[0][0]:12d}   {cm[0][1]:15d}")
    print(f"    actual synth (GTA5)        {cm[1][0]:12d}   {cm[1][1]:15d}")

    print("\n" + "=" * 74)
    print("4. LOGITS AND PROBABILITIES (decision confidence)")
    print("=" * 74)
    m = per_split["test"]
    print(f"  logit range          : [{m['min_logit']:+.3f}, {m['max_logit']:+.3f}]")
    print(f"  mean |logit|         : {m['mean_abs_logit']:.3f}    (v1 at 224: 0.538)")
    print(f"  mean P(synth) on real  images: {m['mean_prob_real']:.4f}")
    print(f"  mean P(synth) on synth images: {m['mean_prob_synth']:.4f}")
    conf = torch.sigmoid(test_logit)
    conf = torch.where(test_y == 1, conf, 1 - conf)
    print(f"  predicted-class probability: mean {conf.mean():.4f}  "
          f"min {conf.min():.4f}  frac>0.9: {(conf>0.9).float().mean():.2%}")
    print("  (a wide, confident range is what insertion/deletion needs to be informative)")
    report["confidence"] = {"mean_predicted_class_prob": float(conf.mean()),
                            "frac_above_0.9": float((conf > 0.9).float().mean())}

    print("\n" + "=" * 74)
    print(f"5. FRESH HOLD-OUT — {HOLDOUT_N} per domain, in no split at all")
    print("=" * 74)
    used = {Path(p).name for s in splits.values() for p, _ in s}
    cs, gta = local_index()
    rnd = random.Random(SEED)
    fresh_r = sorted(p for n, p in cs.items() if n not in used)
    fresh_s = sorted(p for n, p in gta.items() if n not in used)
    print(f"  unused pool: {len(fresh_r)} Cityscapes, {len(fresh_s)} GTA5")
    rnd.shuffle(fresh_r); rnd.shuffle(fresh_s)
    hold = [(p, 0) for p in fresh_r[:HOLDOUT_N]] + [(p, 1) for p in fresh_s[:HOLDOUT_N]]
    hl, hy = run(model, hold, device)
    report["holdout"] = metrics(hl, hy)
    h = report["holdout"]
    print(f"  n={h['n']}  acc={h['accuracy']:.4f}  loss={h['loss']:.4f}  "
          f"real={h['real_accuracy']:.4f}  synth={h['synthetic_accuracy']:.4f}")
    print(f"  vs test acc {per_split['test']['accuracy']:.4f} "
          f"-> generalisation gap {per_split['test']['accuracy']-h['accuracy']:+.4f}")
    with open(OUT / "per_sample_holdout.csv", "w") as f:
        f.write("path,label,logit,probability,prediction,correct\n")
        for (p, l), lo in zip(hold, hl.tolist()):
            pr = 1 / (1 + np.exp(-lo)); pd = int(pr > 0.5)
            f.write(f"{p},{l},{lo:.6f},{pr:.6f},{pd},{int(pd==l)}\n")

    print("\n" + "=" * 74)
    print("6. SHORTCUT PROBES — could a trivial statistic do the same job?")
    print("=" * 74)
    feats = [lowlevel(p) for p, _ in splits["test"]]
    ynp = test_y.numpy()
    print(f"  {'feature':16s} {'AUC alone':>10}  {'corr with model logit':>22}")
    probe = {}
    for k in feats[0]:
        v = np.array([f[k] for f in feats])
        a = auc(v, ynp)
        c = float(np.corrcoef(v, test_logit.numpy())[0, 1])
        probe[k] = {"auc": a, "corr_with_logit": c}
        flag = "  <- near-perfect on its own" if abs(a - 0.5) > 0.45 else ""
        print(f"  {k:16s} {a:10.3f}  {c:22.3f}{flag}")
    report["shortcut_probes"] = probe
    print("  AUC 0.5 = useless, 1.0 (or 0.0) = that single statistic separates the domains.")

    # Cityscapes city breakdown: a model keyed on city identity rather than on
    # rendering would show very uneven per-city accuracy.
    from collections import defaultdict
    by_city = defaultdict(lambda: [0, 0])
    for (p, l), lo in zip(splits["test"], run(model, splits["test"], device)[0].tolist()):
        if l == 0:
            by_city[p.parent.name][0] += int((lo > 0) == False)
            by_city[p.parent.name][1] += 1
    print(f"\n  per-city accuracy on real test images ({len(by_city)} cities):")
    worst = sorted(by_city.items(), key=lambda kv: kv[1][0] / kv[1][1])[:5]
    for c, (ok_, tot) in worst:
        print(f"    {c:20s} {ok_}/{tot} = {ok_/tot:.2f}")
    report["worst_cities"] = {c: [ok_, tot] for c, (ok_, tot) in worst}

    print("\n" + "=" * 74)
    print("7. ERRORS")
    print("=" * 74)
    pred = (torch.sigmoid(test_logit) > 0.5).float()
    wrong = [(splits["test"][i][0].name, int(test_y[i]), float(test_logit[i]))
             for i in range(len(test_y)) if pred[i] != test_y[i]]
    print(f"  misclassified test images: {len(wrong)}")
    for nme, l, lo in wrong:
        print(f"    {nme:45s} true={'synth' if l else 'real '}  logit={lo:+.3f}")
    report["test_errors"] = [{"image": n, "true_label": l, "logit": lo} for n, l, lo in wrong]

    # Figure: curves, LR, logit distribution, confidence
    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    e = np.arange(1, n + 1)
    ax[0].plot(e, hist["train_loss"], label="train"); ax[0].plot(e, hist["val_loss"], label="val")
    ax[0].axvline(ck["epoch"] + 1, ls=":", c="k"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("BCE loss")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(e, hist["train_acc"], label="train"); ax[1].plot(e, hist["val_acc"], label="val")
    ax[1].axvline(ck["epoch"] + 1, ls=":", c="k"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy")
    ax[1].set_ylim(0.4, 1.02); ax[1].set_title("Accuracy"); ax[1].legend()
    ax[2].semilogy(e, hist["lr_head"], label="head"); ax[2].semilogy(e, hist["lr_backbone"], label="backbone")
    ax[2].set_xlabel("epoch"); ax[2].set_ylabel("learning rate (log)")
    ax[2].set_title("Realised LR (v1 was 0 then $\\leq$1e-6)"); ax[2].legend()
    ax[3].hist(test_logit[test_y == 0].numpy(), bins=25, alpha=.65, label="real (Cityscapes)")
    ax[3].hist(test_logit[test_y == 1].numpy(), bins=25, alpha=.65, label="synth (GTA5)")
    ax[3].axvline(0, c="k", lw=1); ax[3].set_xlabel("logit"); ax[3].set_ylabel("count")
    ax[3].set_title("Test logits"); ax[3].legend()
    plt.suptitle(f"Corrected domain classifier (v2) — best epoch {ck['epoch']+1}, "
                 f"test acc {per_split['test']['accuracy']:.4f}, N=200 test / "
                 f"{2*HOLDOUT_N} fresh hold-out", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG / "classifier_v2_validation.png", dpi=150, bbox_inches="tight")
    plt.close()

    json.dump(report, open(OUT / "validation_report_v2.json", "w"), indent=2)
    print(f"\nsaved -> {OUT/'validation_report_v2.json'}")
    print(f"saved -> {FIG/'classifier_v2_validation.png'}")
    print(f"saved -> {OUT/'per_sample_holdout.csv'}")


if __name__ == "__main__":
    main()
