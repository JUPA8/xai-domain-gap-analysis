"""
Proper Adebayo sanity check for multiscale Grad-CAM — 10 real + 10 synth images.

Previous sanity_checks.py only used 1 image per domain. This script computes
mean/std/min/max Spearman rho across 10 images to get a stable estimate.

Compares:
  - multiscale Grad-CAM (fused layer2+3+4)
  - Grad-CAM layer3 (confirmed baseline, re-checked here for reference)

Cascading order (Adebayo et al. 2018, output-to-input):
  classifier → layer4 → layer3 → layer2 → layer1

Pass threshold: rho < 0.3 after full randomization.
"""

import sys, io, csv, json
from pathlib import Path
from contextlib import redirect_stdout
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from model import create_model
from utils.preprocessing import load_image
from xai.methods.gradcam import gradcam as compute_gradcam
from xai.methods.multiscale_gradcam import multiscale_gradcam

# - config -
CHECKPOINT = "best_model.pt"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
PASS_THR   = 0.3   # Adebayo et al. 2018

REAL_PATHS  = sorted(Path("leftImg8bit_trainvaltest/leftImg8bit/train/aachen").glob("*.png"))[:10]
SYNTH_PATHS = sorted(Path("images").glob("*.png"))[:10]

OUT_DIR = Path("outputs/figures/03_sanity_checks")
OUT_CSV = Path("outputs/results/csv")
OUT_JSON = Path("outputs/results/json")

# cascading randomization: output first, then backward into backbone
LAYER_GROUPS = [
    ("classifier",  lambda m: m.classifier),
    ("layer4",      lambda m: m.backbone.layer4),
    ("layer3",      lambda m: m.backbone.layer3),
    ("layer2",      lambda m: m.backbone.layer2),
    ("layer1",      lambda m: m.backbone.layer1),
]
STEP_LABELS = ["classifier", "layer4", "layer3", "layer2", "layer1"]
# 


def load_model():
    model = create_model(backbone="resnet18", hidden_dim=512, dropout_rate=0.3)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(DEVICE)


def randomize_module(mod):
    for m in mod.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def get_multiscale_cam(model, img):
    with redirect_stdout(io.StringIO()):
        _, fused, _ = multiscale_gradcam(model, img)
    if fused.max() > 0:
        fused = fused / fused.max()
    return fused


def get_layer3_cam(model, img):
    layer = model.backbone.layer3[-1]
    with redirect_stdout(io.StringIO()):
        raw, _ = compute_gradcam(model, img, layer=layer)
    cam = F.interpolate(
        torch.tensor(raw).unsqueeze(0).unsqueeze(0),
        size=(224, 224), mode="bilinear", align_corners=False
    ).squeeze().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def spearman_rho(a, b):
    a, b = a.flatten(), b.flatten()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(spearmanr(a, b).statistic)


def run_one_image(img_path, domain, img_idx):
    """
    Single forward+backward pass shared between both methods at each step.
    Returns two lists of rho values (one per step) for multiscale and layer3.
    """
    img   = load_image(str(img_path))
    model = load_model()   # fresh model; both methods share same randomization path

    orig_ms = get_multiscale_cam(model, img)
    orig_l3 = get_layer3_cam(model, img)

    rhos_ms, rhos_l3 = [], []

    for step_label, get_layer in LAYER_GROUPS:
        randomize_module(get_layer(model))

        rnd_ms = get_multiscale_cam(model, img)
        rnd_l3 = get_layer3_cam(model, img)

        rho_ms = spearman_rho(orig_ms, rnd_ms)
        rho_l3 = spearman_rho(orig_l3, rnd_l3)

        rhos_ms.append(rho_ms)
        rhos_l3.append(rho_l3)

    print(f"  [{domain:5s} {img_idx+1:2d}]  {Path(img_path).name[:40]}"
          f"   full ms={rhos_ms[-1]:+.3f}  full l3={rhos_l3[-1]:+.3f}")

    return rhos_ms, rhos_l3


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    OUT_JSON.mkdir(parents=True, exist_ok=True)

    print(f"Loading images...")
    print(f"  {len(REAL_PATHS)} real  |  {len(SYNTH_PATHS)} synth")
    print(f"  device: {DEVICE}")

    all_rows = []

    # per-domain, per-step: list of rho values for each method
    rhos = {
        "multiscale": {"real": [[] for _ in LAYER_GROUPS],
                       "synth": [[] for _ in LAYER_GROUPS]},
        "layer3":     {"real": [[] for _ in LAYER_GROUPS],
                       "synth": [[] for _ in LAYER_GROUPS]},
    }

    print("\n[real images]")
    for i, path in enumerate(REAL_PATHS):
        rhos_ms, rhos_l3 = run_one_image(path, "real", i)
        for s, (rms, rl3) in enumerate(zip(rhos_ms, rhos_l3)):
            rhos["multiscale"]["real"][s].append(rms)
            rhos["layer3"]["real"][s].append(rl3)
            all_rows.append({
                "image": Path(path).name, "domain": "real", "step": STEP_LABELS[s],
                "multiscale_rho": round(rms, 5), "layer3_rho": round(rl3, 5),
            })

    print("\n[synthetic images]")
    for i, path in enumerate(SYNTH_PATHS):
        rhos_ms, rhos_l3 = run_one_image(path, "synth", i)
        for s, (rms, rl3) in enumerate(zip(rhos_ms, rhos_l3)):
            rhos["multiscale"]["synth"][s].append(rms)
            rhos["layer3"]["synth"][s].append(rl3)
            all_rows.append({
                "image": Path(path).name, "domain": "synth", "step": STEP_LABELS[s],
                "multiscale_rho": round(rms, 5), "layer3_rho": round(rl3, 5),
            })

    #  aggregate per (method, domain, step) 
    summary = {}
    for method in ["multiscale", "layer3"]:
        summary[method] = {}
        for domain in ["real", "synth"]:
            summary[method][domain] = []
            for s in range(len(LAYER_GROUPS)):
                vals = rhos[method][domain][s]
                summary[method][domain].append({
                    "step": STEP_LABELS[s],
                    "mean": round(float(np.mean(vals)), 4),
                    "std":  round(float(np.std(vals)), 4),
                    "min":  round(float(np.min(vals)), 4),
                    "max":  round(float(np.max(vals)), 4),
                })

    #  print results 
    print("\n--- Multiscale Grad-CAM sanity (mean Spearman rho ± std across images) ---")
    print(f"\n  {'step':<16}  {'real mean':>10}  {'real std':>9}  {'synth mean':>10}  {'synth std':>9}")
    print(f"  {'-'*60}")
    for s in range(len(LAYER_GROUPS)):
        r = summary["multiscale"]["real"][s]
        sy = summary["multiscale"]["synth"][s]
        full_flag = "  ← FULL" if s == len(LAYER_GROUPS) - 1 else ""
        print(f"  {r['step']:<16}  {r['mean']:>10.4f}  {r['std']:>9.4f}"
              f"  {sy['mean']:>10.4f}  {sy['std']:>9.4f}{full_flag}")

    r_full = summary["multiscale"]["real"][-1]
    s_full = summary["multiscale"]["synth"][-1]
    ms_real_pass  = r_full["mean"] < PASS_THR
    ms_synth_pass = s_full["mean"] < PASS_THR
    print(f"\n  Fully-randomized:  real  mean={r_full['mean']:.4f}  "
          f"→  {'PASS' if ms_real_pass else 'FAIL'}")
    print(f"  Fully-randomized:  synth mean={s_full['mean']:.4f}  "
          f"→  {'PASS' if ms_synth_pass else 'FAIL'}")

    print("\n--- Layer3 Grad-CAM sanity (reference, re-checked on 10+10 images) ---")
    print(f"\n  {'step':<16}  {'real mean':>10}  {'real std':>9}  {'synth mean':>10}  {'synth std':>9}")
    print(f"  {'-'*60}")
    for s in range(len(LAYER_GROUPS)):
        r = summary["layer3"]["real"][s]
        sy = summary["layer3"]["synth"][s]
        full_flag = "  ← FULL" if s == len(LAYER_GROUPS) - 1 else ""
        print(f"  {r['step']:<16}  {r['mean']:>10.4f}  {r['std']:>9.4f}"
              f"  {sy['mean']:>10.4f}  {sy['std']:>9.4f}{full_flag}")

    r_full_l3 = summary["layer3"]["real"][-1]
    s_full_l3 = summary["layer3"]["synth"][-1]
    l3_real_pass  = r_full_l3["mean"] < PASS_THR
    l3_synth_pass = s_full_l3["mean"] < PASS_THR
    print(f"\n  Fully-randomized:  real  mean={r_full_l3['mean']:.4f}  "
          f"→  {'PASS' if l3_real_pass else 'FAIL'}")
    print(f"\n  Fully-randomized:  synth mean={s_full_l3['mean']:.4f}  "
          f"→  {'PASS' if l3_synth_pass else 'FAIL'}")

    #  save CSV 
    csv_path = OUT_CSV / "multiscale_sanity.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "domain", "step",
                                           "multiscale_rho", "layer3_rho"])
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nsaved -> {csv_path}")

    #  save summary JSON 
    json_out = {
        "n_real": len(REAL_PATHS),
        "n_synth": len(SYNTH_PATHS),
        "pass_threshold": PASS_THR,
        "summary": summary,
        "multiscale_verdict": {
            "real_pass":  bool(ms_real_pass),
            "synth_pass": bool(ms_synth_pass),
            "real_full_mean":  r_full["mean"],
            "real_full_std":   r_full["std"],
            "synth_full_mean": s_full["mean"],
            "synth_full_std":  s_full["std"],
        },
        "layer3_verdict": {
            "real_pass":  bool(l3_real_pass),
            "synth_pass": bool(l3_synth_pass),
            "real_full_mean":  r_full_l3["mean"],
            "real_full_std":   r_full_l3["std"],
            "synth_full_mean": s_full_l3["mean"],
            "synth_full_std":  s_full_l3["std"],
        },
    }
    json_path = OUT_JSON / "multiscale_sanity_summary.json"
    with open(json_path, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"saved -> {json_path}")

    #  figure: rho vs randomization step 
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    x = np.arange(len(STEP_LABELS))

    colors = {
        ("multiscale", "real"):  "#3a86ff",
        ("multiscale", "synth"): "#ff4757",
        ("layer3",     "real"):  "#3a86ff",
        ("layer3",     "synth"): "#ff4757",
    }
    ls = {"multiscale": "-", "layer3": "--"}

    for ax_i, (ax, title) in enumerate(zip(axes, ["Real images", "Synthetic images"])):
        domain = ["real", "synth"][ax_i]
        for method in ["multiscale", "layer3"]:
            means = [summary[method][domain][s]["mean"] for s in range(len(STEP_LABELS))]
            stds  = [summary[method][domain][s]["std"]  for s in range(len(STEP_LABELS))]
            means_arr = np.array(means)
            stds_arr  = np.array(stds)
            label = f"{method} (layer3)" if method == "layer3" else "multiscale"
            color = colors[(method, domain)]
            ax.plot(x, means_arr, ls[method], color=color, marker="o", label=label)
            ax.fill_between(x, means_arr - stds_arr, means_arr + stds_arr,
                            alpha=0.15, color=color)

        ax.axhline(PASS_THR, color="gray", linestyle=":", linewidth=1.2)
        ax.text(len(STEP_LABELS) - 0.05, PASS_THR + 0.015, "threshold (0.3)",
                ha="right", fontsize=8, color="gray")
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(STEP_LABELS, fontsize=8)
        ax.set_xlabel("Randomized up to (cascading)", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Mean Spearman ρ (±1 std)", fontsize=9)
    plt.suptitle(
        "Adebayo sanity check — multiscale Grad-CAM vs layer3\n"
        f"({len(REAL_PATHS)} real + {len(SYNTH_PATHS)} synth images from aachen/GTA5)",
        fontsize=10
    )
    plt.tight_layout()
    fig_path = OUT_DIR / "sanity_multiscale_curve.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {fig_path}")

    print("\nDone.")
