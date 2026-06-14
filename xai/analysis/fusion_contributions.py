"""
Measure actual per-layer contribution to the multiscale fused Grad-CAM map.

Motivation: layer_agreement.py found cosine(layer4, fused) = 0.94 for both domains,
suggesting layer4 dominates the average despite equal 1/3 weights in the formula.

This script measures:
  - energy fraction per layer: cam_k.sum() / (cam2 + cam3 + cam4).sum()
    (proportion of the fused map's total activation mass from each layer)
  - cosine similarity of each single-layer cam vs the fused map

20 real + 20 synthetic images, same sample as pattern_analysis.py.
"""

import sys, io, csv
from pathlib import Path
from contextlib import redirect_stdout
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

import numpy as np
import matplotlib.pyplot as plt
import torch

from model import create_model
from utils.preprocessing import load_image
from xai.methods.multiscale_gradcam import multiscale_gradcam

#  config 
CHECKPOINT  = "best_model.pt"
OUT_DIR     = Path("outputs/figures/05_layer_comparison")
OUT_RES     = Path("outputs/results/csv")
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

REAL_PATHS = (
    sorted(Path("leftImg8bit_trainvaltest/leftImg8bit/train/aachen").glob("*.png"))[:5]
    + sorted(Path("leftImg8bit_trainvaltest/leftImg8bit/train/bochum").glob("*.png"))[:5]
    + sorted(Path("leftImg8bit_trainvaltest/leftImg8bit/train/cologne").glob("*.png"))[:5]
    + sorted(Path("leftImg8bit_trainvaltest/leftImg8bit/train/darmstadt").glob("*.png"))[:5]
)
SYNTH_PATHS = sorted(Path("images").glob("*.png"))[:20]
# 


def load_model():
    model = create_model(backbone="resnet18", hidden_dim=512, dropout_rate=0.3)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(DEVICE)


def cosine_sim(a, b):
    a, b = a.flatten(), b.flatten()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else float("nan")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES.mkdir(parents=True, exist_ok=True)

    print("Loading model...")
    model = load_model()
    print(f"  device: {DEVICE}")
    print(f"  real: {len(REAL_PATHS)} images (4 cities)  |  synth: {len(SYNTH_PATHS)} images")

    rows_contrib = []   # energy fractions per image
    rows_sim     = []   # cosine similarity per image

    for domain, paths in [("real", REAL_PATHS), ("synth", SYNTH_PATHS)]:
        print(f"\n[{domain}]")
        for i, path in enumerate(paths):
            img = load_image(str(path))
            with redirect_stdout(io.StringIO()):
                cams_dict, fused, logit = multiscale_gradcam(model, img)

            cam2 = cams_dict["layer2"]
            cam3 = cams_dict["layer3"]
            cam4 = cams_dict["layer4"]

            # energy fraction: what fraction of total fused activation mass each layer contributes
            total = cam2.sum() + cam3.sum() + cam4.sum() + 1e-10
            e2 = float(cam2.sum() / total)
            e3 = float(cam3.sum() / total)
            e4 = float(cam4.sum() / total)

            # cosine similarity between each single-layer cam and the fused map
            cs2 = cosine_sim(cam2, fused)
            cs3 = cosine_sim(cam3, fused)
            cs4 = cosine_sim(cam4, fused)

            rows_contrib.append({
                "image": Path(path).name, "domain": domain, "logit": round(float(logit), 4),
                "e_layer2": round(e2, 4), "e_layer3": round(e3, 4), "e_layer4": round(e4, 4),
            })
            rows_sim.append({
                "image": Path(path).name, "domain": domain,
                "cos_layer2": round(cs2, 4), "cos_layer3": round(cs3, 4), "cos_layer4": round(cs4, 4),
            })

            if (i + 1) % 5 == 0 or i == 0:
                print(f"  {i+1:2d}/{len(paths)}  {Path(path).name[:35]}"
                      f"  e2={e2:.3f} e3={e3:.3f} e4={e4:.3f}"
                      f"  cos2={cs2:.3f} cos3={cs3:.3f} cos4={cs4:.3f}")

    # - aggregate per domain -
    print("\n Contribution energy fractions (mean ± std) ")
    print(f"  {'domain':<8}  {'layer2':>9}  {'layer3':>9}  {'layer4':>9}")
    print(f"  {'-'*44}")
    for domain in ["real", "synth"]:
        d = [r for r in rows_contrib if r["domain"] == domain]
        e2_vals = [r["e_layer2"] for r in d]
        e3_vals = [r["e_layer3"] for r in d]
        e4_vals = [r["e_layer4"] for r in d]
        print(f"  {domain:<8}  {np.mean(e2_vals):.3f}±{np.std(e2_vals):.3f}"
              f"  {np.mean(e3_vals):.3f}±{np.std(e3_vals):.3f}"
              f"  {np.mean(e4_vals):.3f}±{np.std(e4_vals):.3f}")

    print("\n Cosine similarity to fused map (mean ± std) ")
    print(f"  {'domain':<8}  {'cos_l2':>9}  {'cos_l3':>9}  {'cos_l4':>9}")
    print(f"  {'-'*44}")
    for domain in ["real", "synth"]:
        d = [r for r in rows_sim if r["domain"] == domain]
        c2 = [r["cos_layer2"] for r in d]
        c3 = [r["cos_layer3"] for r in d]
        c4 = [r["cos_layer4"] for r in d]
        print(f"  {domain:<8}  {np.mean(c2):.3f}±{np.std(c2):.3f}"
              f"  {np.mean(c3):.3f}±{np.std(c3):.3f}"
              f"  {np.mean(c4):.3f}±{np.std(c4):.3f}")

    # - save CSVs -
    contrib_path = OUT_RES / "fusion_contributions.csv"
    with open(contrib_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "domain", "logit",
                                           "e_layer2", "e_layer3", "e_layer4"])
        w.writeheader(); w.writerows(rows_contrib)
    print(f"\nsaved -> {contrib_path}")

    sim_path = OUT_RES / "fusion_similarity.csv"
    with open(sim_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "domain",
                                           "cos_layer2", "cos_layer3", "cos_layer4"])
        w.writeheader(); w.writerows(rows_sim)
    print(f"saved -> {sim_path}")

    # - figure -
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    x = np.arange(3)
    width = 0.35
    colors = {"real": "#3a86ff", "synth": "#ff4757"}
    layer_labels = ["layer2", "layer3", "layer4"]

    # left: energy fractions
    ax = axes[0]
    for di, domain in enumerate(["real", "synth"]):
        d_c = [r for r in rows_contrib if r["domain"] == domain]
        means = [np.mean([r[f"e_layer{l[-1]}"] for r in d_c]) for l in ["layer2", "layer3", "layer4"]]
        stds  = [np.std( [r[f"e_layer{l[-1]}"] for r in d_c]) for l in ["layer2", "layer3", "layer4"]]
        offset = (di - 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, label=domain,
               color=colors[domain], capsize=5)
    ax.axhline(1/3, color="gray", linestyle="--", linewidth=0.8)
    ax.text(2.45, 1/3 + 0.005, "equal share (0.33)", ha="right", fontsize=7, color="gray")
    ax.set_xticks(x); ax.set_xticklabels(layer_labels)
    ax.set_ylabel("energy fraction", fontsize=9)
    ax.set_title("Contribution energy per layer\n(fraction of fused map's total mass)", fontsize=9)
    ax.legend(fontsize=8)

    # right: cosine similarity to fused map
    ax = axes[1]
    for di, domain in enumerate(["real", "synth"]):
        d_s = [r for r in rows_sim if r["domain"] == domain]
        means = [np.mean([r[f"cos_layer{l[-1]}"] for r in d_s]) for l in ["layer2", "layer3", "layer4"]]
        stds  = [np.std( [r[f"cos_layer{l[-1]}"] for r in d_s]) for l in ["layer2", "layer3", "layer4"]]
        offset = (di - 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, label=domain,
               color=colors[domain], capsize=5)
    ax.set_xticks(x); ax.set_xticklabels(layer_labels)
    ax.set_ylabel("cosine similarity to fused map", fontsize=9)
    ax.set_title("Cosine similarity: single layer vs fused\n(how similar each layer is to the average)", fontsize=9)
    ax.legend(fontsize=8)

    plt.suptitle(
        "Fusion layer contributions — multiscale Grad-CAM\n"
        f"(equal 1/3 weight formula; {len(REAL_PATHS)} real + {len(SYNTH_PATHS)} synth images)",
        fontsize=10
    )
    plt.tight_layout()
    fig_path = OUT_DIR / "fusion_similarity.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {fig_path}")

    print("\nDone.")
