"""
Layer agreement analysis — Task 3.

For each image, computes layer2/layer3/layer4 Grad-CAM maps and asks:
  - Do the layers agree spatially? (cosine similarity, Spearman rho)
  - How concentrated is each layer's map? (entropy, Gini)
  - How stable is each layer across different images? (pixel-wise std)

This is the quantitative basis for deciding whether fused multiscale
improves over single-layer layer3, or just adds noise.

Reference: Selvaraju et al. 2017, sec 3.2 (layer selection discussion).
"""

import sys, io, csv
from pathlib import Path
from contextlib import redirect_stdout
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from model import create_model
from utils.preprocessing import load_image
from xai.methods.gradcam import gradcam as compute_gradcam
from xai.methods.multiscale_gradcam import multiscale_gradcam

#-- config--
CHECKPOINT  = "best_model.pt"
OUT_DIR     = Path("outputs/figures/05_layer_comparison")
OUT_RES     = Path("outputs/results/csv")
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
N_IMGS      = 10   # per domain — enough for stable mean/std

REAL_PATHS  = sorted(Path("leftImg8bit_trainvaltest/leftImg8bit/train/aachen").glob("*.png"))[:N_IMGS]
SYNTH_PATHS = sorted(Path("images").glob("*.png"))[:N_IMGS]
LAYERS      = ["layer2", "layer3", "layer4", "multiscale"]



def load_model():
    model = create_model(backbone="resnet18", hidden_dim=512, dropout_rate=0.3)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(DEVICE)


def get_all_layer_cams(model, img):
    # single forward/backward pass via multiscale, then extract all four variants
    with redirect_stdout(io.StringIO()):
        cams_dict, fused, logit = multiscale_gradcam(model, img)
    # individual layers are already 224x224 and normalized in cams_dict
    return {
        "layer2":     cams_dict["layer2"],
        "layer3":     cams_dict["layer3"],
        "layer4":     cams_dict["layer4"],
        "multiscale": fused,
    }, logit


def cosine_sim(a, b):
    a, b = a.flatten(), b.flatten()
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else float("nan")


def spearman_rho(a, b):
    r, _ = spearmanr(a.flatten(), b.flatten())
    return float(r)


def entropy_bits(cam):
    # Shannon entropy of the normalized CAM — lower = more concentrated
    p = cam.flatten()
    p = p / (p.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def gini_coeff(cam):
    x = np.sort(cam.flatten())
    n = len(x)
    if x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return max(0.0, float((2 * np.dot(idx, x)) / (n * x.sum()) - (n + 1) / n))


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES.mkdir(parents=True, exist_ok=True)

    print("Loading model...")
    model = load_model()
    print(f"  device: {DEVICE}  |  {N_IMGS} real + {N_IMGS} synth images")

    # collect per-image stats
    # per_image[domain][layer] = list of CAMs (numpy 224x224)
    cams_by_domain_layer = {
        "real":  {l: [] for l in LAYERS},
        "synth": {l: [] for l in LAYERS},
    }
    rows_agree  = []   # pairwise agreement rows
    rows_sharp  = []   # sharpness rows

    PAIRS = [("layer2", "layer3"), ("layer3", "layer4"), ("layer2", "layer4"),
             ("layer3", "multiscale"), ("layer2", "multiscale"), ("layer4", "multiscale")]

    for domain, paths in [("real", REAL_PATHS), ("synth", SYNTH_PATHS)]:
        print(f"\n[{domain}]")
        for i, path in enumerate(paths):
            img = load_image(str(path))
            all_cams, logit = get_all_layer_cams(model, img)

            for l in LAYERS:
                cams_by_domain_layer[domain][l].append(all_cams[l])

            # pairwise agreement
            for la, lb in PAIRS:
                cos = cosine_sim(all_cams[la], all_cams[lb])
                rho = spearman_rho(all_cams[la], all_cams[lb])
                rows_agree.append({
                    "image":  path.name,
                    "domain": domain,
                    "pair":   f"{la}_vs_{lb}",
                    "cosine": round(cos, 4),
                    "spearman": round(rho, 4),
                })

            # sharpness per layer
            for l in LAYERS:
                cam = all_cams[l]
                rows_sharp.append({
                    "image":   path.name,
                    "domain":  domain,
                    "layer":   l,
                    "logit":   round(float(logit), 4),
                    "entropy": round(entropy_bits(cam), 4),
                    "gini":    round(gini_coeff(cam), 4),
                    "mean_act": round(float(cam.mean()), 6),
                })

            if (i + 1) % 5 == 0 or i == 0:
                print(f"  {i+1:3d}/{N_IMGS}  {path.name}  logit={logit:+.3f}")

    # pairwise agreement: mean per (domain, pair)
    print("\n--- Pairwise layer agreement (mean cosine sim / Spearman rho)")
    print(f"  {'pair':<28}  {'real cos':>9}  {'real rho':>9}  {'synth cos':>9}  {'synth rho':>9}")
    print(f"  {'-'*72}")
    for la, lb in PAIRS:
        pair = f"{la}_vs_{lb}"
        for domain in ["real", "synth"]:
            pr = [r for r in rows_agree if r["domain"] == domain and r["pair"] == pair]
        rc  = np.mean([r["cosine"]   for r in rows_agree if r["domain"]=="real"  and r["pair"]==pair])
        rr  = np.mean([r["spearman"] for r in rows_agree if r["domain"]=="real"  and r["pair"]==pair])
        sc  = np.mean([r["cosine"]   for r in rows_agree if r["domain"]=="synth" and r["pair"]==pair])
        sr  = np.mean([r["spearman"] for r in rows_agree if r["domain"]=="synth" and r["pair"]==pair])
        print(f"  {pair:<28}  {rc:>9.4f}  {rr:>9.4f}  {sc:>9.4f}  {sr:>9.4f}")

    # sharpness per layer: mean over all images
    print("\n--- Sharpness per layer (mean entropy / Gini across all images)")
    print(f"  {'layer':<12}  {'entropy (real)':>15}  {'gini (real)':>12}  "
          f"{'entropy (synth)':>15}  {'gini (synth)':>12}")
    print(f"  {'-'*72}")
    for layer in LAYERS:
        re = np.mean([r["entropy"] for r in rows_sharp if r["domain"]=="real"  and r["layer"]==layer])
        rg = np.mean([r["gini"]    for r in rows_sharp if r["domain"]=="real"  and r["layer"]==layer])
        se = np.mean([r["entropy"] for r in rows_sharp if r["domain"]=="synth" and r["layer"]==layer])
        sg = np.mean([r["gini"]    for r in rows_sharp if r["domain"]=="synth" and r["layer"]==layer])
        print(f"  {layer:<12}  {re:>15.4f}  {rg:>12.4f}  {se:>15.4f}  {sg:>12.4f}")

    # stability: pixel-wise std across images, per (domain, layer)
    print("\n--- Stability (mean pixel-wise std across images, lower = more stable)")
    print(f"  {'layer':<12}  {'real stability':>15}  {'synth stability':>16}")
    print(f"  {'-'*46}")
    stability = {}
    for domain in ["real", "synth"]:
        stability[domain] = {}
        for layer in LAYERS:
            stack = np.stack(cams_by_domain_layer[domain][layer], axis=0)  # (N, 224, 224)
            stability[domain][layer] = float(stack.std(axis=0).mean())
    for layer in LAYERS:
        print(f"  {layer:<12}  {stability['real'][layer]:>15.5f}  {stability['synth'][layer]:>16.5f}")

    # save CSVs
    agree_path = OUT_RES / "layer_agreement.csv"
    with open(agree_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "domain", "pair", "cosine", "spearman"])
        w.writeheader(); w.writerows(rows_agree)
    print(f"\nsaved -> {agree_path}")

    sharp_path = OUT_RES / "layer_sharpness.csv"
    with open(sharp_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "domain", "layer", "logit",
                                           "entropy", "gini", "mean_act"])
        w.writeheader(); w.writerows(rows_sharp)
    print(f"saved -> {sharp_path}")

    # figure: entropy and Gini per layer, real vs synth
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(LAYERS))
    width = 0.35
    colors = {"real": "#3a86ff", "synth": "#ff4757"}

    for ax, metric, ylabel in [(axes[0], "entropy", "entropy (bits)"),
                                (axes[1], "gini", "Gini coefficient")]:
        for di, domain in enumerate(["real", "synth"]):
            vals = [np.mean([r[metric] for r in rows_sharp
                             if r["domain"] == domain and r["layer"] == l])
                    for l in LAYERS]
            stds = [np.std([r[metric] for r in rows_sharp
                            if r["domain"] == domain and r["layer"] == l])
                    for l in LAYERS]
            offset = (di - 0.5) * width
            ax.bar(x + offset, vals, width, yerr=stds, label=domain,
                   color=colors[domain], capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(LAYERS, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.legend(fontsize=8)

    axes[0].set_title("Entropy per layer (lower = sharper)", fontsize=9)
    axes[1].set_title("Gini per layer (higher = more concentrated)", fontsize=9)
    plt.suptitle("Layer sharpness: real vs synthetic", fontsize=10)
    plt.tight_layout()
    fig_path = OUT_DIR / "layer_sharpness.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {fig_path}")

    print("\nDone.")
