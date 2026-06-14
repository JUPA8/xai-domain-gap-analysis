import sys, io, csv, json
from pathlib import Path
from contextlib import redirect_stdout
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.ndimage import sobel as sobel_nd

from model import create_model
from utils.preprocessing import load_image, denormalize
from xai.methods.multiscale_gradcam import multiscale_gradcam

#  config 
CHECKPOINT  = "best_model.pt"
OUT_DIR     = Path("outputs/figures/07_pattern_analysis")
OUT_CSV     = Path("outputs/results/csv")
OUT_JSON    = Path("outputs/results/json")
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
EDGE_THRESH = 0.3   # Sobel magnitude threshold (normalized) for edge mask

# 20 real images from 4 different cities — avoids single-city bias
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


def get_cam(model, img):
    # multiscale fused Grad-CAM — suppress internal diagnostics
    with redirect_stdout(io.StringIO()):
        _, cam, logit = multiscale_gradcam(model, img)
    return cam, logit


def quadrant_stats(cam):
    h, w = cam.shape
    return {
        "tl": float(cam[:h//2, :w//2].mean()),
        "tr": float(cam[:h//2, w//2:].mean()),
        "bl": float(cam[h//2:, :w//2].mean()),
        "br": float(cam[h//2:, w//2:].mean()),
    }


def center_border_ratio(cam):
    # center = inner 50% of each dimension (112x112 = 25% of area)
    # ratio > 1 means model focuses on center; < 1 means border/corner focus
    H, W = cam.shape
    h4, w4 = H // 4, W // 4
    center = cam[h4:H-h4, w4:W-w4].mean()
    mask = np.ones_like(cam, dtype=bool)
    mask[h4:H-h4, w4:W-w4] = False
    border = cam[mask].mean()
    return float(center / (border + 1e-8))


def entropy_1d(profile):
    # Shannon entropy in bits — high = uniform spread, low = concentrated
    p = profile / (profile.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def gini_coeff(cam):
    # Gini coefficient: 0 = perfectly uniform, ~1 = all mass on one pixel
    x = np.sort(cam.flatten())
    n = len(x)
    if x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return max(0.0, float((2 * np.dot(idx, x)) / (n * x.sum()) - (n + 1) / n))


def edge_attention_score(cam, img):
    # ratio of mean CAM at Sobel-detected edges vs overall mean
    # > 1 means model attends more to edges than average; < 1 means texture/region focus
    rgb = denormalize(img).permute(1, 2, 0).numpy()
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    sx = sobel_nd(gray, axis=0)
    sy = sobel_nd(gray, axis=1)
    edge_mag = np.hypot(sx, sy)
    edge_mag = edge_mag / (edge_mag.max() + 1e-8)
    edge_mask = edge_mag > EDGE_THRESH
    if edge_mask.sum() == 0:
        return float("nan")
    edge_att  = cam[edge_mask].mean()
    overall   = cam.mean()
    return float(edge_att / (overall + 1e-8))


def compute_metrics(cam, img):
    q = quadrant_stats(cam)
    row_profile = cam.sum(axis=1)  # sum over columns → 224-length profile per row
    col_profile = cam.sum(axis=0)  # sum over rows → 224-length profile per column
    return {
        "tl":         q["tl"],
        "tr":         q["tr"],
        "bl":         q["bl"],
        "br":         q["br"],
        "cb_ratio":   center_border_ratio(cam),
        "h_entropy":  entropy_1d(row_profile),
        "v_entropy":  entropy_1d(col_profile),
        "gini":       gini_coeff(cam),
        "edge_score": edge_attention_score(cam, img),
    }


METRIC_KEYS = ["tl", "tr", "bl", "br", "cb_ratio", "h_entropy", "v_entropy", "gini", "edge_score"]


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    OUT_JSON.mkdir(parents=True, exist_ok=True)

    print("Loading model...")
    model = load_model()
    print(f"  device: {DEVICE}")
    print(f"  real: {len(REAL_PATHS)} images (4 cities)  |  synth: {len(SYNTH_PATHS)} images")

    rows = []
    cams_store = {"real": [], "synth": []}

    for domain, paths in [("real", REAL_PATHS), ("synth", SYNTH_PATHS)]:
        print(f"\n[{domain}]")
        for i, path in enumerate(paths):
            img = load_image(str(path))
            cam, logit = get_cam(model, img)
            cams_store[domain].append(cam)
            m = compute_metrics(cam, img)
            m["image"]  = path.name
            m["domain"] = domain
            m["logit"]  = round(float(logit), 4)
            rows.append(m)
            if (i + 1) % 5 == 0 or i == 0:
                print(f"  {i+1:3d}/{len(paths)}  {path.name}  "
                      f"logit={logit:+.3f}  gini={m['gini']:.3f}  cb={m['cb_ratio']:.3f}")

    #  aggregate stats per domain 
    stats = {}
    for domain in ["real", "synth"]:
        d_rows = [r for r in rows if r["domain"] == domain]
        stats[domain] = {}
        for k in METRIC_KEYS:
            vals = [r[k] for r in d_rows if not np.isnan(r[k])]
            stats[domain][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    print("\n Aggregate (mean ± std) ")
    print(f"  {'metric':<15}  {'real mean':>10}  {'real std':>9}  "
          f"{'synth mean':>10}  {'synth std':>9}  {'gap':>7}")
    print(f"  {'-'*70}")
    for k in METRIC_KEYS:
        rm = stats["real"][k]["mean"]
        rs = stats["real"][k]["std"]
        sm = stats["synth"][k]["mean"]
        ss = stats["synth"][k]["std"]
        gap = abs(rm - sm)
        print(f"  {k:<15}  {rm:>10.4f}  {rs:>9.4f}  {sm:>10.4f}  {ss:>9.4f}  {gap:>7.4f}")

    # - save CSV (per image) -
    fieldnames = ["image", "domain", "logit"] + METRIC_KEYS
    csv_path = OUT_CSV / "pattern_analysis.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"\nsaved -> {csv_path}")

    # - save aggregate stats JSON -
    stats_path = OUT_JSON / "pattern_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"saved -> {stats_path}")

    # - bar chart: real vs synth per metric -
    fig, axes = plt.subplots(1, len(METRIC_KEYS), figsize=(22, 4))
    colors = {"real": "#3a86ff", "synth": "#ff4757"}
    for c, k in enumerate(METRIC_KEYS):
        ax = axes[c]
        for di, domain in enumerate(["real", "synth"]):
            m = stats[domain][k]["mean"]
            s = stats[domain][k]["std"]
            ax.bar(di, m, yerr=s, color=colors[domain], capsize=5, width=0.6,
                   label=domain if c == 0 else "")
        ax.set_title(k, fontsize=8)
        ax.set_xticks([])
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=8)
    plt.suptitle(
        "Spatial attention metrics — real (Cityscapes) vs synthetic (GTA5)\n"
        "multiscale Grad-CAM, 20 images each, error bars = 1 std",
        fontsize=9
    )
    plt.tight_layout()
    bars_path = OUT_DIR / "pattern_analysis_bars.png"
    plt.savefig(bars_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {bars_path}")

    # - mean CAM maps for both domains -
    for domain, label in [("real", "Real (Cityscapes, 4 cities)"), ("synth", "Synthetic (GTA5)")]:
        mc = np.mean(cams_store[domain], axis=0)
        if mc.max() > 0:
            mc = mc / mc.max()
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(mc, cmap="jet", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax)
        ax.set_title(f"Mean multiscale Grad-CAM — {label}\n({len(cams_store[domain])} images)",
                     fontsize=10)
        ax.axis("off")
        plt.tight_layout()
        out = OUT_DIR / f"pattern_ms_{domain}_mean.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"saved -> {out}")

    print("\nDone.")
