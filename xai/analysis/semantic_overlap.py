"""
Semantic overlap analysis for real Cityscapes images.

Computes Grad-CAM layer3 attention mass per Cityscapes semantic class
(road, sky, building, etc.) using gtFine labelId masks.
20 real images from 4 cities, same sample set as pattern_analysis.py.
"""

import sys, io, csv
from pathlib import Path
from contextlib import redirect_stdout
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm
import torch
import torch.nn.functional as F
from PIL import Image

from model import create_model
from utils.preprocessing import load_image, denormalize
from xai.methods.gradcam import gradcam as compute_gradcam

#  config 
CHECKPOINT = "best_model.pt"
IMG_ROOT   = Path("leftImg8bit_trainvaltest/leftImg8bit/train")
MASK_ROOT  = Path("gtFine_trainvaltest/gtFine/train")
OUT_DIR    = Path("outputs/figures/08_semantic_overlap")
OUT_RES    = Path("outputs/results/csv")
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
CROP_SIZE  = 224

# Cityscapes labelIds — subset covering the main domain-relevant classes
CLASSES = {
    7:  "road",
    8:  "sidewalk",
    11: "building",
    12: "wall",
    13: "fence",
    17: "pole",
    19: "traffic_light",
    20: "traffic_sign",
    21: "vegetation",
    22: "terrain",
    23: "sky",
    24: "person",
    26: "car",
    27: "truck",
    28: "bus",
    33: "bicycle",
}

# 20 real images: 5 from each of 4 cities — same set as pattern_analysis.py
# using relative paths within IMG_ROOT to make mask path construction simple
SAMPLE_IMGS = (
    [f"aachen/{p.name}" for p in sorted((IMG_ROOT / "aachen").glob("*.png"))[:5]]
    + [f"bochum/{p.name}" for p in sorted((IMG_ROOT / "bochum").glob("*.png"))[:5]]
    + [f"cologne/{p.name}" for p in sorted((IMG_ROOT / "cologne").glob("*.png"))[:5]]
    + [f"darmstadt/{p.name}" for p in sorted((IMG_ROOT / "darmstadt").glob("*.png"))[:5]]
)
#


def load_model():
    model = create_model(backbone="resnet18", hidden_dim=512, dropout_rate=0.3)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(DEVICE)


def get_cam_layer3(model, img):
    # layer3 is the confirmed method (Adebayo sanity check PASS, ρ=-0.43/-0.11)
    with redirect_stdout(io.StringIO()):
        layer = model.backbone.layer3[-1]
        raw, logit = compute_gradcam(model, img, layer=layer)
    cam = F.interpolate(
        torch.tensor(raw).unsqueeze(0).unsqueeze(0),
        size=(CROP_SIZE, CROP_SIZE), mode="bilinear", align_corners=False
    ).squeeze().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, logit


def img_path_to_mask_path(img_rel_str):
    p    = Path(img_rel_str)
    city = p.parent.name
    stem = p.stem.replace("_leftImg8bit", "")
    return MASK_ROOT / city / f"{stem}_gtFine_labelIds.png"


def load_mask_cropped(mask_path):
    # open as integer PNG (no RGB conversion — label IDs must stay exact)
    # apply same center crop as preprocessing.py without any interpolation
    mask_pil = Image.open(mask_path)
    w, h = mask_pil.size
    if h >= CROP_SIZE and w >= CROP_SIZE:
        top  = (h - CROP_SIZE) // 2
        left = (w - CROP_SIZE) // 2
        mask_pil = mask_pil.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
    else:
        mask_pil = mask_pil.resize((CROP_SIZE, CROP_SIZE), Image.NEAREST)
    return np.array(mask_pil, dtype=np.int32)


def attention_per_class(cam, mask):
    total = cam.sum()
    out = {}
    for label_id, cls_name in CLASSES.items():
        m = (mask == label_id)
        if m.sum() == 0:
            out[cls_name] = (float("nan"), float("nan"))
        else:
            mean_att  = float(cam[m].mean())
            mass_frac = float(cam[m].sum() / total) if total > 0 else float("nan")
            out[cls_name] = (mean_att, mass_frac)
    return out


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES.mkdir(parents=True, exist_ok=True)

    print("Loading model...")
    model = load_model()
    print(f"  device: {DEVICE}  |  {len(SAMPLE_IMGS)} images from 4 cities")

    # verify all image/mask pairs exist upfront
    print("\nChecking image/mask pairs...")
    for img_rel in SAMPLE_IMGS:
        img_path  = IMG_ROOT / img_rel
        mask_path = img_path_to_mask_path(img_rel)
        if not img_path.exists() or not mask_path.exists():
            print(f"  [ERROR] missing: {img_path.name}  or  {mask_path.name}")
            raise SystemExit(1)
    print("  all pairs OK")

    all_rows = []

    for idx, img_rel in enumerate(SAMPLE_IMGS):
        img_path  = IMG_ROOT / img_rel
        mask_path = img_path_to_mask_path(img_rel)
        print(f"\n[{idx+1:2d}/{len(SAMPLE_IMGS)}] {img_path.name}")

        img  = load_image(str(img_path))
        cam, logit = get_cam_layer3(model, img)
        mask = load_mask_cropped(str(mask_path))

        print(f"  logit={logit:+.4f}  cam_max={cam.max():.4f}")

        att = attention_per_class(cam, mask)

        # quick per-image summary (top 5 by mass)
        sorted_by_mass = sorted(
            [(cls, ma, mf) for cls, (ma, mf) in att.items() if not np.isnan(mf)],
            key=lambda x: x[2], reverse=True
        )
        print(f"  {'class':<15}  {'mean_att':>9}  {'mass_%':>7}")
        for cls, ma, mf in sorted_by_mass[:6]:
            print(f"  {cls:<15}  {ma:>9.4f}  {mf*100:>6.1f}%")

        row = {"image": img_path.name, "city": Path(img_rel).parent.name,
               "logit": f"{logit:.4f}"}
        for cls, (ma, mf) in att.items():
            row[f"{cls}_mean"] = f"{ma:.4f}" if not np.isnan(ma) else "nan"
            row[f"{cls}_mass"] = f"{mf:.4f}" if not np.isnan(mf) else "nan"
        all_rows.append(row)

        # save visual for first 3 images (original crop | cam overlay | label mask)
        if idx < 3:
            rgb     = denormalize(img).permute(1, 2, 0).numpy()
            overlay = np.clip(0.5 * rgb + 0.5 * mpl_cm.jet(cam)[..., :3], 0, 1)

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(rgb);        axes[0].set_title("Image (224×224)", fontsize=9)
            axes[1].imshow(overlay);    axes[1].set_title(f"Grad-CAM layer3 (logit={logit:+.2f})", fontsize=9)
            axes[2].imshow(mask % 34, cmap="tab20", vmin=0, vmax=33)
            axes[2].set_title("labelIds mask (mod 34)", fontsize=9)
            for ax in axes:
                ax.axis("off")
            plt.tight_layout()
            vis_path = OUT_DIR / f"semantic_overlap_example_{idx+1}.png"
            plt.savefig(vis_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  saved -> {vis_path}")

    #- aggregate over all images-
    cls_names = list(CLASSES.values())
    agg_mean, agg_mass, agg_n = {}, {}, {}
    for cls in cls_names:
        vals_m, vals_s = [], []
        for row in all_rows:
            vm = row.get(f"{cls}_mean", "nan")
            vs = row.get(f"{cls}_mass", "nan")
            if vm != "nan":
                vals_m.append(float(vm))
            if vs != "nan":
                vals_s.append(float(vs))
        agg_mean[cls] = float(np.mean(vals_m)) if vals_m else float("nan")
        agg_mass[cls] = float(np.mean(vals_s)) if vals_s else float("nan")
        agg_n[cls]    = len(vals_m)

    print("\n--- Aggregate (mean over all images, classes present in ≥1 image)")
    print(f"  {'class':<16}  {'n_imgs':>6}  {'mean_att':>9}  {'mass_%':>8}")
    # sort by mass fraction
    sorted_cls = sorted(cls_names, key=lambda c: agg_mass[c] if not np.isnan(agg_mass[c]) else -1,
                        reverse=True)
    for cls in sorted_cls:
        if np.isnan(agg_mean[cls]):
            continue
        print(f"  {cls:<16}  {agg_n[cls]:>6}  {agg_mean[cls]:>9.4f}  {agg_mass[cls]*100:>7.1f}%")

    #- save CSV-
    fieldnames = (["image", "city", "logit"]
                  + [f"{c}_mean" for c in cls_names]
                  + [f"{c}_mass" for c in cls_names])
    csv_path = OUT_RES / "semantic_overlap_cityscapes.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in all_rows:
            w.writerow(row)
    print(f"\nsaved -> {csv_path}")

    #- bar chart: per-class mean attention (classes with n >= 3)-
    plot_cls = [c for c in sorted_cls if agg_n[c] >= 3 and not np.isnan(agg_mean[c])]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(plot_cls))
    bar_mean = [agg_mean[c] for c in plot_cls]
    bar_mass = [agg_mass[c] * 100 for c in plot_cls]
    b1 = ax.bar(x - 0.2, bar_mean, width=0.35, label="mean attention", color="#3a86ff")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + 0.2, bar_mass, width=0.35, label="mass %", color="#ff4757", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_cls, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("mean attention", fontsize=9)
    ax2.set_ylabel("attention mass %", fontsize=9)
    ax.set_title(
        "Semantic overlap — Grad-CAM layer3 on real Cityscapes images\n"
        f"(n={len(all_rows)} images from 4 cities; classes with ≥3 appearances shown)",
        fontsize=9
    )
    lines = [b1, b2]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper right", fontsize=8)
    plt.tight_layout()
    fig_path = OUT_DIR / "semantic_overlap_bars.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {fig_path}")

    print("\nNote: synthetic (GTA5) semantic overlap requires DAFormer label remapping.")
    print("      Spatial statistics for synthetic are computed separately in pattern_analysis.py.")
    print("\nDone.")
