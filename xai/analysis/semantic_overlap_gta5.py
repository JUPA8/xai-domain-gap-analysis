"""
Semantic overlap analysis for GTA5 synthetic images.

Tries to load GTA5 label maps (same class ID scheme as Cityscapes):
  labels/NNNNN.png   or   labels/NNNNN_labelIds.png

If label files are not found, runs a spatial-region proxy analysis instead:
  divides the 224x224 crop into horizontal bands that correspond to the
  typical scene layout in urban driving images (sky zone, midground, road zone).

DAFormer / standard UDA label mapping for GTA5 → Cityscapes 19 classes:
  GTA5 stores labels with Cityscapes-compatible class IDs.
  Only the 19 valid training classes are used; everything else is ignored.
  Reference: Richter et al. 2016 (Playing for Data) + DAFormer (Hoyer et al. 2022).

GTA5 valid class IDs (same as Cityscapes gtFine labelId values):
  7=road  8=sidewalk  11=building  12=wall  13=fence  17=pole
  19=traffic_light  20=traffic_sign  21=vegetation  22=terrain
  23=sky  24=person  25=rider  26=car  27=truck  28=bus
  31=train  32=motorcycle  33=bicycle
"""

import sys, io, csv, json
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

# - config -
CHECKPOINT  = "best_model.pt"
IMG_DIR     = Path("images")
LABEL_DIR   = Path("labels")          # may not exist locally
OUT_DIR     = Path("outputs/figures/08_semantic_overlap")
OUT_CSV     = Path("outputs/results/csv")
OUT_JSON    = Path("outputs/results/json")
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
CROP_SIZE   = 224
N_IMGS      = 20   # first 20 GTA5 images, same set used in pattern_analysis.py
# --

# GTA5 class IDs (same as Cityscapes labelId) → name
# Only the 19 standard training classes; everything else = ignore (255).
GTA5_CLASSES = {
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
    25: "rider",
    26: "car",
    27: "truck",
    28: "bus",
    31: "train",
    32: "motorcycle",
    33: "bicycle",
}

# Spatial-region labels used as a proxy when GTA5 ground-truth labels are absent.
# Rows are defined on the 224x224 center-cropped image.
# These correspond roughly to scene structure in urban driving images:
#   sky zone:     top ~25% (rows 0–55)    — sky, distant buildings, tree tops
#   midground:    rows 56–111            — building facades, mid-distance road
#   near-road:    rows 112–167           — foreground road, sidewalk, vehicles
#   bottom zone:  bottom ~25% (168–223)  — close road surface, hood
SPATIAL_REGIONS = {
    "sky_zone":    (0,   56),
    "midground":   (56,  112),
    "near_road":   (112, 168),
    "bottom_zone": (168, 224),
}


def load_model():
    model = create_model(backbone="resnet18", hidden_dim=512, dropout_rate=0.3)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(DEVICE)


def get_cam_layer3(model, img):
    # layer3 confirmed method (sanity PASS, ρ=-0.43/-0.11)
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


def find_label_file(img_stem):
    """Try two common GTA5 label naming conventions."""
    for name in [f"{img_stem}.png", f"{img_stem}_labelIds.png"]:
        p = LABEL_DIR / name
        if p.exists():
            return p
    return None


def load_label_cropped(label_path):
    mask = Image.open(label_path)
    w, h = mask.size
    if h >= CROP_SIZE and w >= CROP_SIZE:
        top  = (h - CROP_SIZE) // 2
        left = (w - CROP_SIZE) // 2
        mask = mask.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
    else:
        mask = mask.resize((CROP_SIZE, CROP_SIZE), Image.NEAREST)
    return np.array(mask, dtype=np.int32)


def attention_per_class(cam, mask):
    total = cam.sum()
    out = {}
    for label_id, cls_name in GTA5_CLASSES.items():
        m = (mask == label_id)
        if m.sum() == 0:
            out[cls_name] = (float("nan"), float("nan"))
        else:
            mean_att  = float(cam[m].mean())
            mass_frac = float(cam[m].sum() / total) if total > 0 else float("nan")
            out[cls_name] = (mean_att, mass_frac)
    return out


def attention_per_spatial_region(cam):
    total = cam.sum()
    out = {}
    for region_name, (r0, r1) in SPATIAL_REGIONS.items():
        region = cam[r0:r1, :]
        mean_att  = float(region.mean())
        mass_frac = float(region.sum() / total) if total > 0 else float("nan")
        out[region_name] = (mean_att, mass_frac)
    return out


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    OUT_JSON.mkdir(parents=True, exist_ok=True)

    synth_paths = sorted(IMG_DIR.glob("*.png"))[:N_IMGS]
    if not synth_paths:
        print("[ERROR] no GTA5 images found in images/")
        raise SystemExit(1)

    print(f"Loading model...")
    model = load_model()
    print(f"  device: {DEVICE}")

    # check whether GTA5 label files exist
    labels_available = LABEL_DIR.exists() and any(LABEL_DIR.glob("*.png"))
    if labels_available:
        print(f"  GTA5 labels found in {LABEL_DIR} — running semantic overlap analysis")
    else:
        print(f"  GTA5 label directory not found ({LABEL_DIR})")
        print(f"  Required: labels/NNNNN.png with Cityscapes-compatible class IDs")
        print(f"  Source:   Richter et al. 2016 (Playing for Data) label download")
        print(f"  Running spatial-region proxy analysis instead.")
    print()

    all_rows_semantic = []    # populated only if labels exist
    all_rows_spatial  = []    # always populated

    for idx, img_path in enumerate(synth_paths):
        img      = load_image(str(img_path))
        cam, logit = get_cam_layer3(model, img)

        print(f"  [{idx+1:2d}/{len(synth_paths)}] {img_path.name}  logit={logit:+.4f}")

        # --- spatial region analysis (always) ---
        spatial_att = attention_per_spatial_region(cam)
        row_sp = {"image": img_path.name, "logit": round(float(logit), 4)}
        for region, (ma, mf) in spatial_att.items():
            row_sp[f"{region}_mean"] = round(ma, 4)
            row_sp[f"{region}_mass"] = round(mf, 4)
        all_rows_spatial.append(row_sp)
        print("    spatial: " + "  ".join(
            f"{r}={ma:.3f}({mf*100:.1f}%)" for r, (ma, mf) in spatial_att.items()
        ))

        # --- semantic analysis (only if labels available) ---
        if labels_available:
            label_path = find_label_file(img_path.stem)
            if label_path is None:
                print(f"    [skip] no label file for {img_path.name}")
                continue
            mask = load_label_cropped(str(label_path))
            att  = attention_per_class(cam, mask)
            row_sem = {"image": img_path.name, "logit": f"{logit:.4f}"}
            for cls, (ma, mf) in att.items():
                row_sem[f"{cls}_mean"] = f"{ma:.4f}" if not np.isnan(ma) else "nan"
                row_sem[f"{cls}_mass"] = f"{mf:.4f}" if not np.isnan(mf) else "nan"
            all_rows_semantic.append(row_sem)

        # save visual for first 4 images
        if idx < 4:
            rgb = denormalize(img).permute(1, 2, 0).numpy()
            overlay = np.clip(0.5 * rgb + 0.5 * mpl_cm.jet(cam)[..., :3], 0, 1)
            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(rgb);      axes[0].set_title("GTA5 crop (224×224)", fontsize=9)
            axes[1].imshow(overlay);  axes[1].set_title(f"Grad-CAM layer3 (logit={logit:+.2f})", fontsize=9)
            # draw horizontal region lines on overlay
            for _, (r0, _) in list(SPATIAL_REGIONS.items())[1:]:
                axes[1].axhline(r0, color="white", linewidth=0.8, alpha=0.7, linestyle="--")
            for ax in axes:
                ax.axis("off")
            plt.tight_layout()
            vis_path = OUT_DIR / f"semantic_overlap_synth_example_{idx+1}.png"
            plt.savefig(vis_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"    saved -> {vis_path}")

    #  aggregate spatial results 
    print("\n--- Spatial region attention (GTA5, proxy analysis) ---")
    print(f"  {'region':<16}  {'mean_att':>9}  {'mass_%':>8}")
    print(f"  {'-'*38}")
    agg_spatial = {}
    for region in SPATIAL_REGIONS:
        means = [r[f"{region}_mean"] for r in all_rows_spatial if f"{region}_mean" in r]
        masses = [r[f"{region}_mass"] for r in all_rows_spatial if f"{region}_mass" in r]
        agg_spatial[region] = {"mean": float(np.mean(means)), "mass": float(np.mean(masses))}
        print(f"  {region:<16}  {np.mean(means):>9.4f}  {np.mean(masses)*100:>7.1f}%")

    #  save spatial CSV 
    sp_keys = ["image", "logit"] + [f"{r}_{t}" for r in SPATIAL_REGIONS for t in ["mean", "mass"]]
    sp_path = OUT_CSV / "semantic_overlap_gta5_spatial.csv"
    with open(sp_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sp_keys)
        w.writeheader()
        w.writerows(all_rows_spatial)
    print(f"\nsaved -> {sp_path}")

    #  save JSON summary 
    json_out = {
        "n_images": len(synth_paths),
        "labels_available": labels_available,
        "method": "spatial_proxy" if not labels_available else "semantic_overlap",
        "spatial_regions": {r: {"row_range": list(SPATIAL_REGIONS[r]),
                                "mean_att": agg_spatial[r]["mean"],
                                "mean_mass_frac": agg_spatial[r]["mass"]}
                            for r in SPATIAL_REGIONS},
        "note": ("GTA5 ground-truth labels not available locally. "
                 "Spatial-region proxy used instead. "
                 "Labels available from: Richter et al. 2016 (Playing for Data). "
                 "Run this script again after placing labels in labels/."),
    }
    json_path = OUT_JSON / "semantic_overlap_gta5_summary.json"
    with open(json_path, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"saved -> {json_path}")

    #  semantic CSV (if we ran the semantic analysis) 
    if all_rows_semantic:
        cls_names = list(GTA5_CLASSES.values())
        sem_fields = (["image", "logit"]
                      + [f"{c}_mean" for c in cls_names]
                      + [f"{c}_mass" for c in cls_names])
        sem_path = OUT_CSV / "semantic_overlap_gta5.csv"
        with open(sem_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sem_fields)
            w.writeheader()
            w.writerows(all_rows_semantic)
        print(f"saved -> {sem_path}")

    #  comparison figure: spatial attention real vs synth 
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    regions = list(SPATIAL_REGIONS.keys())
    y = np.arange(len(regions))
    means_synth = [agg_spatial[r]["mean"] for r in regions]
    masses_synth = [agg_spatial[r]["mass"] * 100 for r in regions]
    axes[0].barh(y, means_synth, color="#ff4757", alpha=0.85)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(["sky zone\n(rows 0–55)", "midground\n(56–111)",
                              "near road\n(112–167)", "bottom\n(168–223)"], fontsize=9)
    axes[0].set_xlabel("mean Grad-CAM attention", fontsize=9)
    axes[0].set_title("GTA5: mean attention per spatial zone", fontsize=9)

    axes[1].barh(y, masses_synth, color="#ff4757", alpha=0.85)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("attention mass fraction (%)", fontsize=9)
    axes[1].set_title("GTA5: attention mass per spatial zone", fontsize=9)

    plt.suptitle(
        "GTA5 Grad-CAM layer3 — spatial region proxy analysis\n"
        f"({len(synth_paths)} images; GT labels not available locally)",
        fontsize=10
    )
    plt.tight_layout()
    fig_path = OUT_DIR / "semantic_overlap_gta5_spatial.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {fig_path}")

    print()
    if not labels_available:
        print("NOTE: full semantic overlap for GTA5 requires:")
        print("  1. Download GTA5 labels from: https://download.visinf.tu-darmstadt.de/data/from_games/")
        print("  2. Place label PNGs in labels/ directory")
        print("  3. Re-run this script — the DAFormer 19-class mapping is already implemented above")
    print("\nDone.")
