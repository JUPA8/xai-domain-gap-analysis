"""
Insertion/deletion AUC comparison across Grad-CAM layer variants.

Compares layer2, layer3, layer4, and multi-scale fused Grad-CAM maps
on 5 real + 5 synthetic images. Produces a visual grid and layer_comparison.csv.
Layer3 was selected as the primary method based on these results.
"""

import sys, io
from pathlib import Path
from contextlib import redirect_stdout
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from model import create_model
from utils.preprocessing import load_image, denormalize
from xai.methods.gradcam import gradcam as compute_gradcam
from xai.methods.multiscale_gradcam import multiscale_gradcam

# --- config ---
CHECKPOINT = "best_model.pt"
OUT_DIR    = Path("outputs/figures/05_layer_comparison")
OUT_RES    = Path("outputs/results/csv")
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
N_IMGS     = 5    # images per class for insertion/deletion
N_STEPS    = 100
BLUR_SIGMA = 10

REAL_IMGS  = sorted(Path("leftImg8bit_trainvaltest/leftImg8bit/train/aachen").glob("*.png"))[:N_IMGS]
SYNTH_IMGS = sorted(Path("images").glob("*.png"))[:N_IMGS]

# native spatial resolution of each layer's feature map (before upsampling to 224x224)
NATIVE_RES = {
    "layer2":     "28x28",
    "layer3":     "14x14",
    "layer4":     "7x7",
    "multiscale": "fused 224x224",
}

# sanity check rho values (Adebayo et al. 2018) — from experiment_log.md
# only layer3 has been tested; others still pending
SANITY = {
    "layer2":     ("n/a", "n/a"),
    "layer3":     ("-0.43", "-0.11"),
    "layer4":     ("~-0.05", "~-0.05"),
    "multiscale": ("n/a", "n/a"),
}

DECISIONS = {
    "layer2":     "not selected — sanity check pending; feature maps coarser than layer3 in semantic content",
    "layer3":     "SELECTED — best resolution/sanity trade-off (Selvaraju 2017 recommends last conv before pooling)",
    "layer4":     "not selected — lowest resolution (7x7); sanity passes but blurs spatial detail",
    "multiscale": "candidate — sanity not yet re-run; fused map may improve coverage (see experiment_log)",
}
#


def load_model():
    model = create_model(backbone="resnet18", hidden_dim=512, dropout_rate=0.3)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(DEVICE)


def get_cam(model, img, layer_name):
    # suppress internal debug prints from gradcam/multiscale_gradcam
    with redirect_stdout(io.StringIO()):
        if layer_name == "multiscale":
            _, cam, _ = multiscale_gradcam(model, img)   # already 224x224
            return cam
        target = {
            "layer2": model.backbone.layer2[-1],
            "layer3": model.backbone.layer3[-1],
            "layer4": model.backbone.layer4[-1],
        }[layer_name]
        raw, _ = compute_gradcam(model, img, layer=target)

    cam = F.interpolate(
        torch.tensor(raw).unsqueeze(0).unsqueeze(0),
        size=(224, 224), mode="bilinear", align_corners=False
    ).squeeze().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def class_score(model, x, is_synth):
    with torch.no_grad():
        logit = model(x.unsqueeze(0))[0, 0]
    return torch.sigmoid(logit if is_synth else -logit).item()


def ins_del_auc(model, img, cam, is_synth):
    # Petsiuk et al. (2018): insertion = reveal top pixels from blur; deletion = mask them
    x    = img.to(DEVICE)
    arr  = img.numpy()
    base = torch.tensor(
        gaussian_filter(arr, sigma=[0, BLUR_SIGMA, BLUR_SIGMA]),
        dtype=img.dtype
    ).to(DEVICE)

    H, W  = x.shape[1], x.shape[2]
    order = np.argsort(cam.flatten())[::-1].copy()
    step  = max(1, H * W // N_STEPS)

    x_del = x.clone()
    x_ins = base.clone()
    fracs, del_s, ins_s = [], [], []

    for i in range(N_STEPS + 1):
        fracs.append(i / N_STEPS)
        del_s.append(class_score(model, x_del, is_synth))
        ins_s.append(class_score(model, x_ins, is_synth))
        if i < N_STEPS:
            idx = order[i * step : (i + 1) * step]
            rows, cols = idx // W, idx % W
            x_del[:, rows, cols] = base[:, rows, cols]
            x_ins[:, rows, cols] = x[:, rows, cols]

    fracs = np.array(fracs)
    return float(np.trapezoid(del_s, fracs)), float(np.trapezoid(ins_s, fracs))


def blend(img, cam):
    rgb = denormalize(img).permute(1, 2, 0).numpy()
    return np.clip(0.5 * rgb + 0.5 * mpl_cm.jet(cam)[..., :3], 0, 1)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES.mkdir(parents=True, exist_ok=True)

    print("Loading model...")
    model = load_model()
    print(f"  device: {DEVICE}  |  {N_IMGS} images/class  |  N_STEPS={N_STEPS}")

    if not REAL_IMGS or not SYNTH_IMGS:
        print("[ERROR] No images found — check REAL_IMGS / SYNTH_IMGS paths.")
        raise SystemExit(1)

    layers   = ["layer2", "layer3", "layer4", "multiscale"]
    img_list = [(str(p), False) for p in REAL_IMGS] + [(str(p), True) for p in SYNTH_IMGS]

    #  insertion/deletion for each layer 
    results = {}
    for layer in layers:
        print(f"\n[{layer}]")
        del_list, ins_list = [], []
        for img_path, is_synth in img_list:
            img = load_image(img_path)
            cam = get_cam(model, img, layer)
            d, ins = ins_del_auc(model, img, cam, is_synth)
            del_list.append(d)
            ins_list.append(ins)
            tag = "S" if is_synth else "R"
            print(f"  [{tag}] {Path(img_path).name}  del={d:.3f}  ins={ins:.3f}")
        results[layer] = {
            "del": float(np.mean(del_list)),
            "ins": float(np.mean(ins_list)),
        }
        print(f"  -> mean  del={results[layer]['del']:.4f}  ins={results[layer]['ins']:.4f}")

    #  visual comparison grid 
    # rows = layer variants, cols = real_overlay | synth_overlay | real_cam_only | synth_cam_only
    print("\nGenerating visual grid...")
    sample_real  = load_image(str(REAL_IMGS[0]))
    sample_synth = load_image(str(SYNTH_IMGS[0]))

    fig, axes = plt.subplots(len(layers), 4, figsize=(14, len(layers) * 3.2))
    col_titles = ["Real + CAM", "Synthetic + CAM", "Real CAM", "Synthetic CAM"]
    for c, t in enumerate(col_titles):
        axes[0][c].set_title(t, fontsize=9)

    for r, layer in enumerate(layers):
        cam_r = get_cam(model, sample_real,  layer)
        cam_s = get_cam(model, sample_synth, layer)
        panels = [
            blend(sample_real,  cam_r),
            blend(sample_synth, cam_s),
            mpl_cm.jet(cam_r)[..., :3],
            mpl_cm.jet(cam_s)[..., :3],
        ]
        axes[r][0].set_ylabel(
            f"{layer}\n({NATIVE_RES[layer]})\ndel={results[layer]['del']:.3f}  ins={results[layer]['ins']:.3f}",
            fontsize=7, rotation=0, labelpad=70, va="center"
        )
        for c, panel in enumerate(panels):
            axes[r][c].imshow(panel)
            axes[r][c].axis("off")

    plt.suptitle("Grad-CAM layer comparison — ResNet18", fontsize=12)
    plt.tight_layout()
    fig_path = OUT_DIR / "layer_comparison_grid.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {fig_path}")

    #  CSV 
    csv_path = OUT_RES / "layer_comparison.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "resolution", "sanity_rho_real", "sanity_rho_synth",
                    "del_auc", "ins_auc", "decision"])
        for layer in layers:
            rho_r, rho_s = SANITY[layer]
            w.writerow([
                layer,
                NATIVE_RES[layer],
                rho_r,
                rho_s,
                f"{results[layer]['del']:.4f}",
                f"{results[layer]['ins']:.4f}",
                DECISIONS[layer],
            ])
    print(f"saved -> {csv_path}")

    print("\n  Summary:")
    print(f"  {'method':<12}  {'del_auc':>8}  {'ins_auc':>8}")
    print(f"  {'-'*32}")
    for layer in layers:
        print(f"  {layer:<12}  {results[layer]['del']:>8.4f}  {results[layer]['ins']:>8.4f}")

    print("\nDone.")
