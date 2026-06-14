"""
Multi-scale Grad-CAM — supervisor recommendation.
Fuses Grad-CAM from layer2, layer3, layer4 in a single forward/backward pass.
Early layers contribute spatial precision; deep layers contribute semantic weight.
Selvaraju et al. (2017): https://arxiv.org/abs/1610.02391
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import torch
import torch.nn.functional as F

from model import create_model
from utils.preprocessing import load_image, denormalize

# config
CHECKPOINT = "best_model.pt"
REAL_IMG   = "leftImg8bit_trainvaltest/leftImg8bit/train/aachen/aachen_000000_000019_leftImg8bit.png"
SYNTH_IMG  = "images/00001.png"
OUT_DIR    = Path("outputs/figures/06_multiscale_gradcam")
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    model = create_model(backbone="resnet18", hidden_dim=512, dropout_rate=0.3)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(DEVICE)


def multiscale_gradcam(model, img_tensor):
    # single forward/backward pass collects activations and gradients for all three layers
    acts, grads = {}, {}
    target_layers = {
        "layer2": model.backbone.layer2[-1],
        "layer3": model.backbone.layer3[-1],
        "layer4": model.backbone.layer4[-1],
    }

    hooks = []
    for name, layer in target_layers.items():
        hooks.append(layer.register_forward_hook(
            lambda m, inp, out, n=name: acts.update({n: out.clone()})
        ))
        hooks.append(layer.register_full_backward_hook(
            lambda m, gi, go, n=name: grads.update({n: go[0].clone()})
        ))

    x = img_tensor.unsqueeze(0).to(DEVICE)
    logit = model(x)
    score = logit if logit.item() > 0 else -logit
    model.zero_grad()
    score.backward()

    for h in hooks:
        h.remove()

    print(f"  logit: {logit.item():.4f}  →  predicted: {'synthetic' if logit.item() > 0 else 'real'}")

    cams = {}
    for name in ["layer2", "layer3", "layer4"]:
        feat = acts[name].squeeze(0)
        grad = grads[name].squeeze(0)

        print(f"  [{name}] feat: {tuple(feat.shape)}  "
              f"grad |mean|: {grad.abs().mean():.6f}  max: {grad.abs().max():.6f}")

        weights = grad.mean(dim=(1, 2))
        cam_raw = (weights[:, None, None] * feat).sum(0)

        print(f"  [{name}] CAM pre-ReLU — min: {cam_raw.min():.4f}  max: {cam_raw.max():.4f}")

        cam = F.relu(cam_raw).detach().cpu()
        cam_up = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(224, 224), mode="bilinear", align_corners=False
        ).squeeze().numpy()

        if cam_up.max() > 0:
            cam_up = cam_up / cam_up.max()

        cams[name] = cam_up

    fused = (cams["layer2"] + cams["layer3"] + cams["layer4"]) / 3.0
    if fused.max() > 0:
        fused = fused / fused.max()

    return cams, fused, logit.item()


def make_overlay(img_tensor, cam):
    rgb = denormalize(img_tensor).permute(1, 2, 0).numpy()
    heatmap = cm.jet(cam)[..., :3]
    return np.clip(0.5 * rgb + 0.5 * heatmap, 0, 1)


def run(label, img_path, model):
    print(f"\n[{label}] {img_path}")
    img = load_image(img_path)
    cams, fused, logit = multiscale_gradcam(model, img)

    panels = [
        (make_overlay(img, cams["layer2"]), "layer2"),
        (make_overlay(img, cams["layer3"]), "layer3"),
        (make_overlay(img, cams["layer4"]), "layer4"),
        (make_overlay(img, fused),          "fused (avg)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (plot, title) in zip(axes, panels):
        ax.imshow(plot)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    plt.suptitle(f"{label}   logit={logit:+.3f}", fontsize=11)
    plt.tight_layout()
    slug = label.lower().replace(" ", "_")
    out = OUT_DIR / f"multiscale_gradcam_{slug}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved → {out}")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading model...")
    model = load_model()
    print(f"  device: {DEVICE}")

    run("real",      REAL_IMG,  model)
    run("synthetic", SYNTH_IMG, model)

    print("\nDone.")
