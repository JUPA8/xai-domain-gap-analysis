# Does the corrected classifier actually use colour, or does it only look that way?
#
# validate_v2.py found that single colour statistics separate the domains almost
# perfectly on their own (b_mean AUC 0.959) and that the model logit correlates 0.83
# with them. That correlation is not evidence by itself: any feature that tracks the
# label correlates with a logit that also tracks the label. Three tests separate the
# two explanations.
#
#   A  within-domain correlation - if the model reads colour, then among REAL images
#      the more "synthetic-looking" ones should get higher logits
#   B  how well a logistic regression on those 6 statistics alone does the task
#   C  ablations that destroy one cue at a time and re-test the trained model
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/shortcut_probe_v2.py

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v2 import load_splits
from model import create_model
from preprocess_v2 import CROP, MEAN, STD, crop_left, resized_size

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/v2"
FEATS = ["luminance", "sat_white_frac", "contrast_std", "r_mean", "g_mean", "b_mean"]


def crop_rgb(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    nw, nh = resized_size(w, h)
    im = TF.resize(im, [nh, nw])
    l = crop_left(nw)
    return im.crop((l, 0, l + CROP, CROP))


def features(a):
    return [a.mean(), (a.min(2) == 255).mean() * 255, a.std(),
            a[:, :, 0].mean(), a[:, :, 1].mean(), a[:, :, 2].mean()]


def to_tensor(im):
    return TF.normalize(TF.to_tensor(im), list(MEAN), list(STD))


def ablate(im, kind):
    a = np.array(im).astype(np.float32)
    if kind == "original":
        return to_tensor(im)
    if kind == "grayscale":
        # removes ALL colour, keeps texture and layout
        return to_tensor(TF.to_grayscale(im, num_output_channels=3))
    if kind == "channel_standardised":
        # removes global colour statistics (per-image mean/std per channel),
        # keeps local structure and texture
        b = (a - a.mean((0, 1))) / (a.std((0, 1)) + 1e-6)
        b = np.clip(b * 40 + 128, 0, 255)
        return to_tensor(Image.fromarray(b.astype(np.uint8)))
    if kind == "heavy_blur":
        # destroys texture and high-frequency render noise, keeps colour and layout
        return to_tensor(TF.gaussian_blur(im, 21, sigma=8.0))
    if kind == "very_heavy_blur":
        # kernel wide enough not to truncate the Gaussian, so the low-pass is real
        return to_tensor(TF.gaussian_blur(im, 65, sigma=16.0))
    if kind == "high_pass":
        # the complement: keeps texture and edges, removes colour and coarse layout
        lo = np.array(TF.gaussian_blur(im, 65, sigma=16.0)).astype(np.float32)
        hp = np.clip(a - lo + 128, 0, 255)
        return to_tensor(Image.fromarray(hp.astype(np.uint8)))
    if kind == "downsample_32":
        # another way to remove high frequencies, without a blur kernel
        return to_tensor(im.resize((32, 32), Image.BILINEAR).resize((CROP, CROP), Image.BILINEAR))
    raise ValueError(kind)


@torch.no_grad()
def logits_for(model, paths, device, kind, bs=32):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([ablate(crop_rgb(p), kind) for p in paths[i:i + bs]]).to(device)
        out.append(model(x).squeeze(1).cpu())
    return torch.cat(out)


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ck = torch.load(OUT / "best_model_v2.pt", map_location=device, weights_only=False)
    model = create_model(backbone="resnet18", pretrained=False, hidden_dim=512, dropout_rate=0.3)
    model.load_state_dict(ck["model_state_dict"])
    model = model.to(device).eval()

    splits = load_splits()
    test_paths = [p for p, _ in splits["test"]]
    test_y = np.array([l for _, l in splits["test"]], dtype=float)
    report = {}

    print("=" * 74)
    print("A. WITHIN-DOMAIN CORRELATION (removes the label-induced part)")
    print("=" * 74)
    X = np.array([features(np.array(crop_rgb(p)).astype(np.float32)) for p in test_paths])
    logit = logits_for(model, test_paths, device, "original").numpy()
    print(f"  {'feature':18s} {'overall r':>10} {'r within real':>15} {'r within synth':>16}")
    within = {}
    for j, f in enumerate(FEATS):
        r_all = np.corrcoef(X[:, j], logit)[0, 1]
        r_r = np.corrcoef(X[test_y == 0, j], logit[test_y == 0])[0, 1]
        r_s = np.corrcoef(X[test_y == 1, j], logit[test_y == 1])[0, 1]
        within[f] = {"overall": float(r_all), "within_real": float(r_r), "within_synth": float(r_s)}
        print(f"  {f:18s} {r_all:10.3f} {r_r:15.3f} {r_s:16.3f}")
    report["within_domain_correlation"] = within
    mx = max(max(abs(v["within_real"]), abs(v["within_synth"])) for v in within.values())
    print(f"\n  largest |within-domain r| = {mx:.3f}")
    print("  A colour-driven model would show strong within-domain correlation.")

    print("\n" + "=" * 74)
    print("B. CAN THE 6 STATISTICS ALONE DO THE JOB? (logistic regression)")
    print("=" * 74)
    tr_paths = [p for p, _ in splits["train"]]
    tr_y = np.array([l for _, l in splits["train"]], dtype=float)
    print(f"  extracting features for {len(tr_paths)} training images ...")
    Xtr = np.array([features(np.array(crop_rgb(p)).astype(np.float32)) for p in tr_paths])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr_n, Xte_n = (Xtr - mu) / sd, (X - mu) / sd
    w, b = np.zeros(Xtr_n.shape[1]), 0.0
    for _ in range(4000):                      # plain gradient descent, no sklearn needed
        p = 1 / (1 + np.exp(-(Xtr_n @ w + b)))
        g = Xtr_n.T @ (p - tr_y) / len(tr_y)
        w -= 0.5 * g
        b -= 0.5 * (p - tr_y).mean()
    acc_tr = (((Xtr_n @ w + b) > 0) == tr_y).mean()
    acc_te = (((Xte_n @ w + b) > 0) == test_y).mean()
    print(f"  colour-only logistic regression:  train acc {acc_tr:.4f}   test acc {acc_te:.4f}")
    print(f"  trained ResNet18 for comparison:  test acc 1.0000")
    report["colour_only_logreg"] = {"train_acc": float(acc_tr), "test_acc": float(acc_te)}

    print("\n" + "=" * 74)
    print("C. ABLATIONS — destroy one cue at a time, re-test the trained model")
    print("=" * 74)
    print(f"  {'condition':22s} {'what it removes':32s} {'test acc':>9} {'mean |logit|':>13}")
    abl = {}
    for kind, what in [("original", "nothing"),
                       ("grayscale", "all colour"),
                       ("channel_standardised", "global colour statistics"),
                       ("heavy_blur", "texture (sigma 8, kernel 21)"),
                       ("very_heavy_blur", "texture (sigma 16, untruncated)"),
                       ("downsample_32", "everything above 32x32"),
                       ("high_pass", "colour + coarse layout, keeps texture")]:
        lg = logits_for(model, test_paths, device, kind).numpy()
        acc = (((lg > 0).astype(float)) == test_y).mean()
        abl[kind] = {"accuracy": float(acc), "mean_abs_logit": float(np.abs(lg).mean()),
                     "removes": what}
        print(f"  {kind:22s} {what:32s} {acc:9.4f} {np.abs(lg).mean():13.2f}")
    report["ablations"] = abl

    print("\n  Reading: if accuracy survives grayscale and channel standardisation, the")
    print("  model is not a colour detector. If it collapses under heavy blur, its cue")
    print("  is texture / rendering detail, which is what we want to explain.")

    json.dump(report, open(OUT / "shortcut_probe_v2.json", "w"), indent=2)
    print(f"\nsaved -> {OUT/'shortcut_probe_v2.json'}")


if __name__ == "__main__":
    main()
