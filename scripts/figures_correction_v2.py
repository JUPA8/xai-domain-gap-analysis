# Report-ready figures explaining the V1 -> V2 correction.
#
# Every number is read from a verified artefact; none is typed into the script.
#   outputs/v2/historical/v1_reproduction.json   V1 metrics and training history
#   outputs/v2/training_history_v2.json          V2 curves
#   outputs/v2/lr_schedule_realised.json         V2 per-step learning rate
#   outputs/v2/per_sample_test.csv               V2 test logits
#   outputs/v2/logit_trace_v2.json               worked logit examples
#   outputs/v2/egovehicle_probe_v2.json          bonnet measurements
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/figures_correction_v2.py

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from preprocess_v2 import CROP, crop_left, denormalize, load_image, resized_size
from data_v2 import load_splits

V2 = ROOT / "outputs/v2"
FIG = ROOT / "outputs/figures/v2_correction"
BLUE, RED = "#2b6cb0", "#c53030"


def fig1_correction_summary():
    """Why was the classifier rebuilt, and did the correction work?"""
    v1 = json.load(open(V2 / "historical/v1_reproduction.json"))
    h1 = v1["training_history"]
    h2 = json.load(open(V2 / "training_history_v2.json"))
    lr2 = [s[1] for s in json.load(open(V2 / "lr_schedule_realised.json"))["per_step_lr"]]
    v2_logits = np.array([float(r["logit"])
                          for r in csv.DictReader(open(V2 / "per_sample_test.csv"))])
    v1_rows = list(csv.DictReader(open(V2 / "historical/v1_test_logits.csv")))
    v1_logits = np.array([float(r["logit"]) for r in v1_rows if r["crop"] == "224"])

    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))

    # A: realised learning rate, per epoch
    # A log axis cannot show zero. V1's first two epochs were exactly 0.0, so they are
    # drawn separately at the axis floor and labelled, rather than silently floored to a
    # small positive number that would read as "nearly zero" instead of "zero".
    lr1 = np.array(h1["learning_rate"], float)
    ep1 = np.arange(1, len(lr1) + 1)
    nz = lr1 > 0
    floor = 1e-10
    ax[0].semilogy(ep1[nz], lr1[nz], "o-", color=RED, ms=3, label="V1 (as recorded)")
    ax[0].semilogy(ep1[~nz], np.full((~nz).sum(), floor), "x", color=RED, ms=9, mew=2)
    ax[0].annotate(f"exactly 0.0\n(epochs 1-{int((~nz).sum())})",
                   xy=(1.2, floor), xytext=(3.2, floor * 12), fontsize=7.5, color=RED,
                   arrowprops=dict(arrowstyle="->", color=RED, lw=.9))
    ax[0].semilogy(range(1, len(h2["lr_head"]) + 1), h2["lr_head"], "o-", color=BLUE, ms=3,
                   label="V2")
    ax[0].axhline(1e-4, ls=":", c="k", lw=1)
    ax[0].text(len(h2["lr_head"]) * 0.42, 1.4e-4, "configured 1e-4", fontsize=8)
    ax[0].set_ylim(floor / 3, 5e-4)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("learning rate (log scale)")
    ax[0].set_title("A  Learning rate actually applied"); ax[0].legend(fontsize=8, loc="lower right")

    # B: training behaviour
    ax[1].plot(range(1, len(h1["train_acc"]) + 1), h1["train_acc"], "o-", color=RED, ms=3,
               label="V1 train")
    ax[1].plot(range(1, len(h1["val_acc"]) + 1), h1["val_acc"], "s--", color=RED, ms=3,
               alpha=.55, label="V1 val")
    ax[1].plot(range(1, len(h2["train_acc"]) + 1), h2["train_acc"], "o-", color=BLUE, ms=3,
               label="V2 train")
    ax[1].plot(range(1, len(h2["val_acc"]) + 1), h2["val_acc"], "s--", color=BLUE, ms=3,
               alpha=.55, label="V2 val")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].set_ylim(0.45, 1.03)
    ax[1].set_title("B  Learning behaviour"); ax[1].legend(fontsize=7, loc="lower right")

    # C: decision confidence
    ax[2].hist(v1_logits, bins=30, color=RED, alpha=.7, label=f"V1  (mean |z| = "
               f"{np.abs(v1_logits).mean():.2f})")
    ax[2].hist(v2_logits, bins=30, color=BLUE, alpha=.7, label=f"V2  (mean |z| = "
               f"{np.abs(v2_logits).mean():.2f})")
    ax[2].axvline(0, c="k", lw=1)
    ax[2].set_xlabel("logit z  (negative = real, positive = synthetic)")
    ax[2].set_ylabel("test images"); ax[2].set_title("C  Decision confidence")
    ax[2].legend(fontsize=7)

    # D: evaluation geometry
    m = v1["test_metrics_by_geometry"]
    v2m = json.load(open(V2 / "test_results_v2.json"))["metrics"]["test"]
    labels = ["V1\neval @512\n(as reported)", "V1\n@224\n(geometry used\nby its own xAI)",
              "V2\n@224\n(one geometry)"]
    vals = [m["crop_512"]["accuracy"], m["crop_224"]["accuracy"], v2m["accuracy"]]
    bars = ax[3].bar(range(3), vals, color=[RED, RED, BLUE], alpha=.85)
    ax[3].set_ylim(0.9, 1.005); ax[3].set_xticks(range(3))
    ax[3].set_xticklabels(labels, fontsize=7)
    ax[3].set_ylabel("test accuracy  (N = 200)")
    ax[3].set_title("D  Evaluation vs explanation geometry")
    for b, v in zip(bars, vals):
        ax[3].text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.4f}", ha="center",
                   fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "fig_correction_summary.png", dpi=150, bbox_inches="tight")
    plt.close()


def fig2_preprocessing():
    """What the model sees, before and after the preprocessing correction."""
    splits = load_splits()
    ex = [("Cityscapes  2048x1024", next(p for p, l in splits["test"] if l == 0)),
          ("GTA5  1914x1052", next(p for p, l in splits["test"] if l == 1))]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for r, (tag, p) in enumerate(ex):
        img = Image.open(p).convert("RGB")
        w, h = img.size
        nw, _ = resized_size(w, h)
        l = crop_left(nw)
        # native frame with both crop windows drawn on it
        axes[r][0].imshow(np.array(img))
        c1 = ((w - CROP) // 2, (h - CROP) // 2)
        axes[r][0].add_patch(plt.Rectangle(c1, CROP, CROP, ec=RED, fc="none", lw=2.5))
        sx = w / nw
        axes[r][0].add_patch(plt.Rectangle((l * sx, 0), CROP * sx, h, ec=BLUE, fc="none",
                                           lw=2.5))
        axes[r][0].set_title(f"{tag}\nred = V1 crop, blue = V2 region", fontsize=9)
        # V1 input
        axes[r][1].imshow(np.array(TF.center_crop(img, [CROP, CROP])))
        axes[r][1].set_title(f"V1 input: 224 centre crop\n"
                             f"{CROP*CROP/(w*h)*100:.1f}% of the image", fontsize=9)
        # V2 input
        axes[r][2].imshow(denormalize(load_image(p)).permute(1, 2, 0).numpy())
        axes[r][2].set_title(f"V2 input: resize short side to 224, then crop\n"
                             f"{CROP/nw*100:.0f}% of width, 100% of height", fontsize=9)
        for c in range(3):
            axes[r][c].set_xticks([]); axes[r][c].set_yticks([])
    fig.suptitle("Preprocessing correction: the V1 crop sampled a patch from the middle of "
                 "the frame; the V2 input keeps the full vertical extent of the scene",
                 fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG / "fig_preprocessing_v1_v2.png", dpi=150, bbox_inches="tight")
    plt.close()


def fig3_logit_pipeline():
    """Where does the logit printed on a Grad-CAM figure come from?"""
    tr = json.load(open(V2 / "logit_trace_v2.json"))
    fig = plt.figure(figsize=(15, 5.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.5, 1.2])
    for r, ex in enumerate(tr["examples"]):
        pp = ex["preprocessing"]
        img = Image.open(ROOT / ex["image_path"]).convert("RGB")
        a = fig.add_subplot(gs[r, 0]); a.imshow(np.array(img)); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{Path(ex['image_path']).name[:22]}\n{pp['native_size'][0]}x"
                    f"{pp['native_size'][1]}", fontsize=8)
        b = fig.add_subplot(gs[r, 1])
        b.imshow(denormalize(load_image(ROOT / ex["image_path"])).permute(1, 2, 0).numpy())
        b.set_xticks([]); b.set_yticks([])
        b.set_title(f"preprocessed\n{tuple(pp['final_shape'])}", fontsize=8)
        c = fig.add_subplot(gs[r, 2]); c.axis("off")
        c.text(0, .5, "ResNet18 backbone\n(fc replaced)\n"
                      "-> 512-d feature\n-> Linear(512, 1)\n-> one logit z",
               fontsize=9, va="center", family="monospace")
        d = fig.add_subplot(gs[r, 3]); d.axis("off")
        z = ex["raw_logit"]; ps = ex["sigmoid_probability_synthetic"]
        d.text(0, .5, f"z = {z:+.4f}\n"
                      f"P(synthetic) = sigmoid(z)\n            = {ps:.6f}\n"
                      f"P(real)      = {1-ps:.6f}\n"
                      f"z > 0 ?  ->  {ex['predicted_domain']}\n"
                      f"true: {ex['true_domain']}",
               fontsize=9, va="center", family="monospace",
               bbox=dict(fc="#eef4fb" if ex["true_label"] == 0 else "#fdeeee", ec="none"))
    fig.suptitle("How the logit shown on every attribution figure is produced\n"
                 f"checkpoint {tr['checkpoint']} (sha256 {tr['checkpoint_sha256_16']}); "
                 "values read from outputs/v2/logit_trace_v2.json", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig(FIG / "fig_logit_pipeline.png", dpi=150, bbox_inches="tight")
    plt.close()


def fig4_bonnet():
    """Is the attended ego-vehicle bonnet necessary for the decision?"""
    pr = json.load(open(V2 / "egovehicle_probe_v2.json"))
    man = json.load(open(V2 / "attributions/sample_manifest_v2.json"))
    up = np.load(V2 / "attributions/gradcam/cams_224_v2.npz")
    from preprocess_v2 import load_mask
    r0 = man["real"][0]
    p = ROOT / r0["path"]
    mp = (ROOT / "gtFine_trainvaltest/gtFine" / p.parent.parent.name / p.parent.name /
          (p.stem.replace("_leftImg8bit", "") + "_gtFine_labelIds.png"))
    img = denormalize(load_image(p)).permute(1, 2, 0).numpy()
    ego = np.array(load_mask(mp)) == 1
    cam = up[f"{r0['image_id']}|layer3"].astype(np.float32)

    fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
    ax[0].imshow(img); ax[0].set_title("Cityscapes image (V2 input)", fontsize=9)
    ax[1].imshow(np.clip(.55 * img + .45 * plt.cm.jet(cam)[..., :3], 0, 1))
    ax[1].set_title("Grad-CAM, layer3", fontsize=9)
    ov = img.copy(); ov[ego] = [1, 0, 0]
    ax[2].imshow(np.clip(.6 * img + .4 * ov, 0, 1))
    ax[2].set_title(f"ego vehicle (labelId 1)\n{pr['ego_area_share_mean']*100:.1f}% of the crop, "
                    f"100/100 images", fontsize=9)
    for a in ax[:3]:
        a.set_xticks([]); a.set_yticks([])

    occ = pr["occlusion"]
    names = [k for k in occ if k.startswith("bottom") or k == "none (reference)"]
    order = ["none (reference)"] + sorted([n for n in names if n != "none (reference)"],
                                          key=lambda s: int(s.split()[1]))
    acc = [occ[n]["accuracy"] for n in order]
    lg = [occ[n]["mean_abs_logit"] for n in order]
    x = np.arange(len(order))
    a2 = ax[3]
    a2.bar(x - .2, acc, .4, color=BLUE, label="test accuracy")
    a2.set_ylim(0.85, 1.02); a2.set_ylabel("test accuracy (N = 200)")
    a3 = a2.twinx()
    a3.bar(x + .2, lg, .4, color="#dd8452", label="mean |logit|")
    a3.set_ylabel("mean |logit|")
    a2.set_xticks(x)
    a2.set_xticklabels(["none"] + [n.split()[1] + " rows" for n in order[1:]], fontsize=8)
    a2.set_xlabel("bottom rows occluded")
    a2.set_title("Occlusion: accuracy survives, confidence falls", fontsize=9)
    h1, l1 = a2.get_legend_handles_labels(); h2_, l2 = a3.get_legend_handles_labels()
    a2.legend(h1 + h2_, l1 + l2, fontsize=7, loc="lower left")

    fig.suptitle(
        f"The ego-vehicle bonnet is attended more than its area warrants "
        f"({pr['ego_attention_ratio_layer3']:.2f}x at layer3), but occluding it entirely "
        f"leaves test accuracy at {occ['bottom 56 rows removed (25%)']['accuracy']:.4f}. "
        "Attended, not necessary.", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig(FIG / "fig_bonnet_test.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in (fig1_correction_summary, fig2_preprocessing, fig3_logit_pipeline, fig4_bonnet):
        fn()
        print(f"  ok  {fn.__name__}")
    for f in sorted(FIG.glob("*.png")):
        print(f"  saved -> {f}  ({f.stat().st_size/1e3:.0f} kB)")
