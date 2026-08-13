# Figures for the V2 Grad-CAM dataset.
#
# Every example shown is chosen by a rule written down before looking at any map, and the
# rule is printed in the figure caption. Nothing is selected because it looks convincing.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/figures_gradcam_v2.py

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from preprocess_v2 import denormalize, load_image

G = ROOT / "outputs/v2/attributions/gradcam"
FIG = ROOT / "outputs/figures/v2_gradcam"
PRIMARY = "fused"
LAYERS = ("layer2", "layer3", "layer4")


def rgb(path):
    return denormalize(load_image(ROOT / path)).permute(1, 2, 0).numpy()


def overlay(img, cam):
    return np.clip(0.55 * img + 0.45 * plt.cm.jet(cam)[..., :3], 0, 1)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    meta = {r["image_id"]: r for r in csv.DictReader(open(G / "gradcam_meta_v2.csv"))}
    desc = {r["image_id"]: r for r in csv.DictReader(open(G / "gradcam_descriptive_v2.csv"))}
    up = np.load(G / "cams_224_v2.npz")
    summ = json.load(open(G / "gradcam_summary_v2.json"))
    ep = summ["checkpoint_epoch"]
    real = [k for k, v in meta.items() if v["domain"] == "real"]
    synth = [k for k, v in meta.items() if v["domain"] == "synthetic"]
    selection = {}

    # ---------------------------------------------------------------- Figure A
    # Rule: the 4 images per domain whose fused-map Gini is closest to that domain's
    # median. These are the most typical maps, not the most striking ones. For Cityscapes,
    # ties are broken so that four different cities are shown.
    def typical(keys, n=4, distinct_city=False):
        g = np.array([float(desc[k][f"{PRIMARY}_gini"]) for k in keys])
        med = np.median(g)
        order = np.argsort(np.abs(g - med))
        out, seen = [], set()
        for i in order:
            k = keys[i]
            c = meta[k]["city"]
            if distinct_city and c in seen:
                continue
            seen.add(c)
            out.append(k)
            if len(out) == n:
                break
        return out

    a_real = typical(real, 4, distinct_city=True)
    a_syn = typical(synth, 4)
    selection["figure_A"] = {
        "rule": "4 images per domain with fused-map Gini closest to the domain median; "
                "Cityscapes restricted to four different cities",
        "real": a_real, "synthetic": a_syn}

    fig, axes = plt.subplots(4, 6, figsize=(19, 13))
    for row in range(4):
        for blk, (keys, dom) in enumerate([(a_real, "Cityscapes"), (a_syn, "GTA5")]):
            k = keys[row]
            img = rgb(meta[k]["path"])
            cam = up[f"{k}|{PRIMARY}"].astype(np.float32)
            lg = float(meta[k]["logit"])
            city = meta[k]["city"]
            ttl = f"{dom}" + (f" / {city}" if city else "")
            for j, (pic, sub) in enumerate([(img, ttl), (cam, "Grad-CAM (fused)"),
                                            (overlay(img, cam), f"overlay   logit {lg:+.2f}")]):
                ax = axes[row][blk * 3 + j]
                ax.imshow(pic, cmap="jet" if j == 1 else None, vmin=0 if j == 1 else None,
                          vmax=1 if j == 1 else None)
                ax.set_title(sub, fontsize=8)
                ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(
        f"Figure A — Representative Grad-CAM, V2 classifier (epoch {ep}), fused layer2+3+4\n"
        f"4 per domain, selected as closest to the domain median Gini (not hand-picked). "
        f"Maps are max-normalised per image. N=100 per domain in the full set.", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(FIG / "figA_representative.png", dpi=140, bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------------- Figure B
    # Rule: per domain, the images with the lowest, median and highest |logit|. This asks
    # whether explanations look different when the model is least and most confident.
    def by_logit(keys):
        s = sorted(keys, key=lambda k: abs(float(meta[k]["logit"])))
        return [s[0], s[len(s) // 2], s[-1]]

    b_real, b_syn = by_logit(real), by_logit(synth)
    selection["figure_B"] = {
        "rule": "per domain: lowest, median and highest |logit| in the 100-image sample",
        "real": b_real, "synthetic": b_syn}

    fig, axes = plt.subplots(2, 6, figsize=(19, 7))
    for r_i, (keys, dom) in enumerate([(b_real, "Cityscapes"), (b_syn, "GTA5")]):
        for c_i, (k, lab) in enumerate(zip(keys, ["lowest |logit|", "median |logit|",
                                                  "highest |logit|"])):
            img = rgb(meta[k]["path"])
            cam = up[f"{k}|{PRIMARY}"].astype(np.float32)
            lg = float(meta[k]["logit"])
            city = meta[k]["city"]
            axes[r_i][c_i * 2].imshow(img)
            axes[r_i][c_i * 2].set_title(
                f"{dom}{' / ' + city if city else ''}\n{lab}", fontsize=8)
            axes[r_i][c_i * 2 + 1].imshow(overlay(img, cam))
            axes[r_i][c_i * 2 + 1].set_title(f"logit {lg:+.2f}", fontsize=8)
            for j in (0, 1):
                axes[r_i][c_i * 2 + j].set_xticks([])
                axes[r_i][c_i * 2 + j].set_yticks([])
    fig.suptitle("Figure B — Does confidence change the explanation?\n"
                 "Least, median and most confident image per domain (by |logit|), fused map.",
                 fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(FIG / "figB_confidence_range.png", dpi=140, bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------------- Figure C
    # Mean of the per-image max-normalised maps. This is an average of normalised maps, so
    # it describes WHERE attention falls, not how strong it is.
    def mean_map(keys, layer):
        return np.mean([up[f"{k}|{layer}"].astype(np.float32) for k in keys], 0)

    mr, ms = mean_map(real, PRIMARY), mean_map(synth, PRIMARY)
    diff = mr - ms
    lim = float(np.abs(diff).max())

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
    for j, (m, t) in enumerate([(mr, "Cityscapes mean (N=100)"),
                                (ms, "GTA5 mean (N=100)")]):
        im = axes[0][j].imshow(m, cmap="jet", vmin=0, vmax=max(mr.max(), ms.max()))
        axes[0][j].set_title(t, fontsize=10)
        plt.colorbar(im, ax=axes[0][j], fraction=0.046)
    im = axes[0][2].imshow(diff, cmap="bwr", vmin=-lim, vmax=lim)
    axes[0][2].set_title("difference (Cityscapes − GTA5)", fontsize=10)
    plt.colorbar(im, ax=axes[0][2], fraction=0.046)
    # row profiles: a purely spatial statement
    axes[0][3].plot(mr.mean(1), np.arange(224), label="Cityscapes")
    axes[0][3].plot(ms.mean(1), np.arange(224), label="GTA5")
    axes[0][3].invert_yaxis()
    axes[0][3].set_xlabel("mean normalised attention"); axes[0][3].set_ylabel("image row (0 = top)")
    axes[0][3].set_title("row profile", fontsize=10); axes[0][3].legend(fontsize=8)
    for j, L in enumerate(LAYERS):
        d = mean_map(real, L) - mean_map(synth, L)
        l2 = float(np.abs(d).max())
        im = axes[1][j].imshow(d, cmap="bwr", vmin=-l2, vmax=l2)
        axes[1][j].set_title(f"difference at {L}", fontsize=10)
        plt.colorbar(im, ax=axes[1][j], fraction=0.046)
    axes[1][3].axis("off")
    for ax in axes.ravel()[:3].tolist() + axes[1][:3].tolist():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Figure C — Mean attribution maps, V2, N=100 per domain\n"
                 "Mean of per-image max-normalised maps: this shows WHERE attention falls, "
                 "not its absolute strength. Row bands are described spatially only; naming "
                 "them after semantic classes requires the mask evidence of Phase L.",
                 fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG / "figC_aggregate.png", dpi=140, bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------------- Figure D
    def sd_map(keys, layer):
        return np.std([up[f"{k}|{layer}"].astype(np.float32) for k in keys], 0)

    sr, ss = sd_map(real, PRIMARY), sd_map(synth, PRIMARY)
    vmax = max(sr.max(), ss.max())
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
    for j, (m, t) in enumerate([(sr, "Cityscapes pixelwise SD"), (ss, "GTA5 pixelwise SD")]):
        im = axes[j].imshow(m, cmap="viridis", vmin=0, vmax=vmax)
        axes[j].set_title(t, fontsize=10); axes[j].set_xticks([]); axes[j].set_yticks([])
        plt.colorbar(im, ax=axes[j], fraction=0.046)
    # coefficient of variation tells us whether the mean map is representative
    cv_r = float((sr.mean() / mr.mean())); cv_s = float((ss.mean() / ms.mean()))
    axes[2].hist([float(desc[k][f"{PRIMARY}_gini"]) for k in real], bins=22, alpha=.65,
                 label="Cityscapes")
    axes[2].hist([float(desc[k][f"{PRIMARY}_gini"]) for k in synth], bins=22, alpha=.65,
                 label="GTA5")
    axes[2].set_xlabel("Gini of the fused map"); axes[2].set_ylabel("images")
    axes[2].set_title("per-image concentration", fontsize=10); axes[2].legend(fontsize=8)
    xs = np.arange(len(LAYERS))
    dgin = [json.load(open(G / "gradcam_descriptive_v2.json"))["per_layer"][L]["gini"]["cohen_d"]
            for L in LAYERS]
    axes[3].bar(xs, dgin, color=["#4C72B0" if d > 0 else "#C44E52" for d in dgin])
    axes[3].axhline(0, color="k", lw=1)
    axes[3].set_xticks(xs); axes[3].set_xticklabels(LAYERS)
    axes[3].set_ylabel("Cohen's d  (real − synthetic)")
    axes[3].set_title("Gini effect size flips sign with depth", fontsize=10)
    fig.suptitle(f"Figure D — Variability across the sample, N=100 per domain. "
                 f"Mean SD / mean attention = {cv_r:.2f} (Cityscapes), {cv_s:.2f} (GTA5): "
                 f"the mean map hides substantial per-image variation.", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig(FIG / "figD_variability.png", dpi=140, bbox_inches="tight")
    plt.close()

    selection["figure_C_D"] = {"rule": "all 100 images per domain, no selection",
                               "coef_variation_real": cv_r, "coef_variation_synth": cv_s}
    json.dump(selection, open(FIG / "figure_selection_rules.json", "w"), indent=2)

    for f in ["figA_representative.png", "figB_confidence_range.png",
              "figC_aggregate.png", "figD_variability.png", "figure_selection_rules.json"]:
        print(f"  saved -> {FIG/f}")
    print("\nExamples shown (for traceability):")
    for fk in ["figure_A", "figure_B"]:
        print(f"  {fk}: real={selection[fk]['real']}")
        print(f"  {' '*len(fk)}  synth={selection[fk]['synthetic']}")


if __name__ == "__main__":
    main()
