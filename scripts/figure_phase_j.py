# Phase J figures. Every plotted number is read from phase_j_dgs.json / phase_j_audit.json /
# phase_j_per_image.csv and mirrored into fig_phase_j_data.json, so the figures can be checked
# against the numbers without opening them. Nothing is typed in.
#
# Selection rule for the example figure, declared here and applied in code:
#   for each domain, the image whose per-image Gini (Grad-CAM layer4, bonnet included) is
#   closest to that domain's median. No image is chosen by eye.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/figure_phase_j.py

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_v2 import CROP, denormalize, load_image, load_mask
from xai.v2.spatial_dgs_v2 import METRICS

D = ROOT / "outputs/v2/dgs"
FIG = ROOT / "outputs/figures/v2_dgs"
METHODS = ["gradcam", "scorecam"]
LAYERS = ["layer3", "layer4"]
BONNET = ["included", "excluded"]
LAB = {"gradcam": "Grad-CAM", "scorecam": "ScoreCAM"}
COL = {"gradcam": "#2b6cb0", "scorecam": "#2f855a"}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ran = json.load(open(D / "phase_j_dgs.json"))
    aud = json.load(open(D / "phase_j_audit.json"))
    rows = list(csv.DictReader(open(D / "phase_j_per_image.csv")))
    comp = {"note": "numbers behind the Phase J figures"}

    keys = [f"{m}|{l}|{b}" for m in METHODS for l in LAYERS for b in BONNET]
    dgsv = [aud["dgs_table"][k]["DGS_cohen"] for k in keys]
    cis = [aud["dgs_table"][k]["ci95_cohen"] for k in keys]
    comp["dgs_cohen"] = dict(zip(keys, dgsv))
    comp["ci95"] = dict(zip(keys, cis))

    # ------------------------------------------------------------------ figure 1
    fig = plt.figure(figsize=(18.5, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.42, wspace=0.3)

    # A: the eight values
    a = fig.add_subplot(gs[0, :2])
    x = np.arange(8)
    colors = [COL[k.split("|")[0]] for k in keys]
    hatch = ["" if k.split("|")[2] == "included" else "//" for k in keys]
    for i in range(8):
        a.bar(x[i], dgsv[i], color=colors[i], alpha=0.85, hatch=hatch[i], edgecolor="white")
        a.plot([x[i], x[i]], cis[i], color="k", lw=1.4)
        a.plot([x[i] - .08, x[i] + .08], [cis[i][0]] * 2, color="k", lw=1.4)
        a.plot([x[i] - .08, x[i] + .08], [cis[i][1]] * 2, color="k", lw=1.4)
        a.text(x[i], cis[i][1] + 0.04, f"{dgsv[i]:.3f}", ha="center", fontsize=8.5)
    for thr, name in [(0.2, "small"), (0.5, "medium"), (0.8, "large")]:
        a.axhline(thr, color="gray", ls="--", lw=0.8, alpha=0.7)
        a.text(7.6, thr + 0.02, name, color="gray", fontsize=7.5, ha="right")
    a.set_xticks(x)
    a.set_xticklabels([f"{LAB[k.split('|')[0]]}\n{k.split('|')[1]}\nbonnet {k.split('|')[2]}"
                       for k in keys], fontsize=7.5)
    a.set_ylabel("Spatial DGS (DGS_cohen)", fontsize=10)
    a.set_title("A  Spatial Domain Gap Score, all eight conditions\n"
                "bars = mean over 9 spatial metrics of Cohen's d; whiskers = descriptive "
                "95% bootstrap CI (2000 resamples, added in the audit, not a pre-registered test)",
                fontsize=9.5)

    # B: sensitivity magnitudes
    a = fig.add_subplot(gs[0, 2])
    ax_ = aud["sensitivity"]["axis_magnitude"]
    names = ["layer\n(3 vs 4)", "method\n(GC vs SC)", "bonnet\n(in vs ex)"]
    ks = ["layer", "method", "bonnet"]
    a.bar(range(3), [ax_[k]["mean"] for k in ks], color=["#805ad5", "#dd6b20", "#718096"],
          alpha=0.85)
    for i, k in enumerate(ks):
        a.plot([i, i], [ax_[k]["min"], ax_[k]["max"]], color="k", lw=1.4)
        a.text(i, ax_[k]["max"] + 0.03, f"{ax_[k]['mean']:.3f}", ha="center", fontsize=9)
    a.set_xticks(range(3)); a.set_xticklabels(names, fontsize=8.5)
    a.set_ylabel("|change in DGS_cohen|", fontsize=9.5)
    a.set_title("B  how much each axis moves the score\nbar = mean, whisker = min..max",
                fontsize=9.5)
    comp["axis_magnitude"] = ax_

    # C: per-metric Cohen's d heatmap
    a = fig.add_subplot(gs[1, :2])
    M = np.array([[ran["conditions"][k]["per_metric"][m]["cohen_d"] for k in keys]
                  for m in METRICS])
    im = a.imshow(M, cmap="magma", aspect="auto")
    a.set_xticks(range(8))
    a.set_xticklabels([f"{LAB[k.split('|')[0]][:2]}·{k.split('|')[1][-1]}·{k.split('|')[2][:3]}"
                       for k in keys], fontsize=8)
    a.set_yticks(range(len(METRICS))); a.set_yticklabels(METRICS, fontsize=8.5)
    for i in range(len(METRICS)):
        for j in range(8):
            a.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7,
                   color="white" if M[i, j] < M.max() * 0.6 else "black")
    plt.colorbar(im, ax=a, fraction=0.03, label="Cohen's d")
    a.set_title("C  per-metric effect size behind each score "
                "(the DGS is the column mean of this panel)", fontsize=9.5)
    comp["per_metric_cohen_d"] = {m: dict(zip(keys, M[i].tolist()))
                                  for i, m in enumerate(METRICS)}

    # D: sign consistency
    a = fig.add_subplot(gs[1, 2])
    S = np.array([aud["gap_signs"][m]["signs"] for m in METRICS])
    a.imshow(S, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    a.set_xticks(range(8))
    a.set_xticklabels([f"{LAB[k.split('|')[0]][:2]}·{k.split('|')[1][-1]}·{k.split('|')[2][:3]}"
                       for k in keys], fontsize=7, rotation=90)
    a.set_yticks(range(len(METRICS)))
    a.set_yticklabels([m + ("" if aud["gap_signs"][m]["consistent"] else "  *")
                       for m in METRICS], fontsize=8)
    a.set_title("D  direction of the gap\nred = real > synthetic, blue = synthetic > real\n"
                "* = direction is not stable across conditions", fontsize=9)
    comp["gap_signs"] = aud["gap_signs"]

    fig.suptitle("Phase J - Spatial Domain Gap Score across attribution method, layer and "
                 "ego-vehicle condition. N = 100 Cityscapes + 100 GTA5, identical images in "
                 "every condition, V2 checkpoint 6d2e77d3. DGS definition unchanged from the "
                 "existing project code.", fontsize=11)
    plt.savefig(FIG / "fig_phase_j_dgs.png", dpi=145, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------ figure 2
    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    items = man["real"] + man["synthetic"]
    gmaps = np.load(ROOT / "outputs/v2/attributions/gradcam/cams_224_v2.npz")
    smaps = np.load(ROOT / "outputs/v2/attributions/scorecam/scorecam_224_v2.npz")
    src = {"gradcam": gmaps, "scorecam": smaps}

    fig, ax = plt.subplots(2, 5, figsize=(17.5, 8.6))
    fig.subplots_adjust(hspace=0.30)
    for r, dom in enumerate(["real", "synthetic"]):
        ids = [i["image_id"] for i in items if i["domain"] == dom]
        for c, (m, l) in enumerate([(m, l) for m in METHODS for l in LAYERS]):
            mm = np.mean([src[m][f"{i}|{l}"].astype(np.float32) for i in ids], axis=0)
            im = ax[r][c].imshow(mm, cmap="jet", vmin=0, vmax=1)
            ax[r][c].set_title(f"{LAB[m]} {l}\n{dom}: mean {mm.mean():.3f}", fontsize=9)
            ax[r][c].set_xticks([]); ax[r][c].set_yticks([])
            comp[f"aggregate_map_mean|{m}|{l}|{dom}"] = float(mm.mean())
        # the excluded region, averaged
        eg = []
        for i in items:
            if i["domain"] != dom:
                continue
            if dom == "real":
                p = Path(i["path"])
                q = (ROOT / "gtFine_trainvaltest/gtFine" / p.parent.parent.name /
                     p.parent.name / (p.stem.replace("_leftImg8bit", "") + "_gtFine_labelIds.png"))
            else:
                q = ROOT / "labels" / Path(i["path"]).name
            eg.append((np.array(load_mask(q)) == 1).astype(np.float32))
        eg = np.mean(eg, axis=0)
        im2 = ax[r][4].imshow(eg, cmap="viridis", vmin=0, vmax=1)
        ax[r][4].set_title(f"ego-vehicle region\n{dom}: {eg.mean()*100:.1f}% of frame",
                           fontsize=9)
        ax[r][4].set_xticks([]); ax[r][4].set_yticks([])
        plt.colorbar(im2, ax=ax[r][4], fraction=0.046)
        comp[f"ego_area|{dom}"] = float(eg.mean())
    fig.suptitle("Phase J inputs - aggregate attribution maps (all 100 images per domain, no "
                 "selection) and the ego-vehicle region excluded in the 'bonnet excluded' "
                 "condition. Maps are per-image max-normalised, so intensity shows WHERE "
                 "attention falls, not how strong it is.", fontsize=10.5)
    plt.tight_layout(rect=[0, 0, 1, 0.90], h_pad=3.0)
    plt.savefig(FIG / "fig_phase_j_maps.png", dpi=140, bbox_inches="tight")
    plt.close()

    json.dump(comp, open(FIG / "fig_phase_j_data.json", "w"), indent=2)
    for f in ["fig_phase_j_dgs.png", "fig_phase_j_maps.png", "fig_phase_j_data.json"]:
        print(f"  saved -> {FIG/f}  ({(FIG/f).stat().st_size/1e3:.0f} kB)")


if __name__ == "__main__":
    main()
