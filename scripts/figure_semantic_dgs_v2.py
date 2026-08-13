# Semantic DGS figures. All values are read from the saved JSON/CSV and mirrored into
# fig_semantic_data.json. Example images are selected mechanically by a rule declared here:
#   for the class with the largest enrichment effect, the image in each domain whose
#   enrichment for that class is closest to its domain median.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/figure_semantic_dgs_v2.py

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

from preprocess_v2 import denormalize, load_image, load_mask
from xai.v2.semantic_dgs_v2 import CLASSES

S = ROOT / "outputs/v2/semantic"
FIG = ROOT / "outputs/figures/v2_semantic"
PRIMARY = "gradcam|layer3"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = json.load(open(S / "semantic_dgs_v2.json"))
    aud = json.load(open(S / "semantic_dgs_audit.json"))
    tab = aud["per_class_primary"]
    order = sorted(tab, key=lambda c: -tab[c]["enrich_d"])
    comp = {"note": "numbers behind the semantic DGS figures", "per_class": tab}

    fig, ax = plt.subplots(1, 3, figsize=(19, 6.6))

    # A: enrichment gap with CI
    a = ax[0]
    y = np.arange(len(order))[::-1]
    gaps = [tab[c]["enrich_gap"] for c in order]
    cis = [tab[c]["enrich_ci"] for c in order]
    cols = ["#2b6cb0" if g > 0 else "#c53030" for g in gaps]
    a.barh(y, gaps, color=cols, alpha=0.85)
    for i, c in enumerate(order):
        a.plot(cis[i], [y[i], y[i]], color="k", lw=1.3)
        a.text(gaps[i] + (0.02 if gaps[i] > 0 else -0.02), y[i],
               f"d={tab[c]['enrich_d']:.2f}", va="center",
               ha="left" if gaps[i] > 0 else "right", fontsize=7.5)
    a.axvline(0, color="k", lw=1)
    a.set_yticks(y); a.set_yticklabels(order, fontsize=9)
    a.set_xlabel("enrichment gap  (real - synthetic)", fontsize=9.5)
    a.set_xlim(-0.45, 1.15)
    a.set_title("A  attribution density per class, relative to the image\n"
                "blue = real gets more per pixel, red = synthetic does\n"
                "whisker = descriptive 95% bootstrap CI", fontsize=9.5)

    # B: area effect vs density effect
    a = ax[1]
    ad = np.array([tab[c]["area_cohen_d"] for c in order])
    ed = np.array([tab[c]["enrich_d"] for c in order])
    a.scatter(ad, ed, s=52, c=["#2b6cb0" if tab[c]["enrich_gap"] > 0 else "#c53030"
                               for c in order], alpha=0.85, zorder=3)
    for c, xx, yy in zip(order, ad, ed):
        a.annotate(c, (xx, yy), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
    a.axhline(0.5, color="gray", ls="--", lw=0.8)
    a.axvline(0.5, color="gray", ls="--", lw=0.8)
    a.set_xlabel("area effect size  |d| on class pixel share", fontsize=9.5)
    a.set_ylabel("density effect size  |d| on enrichment", fontsize=9.5)
    a.set_title(f"B  does the class differ in AREA or in ATTENTION PER PIXEL?\n"
                f"upper-left = genuine attribution preference; lower-right = only area\n"
                f"correlation across classes r = {aud['area_density_correlation']:+.3f}",
                fontsize=9.5)

    # C: ranking robustness
    a = ax[2]
    cfgs = ["gradcam|layer3"] + [k for k in d["configurations"] if k != PRIMARY]
    M = np.array([[d["configurations"][k]["per_class"][c]["enrichment"]["cohen_d"]
                   for k in cfgs] for c in order])
    im = a.imshow(M, cmap="magma", aspect="auto")
    a.set_xticks(range(len(cfgs)))
    a.set_xticklabels([k.replace("|", "\n") for k in cfgs], fontsize=8)
    a.set_yticks(range(len(order))); a.set_yticklabels(order, fontsize=8.5)
    for i in range(len(order)):
        for j in range(len(cfgs)):
            a.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7,
                   color="white" if M[i, j] < M.max() * 0.6 else "black")
    plt.colorbar(im, ax=a, fraction=0.04, label="|Cohen's d| on enrichment")
    a.set_title("C  the same classes under the secondary configurations\n"
                "(robustness of the ranking only; the left panels are the result)",
                fontsize=9.5)
    comp["ranking_matrix"] = {c: dict(zip(cfgs, M[i].tolist())) for i, c in enumerate(order)}

    fig.suptitle("Semantic Domain Gap Score - which classes receive different attribution in "
                 "real Cityscapes vs synthetic GTA5.\nPRIMARY configuration Grad-CAM layer3, "
                 "N = 100 + 100, V2 checkpoint 6d2e77d3. Only classes present in >= 25 images "
                 "in BOTH domains are shown.", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(FIG / "fig_semantic_dgs.png", dpi=145, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------ examples
    top = order[0]
    rows = list(csv.DictReader(open(S / "semantic_per_image.csv")))
    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    by = {e["image_id"]: e for e in man["real"] + man["synthetic"]}
    gmaps = np.load(ROOT / "outputs/v2/attributions/gradcam/cams_224_v2.npz")
    cid = [k for k, v in CLASSES.items() if v == top][0]

    picks = []
    for dom in ["real", "synthetic"]:
        cand = [(r["image_id"], float(r["enrichment"])) for r in rows
                if r["method"] == "gradcam" and r["layer"] == "layer3" and r["class"] == top
                and r["domain"] == dom and r["present"] == "1"]
        med = np.median([v for _, v in cand])
        picks.append((dom, min(cand, key=lambda t: abs(t[1] - med))))
    comp["examples"] = {dom: {"image_id": i, "enrichment": v} for dom, (i, v) in picks}

    fig, ax = plt.subplots(2, 4, figsize=(15.5, 7.4))
    for r, (dom, (iid, val)) in enumerate(picks):
        e = by[iid]
        img = denormalize(load_image(ROOT / e["path"])).permute(1, 2, 0).numpy()
        p = Path(e["path"])
        mp = (ROOT / "gtFine_trainvaltest/gtFine" / p.parent.parent.name / p.parent.name /
              (p.stem.replace("_leftImg8bit", "") + "_gtFine_labelIds.png")) \
            if dom == "real" else ROOT / "labels" / p.name
        mask = np.array(load_mask(mp))
        cam = gmaps[f"{iid}|layer3"].astype(np.float32)
        ax[r][0].imshow(img); ax[r][0].set_ylabel(f"{dom}\n{iid[:20]}", fontsize=8)
        ax[r][1].imshow(img); ax[r][1].imshow(cam, cmap="jet", alpha=0.5)
        ax[r][2].imshow(mask, cmap="tab20", interpolation="nearest")
        ov = np.zeros((*mask.shape, 4)); ov[mask == cid] = [1, 0, 0, 0.75]
        ax[r][3].imshow(img); ax[r][3].imshow(ov)
        if r == 0:
            for c, t in enumerate(["input", "Grad-CAM layer3", "semantic labelIds",
                                   f"'{top}' pixels"]):
                ax[r][c].set_title(t, fontsize=9.5)
        ax[r][3].set_xlabel(f"enrichment on {top} = {val:.2f}", fontsize=8.5)
        for c in range(4):
            ax[r][c].set_xticks([]); ax[r][c].set_yticks([])
    fig.suptitle(f"Semantic DGS - the class with the largest density effect ('{top}'). "
                 f"One image per domain, selected mechanically as the median-enrichment image "
                 f"for that class. Masks are NEAREST-resampled labelIds, pixel-aligned with "
                 f"the attribution map.", fontsize=10.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(FIG / "fig_semantic_examples.png", dpi=140, bbox_inches="tight")
    plt.close()

    json.dump(comp, open(FIG / "fig_semantic_data.json", "w"), indent=2)
    for f in ["fig_semantic_dgs.png", "fig_semantic_examples.png", "fig_semantic_data.json"]:
        print(f"  saved -> {FIG/f}  ({(FIG/f).stat().st_size/1e3:.0f} kB)")


if __name__ == "__main__":
    main()
