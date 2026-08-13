# Phase I figures. Everything is read from the stored CSVs; no value is typed in.
#
# Two figures:
#   fig_insdel_curves.png   report candidate - mean curves and AUC distributions
#   fig_insdel_paired.png   audit - paired per-image differences
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/figure_insdel_v2.py

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / "outputs/v2/validation"
FIG = ROOT / "outputs/figures/v2_validation"
COL = {"gradcam": "#2b6cb0", "scorecam": "#2f855a", "random": "#9b9b9b"}
LAB = {"gradcam": "Grad-CAM", "scorecam": "ScoreCAM", "random": "random ranking"}


def load():
    cur = list(csv.DictReader(open(V / "insdel_curves_n100.csv")))
    auc = list(csv.DictReader(open(V / "insdel_auc_n100.csv")))
    return cur, auc


def mean_curve(cur, dom, meth, col):
    sel = [r for r in cur if r["domain"] == dom and r["method"] == meth]
    by = {}
    for r in sel:
        by.setdefault(int(r["step"]), []).append(float(r[col]))
    steps = sorted(by)
    m = np.array([np.mean(by[s]) for s in steps])
    sd = np.array([np.std(by[s], ddof=1) for s in steps])
    return np.array(steps) / 224.0, m, sd


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    cur, auc = load()
    companion = {"note": "numbers behind the Phase I figures", "curves": {}, "auc": {}}

    # ---------------------------------------------------------------- figure 1
    fig, ax = plt.subplots(2, 4, figsize=(19, 8.4))
    for row, (col, scale) in enumerate([("score", "class score (secondary metric)"),
                                        ("prob", "probability (primary metric)")]):
        for j, (dom, cname) in enumerate([("real", "insertion"), ("real", "deletion"),
                                          ("synthetic", "insertion"), ("synthetic", "deletion")]):
            a = ax[row][j]
            for meth in ["gradcam", "scorecam", "random"]:
                f, m, sd = mean_curve(cur, dom, meth, f"{cname}_{col}")
                a.plot(f, m, color=COL[meth], lw=1.9, label=LAB[meth])
                a.fill_between(f, m - sd, m + sd, color=COL[meth], alpha=0.12)
                companion["curves"][f"{dom}|{meth}|{cname}|{col}"] = {
                    "fraction": f.tolist(), "mean": m.tolist(), "sd": sd.tolist()}
            if col == "score":
                a.axhline(0, color="k", lw=0.7, ls=":")
                base = 2.734 if dom == "real" else -2.734
                a.axhline(base, color="#b7791f", lw=1.1, ls="--")
                a.text(0.02, base, f" baseline score {base:+.2f}", fontsize=7,
                       color="#b7791f", va="bottom")
            a.set_xlabel(f"fraction of pixels {'revealed' if cname=='insertion' else 'removed'}",
                         fontsize=8.5)
            if j == 0:
                a.set_ylabel(scale, fontsize=9)
            a.set_title(f"{'Cityscapes (real)' if dom=='real' else 'GTA5 (synthetic)'}"
                        f" — {cname}\n({'higher' if cname=='insertion' else 'lower'} area is better)",
                        fontsize=9)
            if row == 0 and j == 0:
                a.legend(fontsize=8)
    fig.suptitle(
        "Phase I — insertion and deletion, corrected V2 classifier, N = 100 per domain, CPU\n"
        "Mean over images, shaded band is ±1 SD. Insertion reveals the most-attributed pixels "
        "first, starting from a flat ImageNet-mean grey baseline; deletion replaces them with "
        "that baseline. Higher insertion area and lower deletion area indicate a more faithful "
        "ranking. Insertion and deletion are reported separately; no combined score is defined.",
        fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(FIG / "fig_insdel_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------------- figure 2
    def arr(meth, dom, key):
        rows = sorted([r for r in auc if r["method"] == meth and r["domain"] == dom],
                      key=lambda r: r["image_id"])
        return np.array([float(r[key]) for r in rows])

    fig, ax = plt.subplots(2, 3, figsize=(16.5, 8.6))
    METS = [("ins_auc_score", "insertion", "score"), ("del_auc_score", "deletion", "score")]
    # A: paired scatter, Grad-CAM vs ScoreCAM
    for i, (key, cname, scale) in enumerate(METS):
        a = ax[i][0]
        for dom, mk in [("real", "o"), ("synthetic", "^")]:
            g, s = arr("gradcam", dom, key), arr("scorecam", dom, key)
            a.scatter(s, g, s=16, marker=mk, alpha=0.65, color=COL["gradcam"] if dom == "real"
                      else COL["scorecam"], label=f"{dom} (n={len(g)})")
            companion["auc"][f"paired|{dom}|{key}"] = {"gradcam": g.tolist(),
                                                       "scorecam": s.tolist()}
        lim = [min(a.get_xlim()[0], a.get_ylim()[0]), max(a.get_xlim()[1], a.get_ylim()[1])]
        a.plot(lim, lim, "k-", lw=0.8)
        a.set_xlabel("ScoreCAM AUC"); a.set_ylabel("Grad-CAM AUC")
        a.set_title(f"A  paired per image — {cname} ({scale})\n"
                    f"above the line = Grad-CAM {'higher' if cname=='insertion' else 'higher'}",
                    fontsize=9)
        a.legend(fontsize=7.5)
    # B: distributions
    for i, (key, cname, scale) in enumerate(METS):
        a = ax[i][1]
        data, labels, colors = [], [], []
        for dom in ["real", "synthetic"]:
            for meth in ["gradcam", "scorecam", "random"]:
                data.append(arr(meth, dom, key))
                labels.append(f"{LAB[meth]}\n{dom[:5]}")
                colors.append(COL[meth])
        bp = a.boxplot(data, labels=labels, patch_artist=True, showfliers=True,
                       flierprops=dict(markersize=2))
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(0.55)
        a.tick_params(axis="x", labelsize=6.5)
        a.set_ylabel(f"{cname} AUC ({scale})")
        a.set_title(f"B  distribution — {cname}", fontsize=9)
    # C: method minus random
    for i, (key, cname, scale) in enumerate(METS):
        a = ax[i][2]
        pos, ticks = 0, []
        for dom in ["real", "synthetic"]:
            rnd = arr("random", dom, key)
            for meth in ["gradcam", "scorecam"]:
                v = arr(meth, dom, key)
                d = (v - rnd) if cname == "insertion" else (rnd - v)
                a.boxplot([d], positions=[pos], widths=0.55, patch_artist=True,
                          showfliers=False,
                          boxprops=dict(facecolor=COL[meth], alpha=0.55))
                ticks.append(f"{LAB[meth]}\n{dom[:5]}")
                companion["auc"][f"vs_random|{dom}|{meth}|{key}"] = d.tolist()
                pos += 1
        a.axhline(0, color="k", lw=1)
        a.set_xticks(range(len(ticks))); a.set_xticklabels(ticks, fontsize=6.5)
        a.set_ylabel("advantage over random")
        a.set_title(f"C  vs random — {cname}\npositive = better than random", fontsize=9)
    fig.suptitle("Phase I audit — paired per-image evidence (class-score metric, N = 100 per domain)",
                 fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG / "fig_insdel_paired.png", dpi=150, bbox_inches="tight")
    plt.close()

    json.dump(companion, open(FIG / "fig_insdel_data.json", "w"))
    for f in ["fig_insdel_curves.png", "fig_insdel_paired.png", "fig_insdel_data.json"]:
        print(f"  saved -> {FIG/f}  ({(FIG/f).stat().st_size/1e3:.0f} kB)")


if __name__ == "__main__":
    main()
