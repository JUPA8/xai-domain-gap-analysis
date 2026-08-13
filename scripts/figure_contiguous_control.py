# Figures for the contiguous-random deletion control.
#
# Figures are SECONDARY evidence. Every number plotted is read from the stored CSVs and is
# mirrored into fig_contiguous_control_data.json, so the figure can be checked against the
# numbers without opening it.
#
# The three example images are chosen MECHANICALLY from the per-image effect
#     effect(image) = deletion AUC (class score) contiguous - scattered
# as: the image closest to the median effect, the largest effect, and the smallest effect.
# No image is chosen by eye.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/figure_contiguous_control.py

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

from preprocess_v2 import denormalize, load_image
from sanity_checks_v2 import configure_backend, fresh_model
from xai.v2.contiguous_random_v2 import contiguous_random_ranking
from xai.v2.gradcam_v2 import gradcam, upsample_norm
from xai.v2.insertion_deletion_v2 import N_STEPS, baseline_like, random_ranking, rank_pixels
from xai.v2.methods_v2 import scorecam

P1 = ROOT / "outputs/v2/validation"
CD = P1 / "control_contiguous"
FIG = ROOT / "outputs/figures/v2_control_contiguous"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
CONTIG_SEED = 30260812
PHASE_I_RANDOM_SEED = 20260812
TIE_SEED = 5
COL = {"gradcam": "#2b6cb0", "scorecam": "#2f855a",
       "random": "#9b9b9b", "contiguous_random": "#c05621"}
LAB = {"gradcam": "Grad-CAM", "scorecam": "ScoreCAM",
       "random": "scattered random", "contiguous_random": "contiguous random"}
ORDER = ["gradcam", "scorecam", "random", "contiguous_random"]


def curve_of(rows, iid, meth, col):
    sel = sorted([r for r in rows if r["image_id"] == iid and r["method"] == meth],
                 key=lambda r: int(r["step"]))
    return (np.array([float(r["fraction"]) for r in sel]),
            np.array([float(r[col]) for r in sel]))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ctrl_auc = list(csv.DictReader(open(CD / "contiguous_random_control_n50_auc.csv")))
    ctrl_cur = list(csv.DictReader(open(CD / "contiguous_random_control_n50_curves.csv")))
    p1_auc = list(csv.DictReader(open(P1 / "insdel_auc_n100.csv")))
    p1_cur = list(csv.DictReader(open(P1 / "insdel_curves_n100.csv")))
    ids = [r["image_id"] for r in ctrl_auc]
    comp = {"note": "numbers behind the contiguous-control figures", "curves": {}, "auc": {}}

    def auc_of(meth, key):
        if meth == "contiguous_random":
            d = {r["image_id"]: float(r[key]) for r in ctrl_auc}
        else:
            d = {r["image_id"]: float(r[key]) for r in p1_auc
                 if r["method"] == meth and r["domain"] == "synthetic"}
        return np.array([d[i] for i in ids])

    # ------------------------------------------------------------- figure 1: aggregate
    fig, ax = plt.subplots(2, 3, figsize=(17.5, 9.2))
    for row, (col, key, scale) in enumerate(
            [("deletion_prob", "del_auc_prob", "probability (PRIMARY)"),
             ("deletion_score", "del_auc_score", "class score (SECONDARY)")]):
        a = ax[row][0]
        for m in ORDER:
            src = ctrl_cur if m == "contiguous_random" else p1_cur
            cs = np.array([curve_of(src, i, m, col)[1] for i in ids])
            f = curve_of(src, ids[0], m, col)[0]
            a.plot(f, cs.mean(0), color=COL[m], lw=2.0, label=LAB[m])
            a.fill_between(f, cs.mean(0) - cs.std(0, ddof=1), cs.mean(0) + cs.std(0, ddof=1),
                           color=COL[m], alpha=0.13)
            comp["curves"][f"{key}|{m}"] = {"fraction": f.tolist(),
                                            "mean": cs.mean(0).tolist(),
                                            "sd": cs.std(0, ddof=1).tolist()}
        if row == 1:
            a.axhline(0, color="k", lw=0.7, ls=":")
            a.axhline(-2.734, color="#b7791f", lw=1.1, ls="--")
            a.text(0.02, -2.734, " baseline score -2.73", fontsize=7, color="#b7791f",
                   va="bottom")
        a.set_xlabel("fraction of pixels removed", fontsize=9)
        a.set_ylabel(scale, fontsize=9)
        a.set_title(f"A  mean deletion curve, GTA5 synthetic, N = 50\n"
                    f"({scale}); lower area is better", fontsize=9.5)
        a.legend(fontsize=8)

        a = ax[row][1]
        data = [auc_of(m, key) for m in ORDER]
        bp = a.boxplot(data, labels=[LAB[m].replace(" ", "\n") for m in ORDER],
                       patch_artist=True, flierprops=dict(markersize=3))
        for patch, m in zip(bp["boxes"], ORDER):
            patch.set_facecolor(COL[m]); patch.set_alpha(0.6)
        a.tick_params(axis="x", labelsize=7)
        a.set_ylabel(f"deletion AUC ({scale})", fontsize=9)
        a.set_title("B  per-image distribution\n(lower is better)", fontsize=9.5)
        for m in ORDER:
            comp["auc"][f"{key}|{m}"] = auc_of(m, key).tolist()

        a = ax[row][2]
        pairs = [("gradcam", "random"), ("gradcam", "contiguous_random"),
                 ("scorecam", "random"), ("scorecam", "contiguous_random")]
        pos, ticks = 0, []
        for m, b in pairs:
            d = auc_of(b, key) - auc_of(m, key)      # positive = method deletes better
            a.boxplot([d], positions=[pos], widths=0.55, patch_artist=True, showfliers=False,
                      boxprops=dict(facecolor=COL[m], alpha=0.6))
            a.text(pos, d.max(), f"{100*(d>0).mean():.0f}%", ha="center", va="bottom",
                   fontsize=7.5)
            ticks.append(f"{LAB[m]}\nvs {LAB[b].split()[0]}")
            comp["auc"][f"advantage|{key}|{m}_vs_{b}"] = d.tolist()
            pos += 1
        a.axhline(0, color="k", lw=1)
        a.set_xticks(range(len(ticks))); a.set_xticklabels(ticks, fontsize=6.5)
        a.set_ylabel("advantage over the baseline", fontsize=9)
        a.set_title("C  paired advantage\npositive = method deletes better; % = win rate",
                    fontsize=9.5)
    fig.suptitle(
        "Contiguous-random deletion control - GTA5 synthetic, N = 50, V2 classifier, CPU\n"
        "The only thing that differs between the two random baselines is the SPATIAL LAYOUT "
        "of the removed pixels: scattered over the whole frame, or one growing connected "
        "region. Protocol, target, baseline image, step count and AUC rule are unchanged "
        "from Phase I.", fontsize=10.5)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(FIG / "fig_contiguous_control.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------- figure 2: example images
    eff = auc_of("contiguous_random", "del_auc_score") - auc_of("random", "del_auc_score")
    sel = {"median effect": ids[int(np.argsort(np.abs(eff - np.median(eff)))[0])],
           "largest effect": ids[int(np.argmax(eff))],
           "smallest effect": ids[int(np.argmin(eff))]}
    comp["examples"] = {k: {"image_id": v, "effect_del_auc_score": float(eff[ids.index(v)])}
                        for k, v in sel.items()}
    print("  mechanically selected examples:")
    for k, v in sel.items():
        print(f"    {k:16s} {v}  effect {eff[ids.index(v)]:+.3f}")

    dev = "cpu"
    configure_backend(dev)
    model = fresh_model(dev)
    man = json.load(open(MANIFEST))
    by_id = {e["image_id"]: (j, e) for j, e in enumerate(man["synthetic"])}

    fig, ax = plt.subplots(3, 8, figsize=(24, 9.6))
    for r, (tag, iid) in enumerate(sel.items()):
        j, e = by_id[iid]
        x = load_image(ROOT / e["path"]).to(dev)
        img = denormalize(x.cpu()).permute(1, 2, 0).numpy()
        cams, _ = gradcam(model, x, label=1, layers=("layer3",))
        gc = upsample_norm(cams["layer3"])
        sc = scorecam(model, x, 1, layer_name="layer4", k=128, batch=128)
        o_scat = random_ranking(PHASE_I_RANDOM_SEED + 100 + j)
        o_cont = contiguous_random_ranking(CONTIG_SEED + 100 + j)

        ax[r][0].imshow(img); ax[r][0].set_ylabel(f"{tag}\n{iid}", fontsize=8)
        ax[r][0].set_title("original (GTA5)" if r == 0 else "", fontsize=9)
        ax[r][1].imshow(img); ax[r][1].imshow(gc, cmap="jet", alpha=0.5)
        ax[r][1].set_title("Grad-CAM (layer3)" if r == 0 else "", fontsize=9)
        ax[r][2].imshow(img); ax[r][2].imshow(sc, cmap="jet", alpha=0.5)
        ax[r][2].set_title("ScoreCAM (layer4)" if r == 0 else "", fontsize=9)

        base = baseline_like(x)
        for c, (order, name) in enumerate([(o_scat, "scattered"), (o_cont, "contiguous")]):
            for c2, frac in enumerate([0.10, 0.30]):
                k = int(frac * 224 * 224)
                xd = x.clone()
                rr, cc = order[:k] // 224, order[:k] % 224
                xd[:, rr, cc] = base[:, rr, cc]
                a = ax[r][3 + c * 2 + c2]
                a.imshow(denormalize(xd.cpu()).permute(1, 2, 0).numpy())
                if r == 0:
                    a.set_title(f"{name} random\n{frac:.0%} removed", fontsize=9)
        for c in range(7):
            ax[r][c].set_xticks([]); ax[r][c].set_yticks([])

        a = ax[r][7]
        for m in ORDER:
            src = ctrl_cur if m == "contiguous_random" else p1_cur
            f, y = curve_of(src, iid, m, "deletion_score")
            a.plot(f, y, color=COL[m], lw=1.8, label=LAB[m] if r == 0 else None)
            comp["curves"][f"example|{iid}|{m}"] = {"fraction": f.tolist(), "deletion_score": y.tolist()}
        a.axhline(0, color="k", lw=0.6, ls=":")
        a.axhline(-2.734, color="#b7791f", lw=1.0, ls="--")
        a.set_xlabel("fraction removed", fontsize=8)
        a.set_ylabel("class score", fontsize=8)
        if r == 0:
            a.legend(fontsize=7); a.set_title("deletion curves\n(lower area is better)", fontsize=9)
    fig.suptitle("Contiguous-random control - three mechanically selected GTA5 images "
                 "(median / largest / smallest scattered-to-contiguous effect on deletion AUC). "
                 "Attribution maps are shown for context only; neither random baseline uses them.",
                 fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG / "fig_contiguous_examples.png", dpi=140, bbox_inches="tight")
    plt.close()

    json.dump(comp, open(FIG / "fig_contiguous_control_data.json", "w"))
    for f_ in ["fig_contiguous_control.png", "fig_contiguous_examples.png",
               "fig_contiguous_control_data.json"]:
        print(f"  saved -> {FIG/f_}  ({(FIG/f_).stat().st_size/1e3:.0f} kB)")


if __name__ == "__main__":
    main()
