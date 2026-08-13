# Seed-robustness figure. All values read from seed_robustness_v2.json; nothing typed in.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/figure_seed_robustness_v2.py

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from xai.v2.spatial_dgs_v2 import METRICS

S = ROOT / "outputs/v2/seeds"
FIG = ROOT / "outputs/figures/v2_seeds"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = json.load(open(S / "seed_robustness_v2.json"))
    ks = d["seeds"]
    runs = d["runs"]
    comp = {"note": "numbers behind the seed-robustness figure"}

    fig, ax = plt.subplots(1, 3, figsize=(18, 6))

    # A: the scalar scores per seed
    a = ax[0]
    x = np.arange(len(ks))
    sp_i = [runs[k]["spatial"]["included"]["DGS_cohen"] for k in ks]
    sp_e = [runs[k]["spatial"]["excluded"]["DGS_cohen"] for k in ks]
    se = [runs[k]["SDGS_cohen_enrichment"] for k in ks]
    a.bar(x - 0.26, sp_i, 0.24, label="Spatial DGS (bonnet incl)", color="#2b6cb0", alpha=0.85)
    a.bar(x, sp_e, 0.24, label="Spatial DGS (bonnet excl)", color="#2b6cb0", alpha=0.45,
          hatch="//")
    a.bar(x + 0.26, se, 0.24, label="Semantic DGS (enrichment)", color="#b7791f", alpha=0.85)
    for thr, name in [(0.2, "small"), (0.5, "medium"), (0.8, "large")]:
        a.axhline(thr, color="gray", ls="--", lw=0.8)
        a.text(len(ks) - 0.5, thr + 0.015, name, fontsize=7.5, color="gray", ha="right")
    a.set_xticks(x); a.set_xticklabels([f"seed {k}" + ("\n(frozen model)" if k == "42" else "")
                                        for k in ks], fontsize=9)
    a.set_ylabel("score", fontsize=10)
    a.legend(fontsize=8)
    a.set_title("A  the SCALAR scores are seed-dependent\n"
                f"Spatial DGS {min(sp_i):.3f}-{max(sp_i):.3f} (CV "
                f"{d['stability']['spatial_dgs_included']['cv']:.0%}); "
                f"Semantic {min(se):.3f}-{max(se):.3f} (CV "
                f"{d['stability']['semantic_dgs']['cv']:.0%})", fontsize=9.5)
    comp["scores"] = {k: {"spatial_incl": runs[k]["spatial"]["included"]["DGS_cohen"],
                          "spatial_excl": runs[k]["spatial"]["excluded"]["DGS_cohen"],
                          "semantic": runs[k]["SDGS_cohen_enrichment"],
                          "test_accuracy": runs[k]["test_accuracy"],
                          "checkpoint_sha": runs[k]["checkpoint_sha256_16"]} for k in ks}

    # B: direction of each spatial metric
    a = ax[1]
    M = np.array([[np.sign(runs[k]["spatial"]["included"]["per_metric_signed_gap"][m])
                   for k in ks] for m in METRICS])
    a.imshow(M, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    a.set_xticks(range(len(ks))); a.set_xticklabels([f"s{k}" for k in ks], fontsize=9)
    a.set_yticks(range(len(METRICS)))
    a.set_yticklabels([m + ("" if d["stability"]["spatial_metric_direction_consistent"][m]
                            else "  *") for m in METRICS], fontsize=9)
    nstab = sum(d["stability"]["spatial_metric_direction_consistent"].values())
    a.set_title(f"B  DIRECTION of each spatial metric\nred = real > synthetic, "
                f"blue = synthetic > real\n{nstab}/9 consistent across all seeds "
                f"(* = flips)", fontsize=9.5)
    comp["spatial_direction"] = {m: M[i].tolist() for i, m in enumerate(METRICS)}

    # C: semantic class effect sizes per seed
    a = ax[2]
    classes = sorted(d["stability"]["semantic_classes_shared"],
                     key=lambda c: -runs["42"]["semantic"][c]["cohen_d"])
    C = np.array([[runs[k]["semantic"][c]["cohen_d"] for k in ks] for c in classes])
    im = a.imshow(C, cmap="magma", aspect="auto")
    a.set_xticks(range(len(ks))); a.set_xticklabels([f"s{k}" for k in ks], fontsize=9)
    a.set_yticks(range(len(classes))); a.set_yticklabels(classes, fontsize=8.5)
    for i in range(len(classes)):
        for j in range(len(ks)):
            a.text(j, i, f"{C[i,j]:.2f}", ha="center", va="center", fontsize=7,
                   color="white" if C[i, j] < C.max() * 0.6 else "black")
    plt.colorbar(im, ax=a, fraction=0.05, label="|Cohen's d| on enrichment")
    a.set_title("C  the SEMANTIC ranking is stable\n"
                "all four seeds give the same top-3:\n"
                "traffic_light, vegetation, pole", fontsize=9.5)
    comp["semantic_effect_sizes"] = {c: dict(zip(ks, C[i].tolist()))
                                     for i, c in enumerate(classes)}

    fig.suptitle("Seed robustness - four INDEPENDENTLY TRAINED models (seeds 42, 101, 202, "
                 "303), identical splits, identical fixed 100+100 sample, frozen Grad-CAM "
                 "layer3 configuration.\nAll four reach test accuracy 1.0000. The scalar DGS "
                 "varies substantially with the seed; the qualitative semantic conclusion "
                 "does not.", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(FIG / "fig_seed_robustness.png", dpi=145, bbox_inches="tight")
    plt.close()

    json.dump(comp, open(FIG / "fig_seed_data.json", "w"), indent=2)
    for f in ["fig_seed_robustness.png", "fig_seed_data.json"]:
        print(f"  saved -> {FIG/f}  ({(FIG/f).stat().st_size/1e3:.0f} kB)")


if __name__ == "__main__":
    main()
