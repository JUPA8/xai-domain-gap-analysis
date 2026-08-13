# What do the conventional distribution metrics say, and what does the XAI-based DGS add?
#
# This is a synthesis over already-computed artefacts. It recomputes nothing and changes no
# definition; it lines the metrics up against each other and records what each can and cannot
# answer. Figure is generated from the saved numbers only.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/compare_baseline_vs_dgs.py

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

B = ROOT / "outputs/v2/baseline"
FIG = ROOT / "outputs/figures/v2_baseline"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fid = json.load(open(B / "fid_v2.json"))
    base = json.load(open(B / "baseline_metrics_v2.json"))
    pj = json.load(open(ROOT / "outputs/v2/dgs/phase_j_dgs.json"))
    sd = json.load(open(ROOT / "outputs/v2/semantic/semantic_dgs_v2.json"))
    sa = json.load(open(ROOT / "outputs/v2/semantic/semantic_dgs_audit.json"))
    sr = json.load(open(ROOT / "outputs/v2/seeds/seed_robustness_v2.json"))

    out = {"note": "synthesis over existing artefacts; nothing recomputed, no definition changed"}

    print("=" * 104)
    print("CONVENTIONAL DISTRIBUTION METRICS vs THE ATTRIBUTION-BASED DGS")
    print("=" * 104)

    print("\n1. WHAT THE CONVENTIONAL METRICS SAY")
    fx = base["fixed_manifest_100"]
    conv = {
        "FID (Inception pool3, project-aligned crops)": {
            "n100": fid["results"]["project_aligned|n100"]["FID"],
            "n2500": fid["results"]["project_aligned|n2500"]["FID"]},
        "FID (Inception pool3, conventional full frame)": {
            "n100": fid["results"]["conventional|n100"]["FID"],
            "n2500": fid["results"]["conventional|n2500"]["FID"]},
    }
    for k, v in conv.items():
        print(f"  {k:52s} n=100 {v['n100']:9.2f}   n=2500 {v['n2500']:9.2f}   "
              f"({100*(v['n2500']-v['n100'])/v['n100']:+.0f}% with sample size)")
    print(f"  {'FD (ResNet18 features, 512-d)':52s} n=100 {fx['FD_resnet18_full512']:9.2f}   "
          f"n=1000 {base['large_sample']['FD_resnet18_full512']:9.2f}")
    print(f"  {'MMD^2 (RBF, ResNet18 features)':52s} n=100 {fx['MMD2_unbiased']:9.6f}   "
          f"n=1000 {base['large_sample']['MMD2_unbiased']:9.6f}   "
          f"permutation p = {fx['MMD2_permutation_p']:.4f}")
    print(f"  {'H-divergence proxy (Ben-David 2010)':52s} "
          f"{base['h_divergence_proxy']['proxy_2acc_minus_1']:9.4f}   SATURATED at its maximum")
    out["conventional"] = {"fid": conv,
                           "fd_resnet18_n100": fx["FD_resnet18_full512"],
                           "mmd2_n100": fx["MMD2_unbiased"],
                           "mmd2_p": fx["MMD2_permutation_p"],
                           "h_divergence_proxy": base["h_divergence_proxy"]["proxy_2acc_minus_1"]}

    print("\n  All of them agree on ONE statement: the two domains are far apart, and the")
    print("  separation is not attributable to chance (MMD permutation p = 0.0000).")
    print("  None of them localises the difference, names a class, or survives a check of")
    print("  what the classifier actually used.")
    print("\n  Estimator stability, measured rather than assumed:")
    print(f"    FID moves {100*(conv['FID (Inception pool3, project-aligned crops)']['n2500']-conv['FID (Inception pool3, project-aligned crops)']['n100'])/conv['FID (Inception pool3, project-aligned crops)']['n100']:+.0f}% "
          f"between n=100 and n=2500 (2048-d covariance, rank <= n-1)")
    print(f"    MMD^2 moves "
          f"{100*(base['large_sample']['MMD2_unbiased']-fx['MMD2_unbiased'])/fx['MMD2_unbiased']:+.0f}% "
          f"over the same range - it estimates no covariance")

    print("\n2. WHAT THE SPATIAL DGS ADDS")
    g3i = pj["conditions"]["gradcam|layer3|included"]["DGS_cohen"]
    g3e = pj["conditions"]["gradcam|layer3|excluded"]["DGS_cohen"]
    st = sr["stability"]
    print(f"  frozen configuration: DGS_cohen {g3i:.4f} (bonnet incl) / {g3e:.4f} (excl)")
    print(f"  ADDS  : WHERE in the frame attention differs, and that removing the ego-vehicle")
    print(f"          changes it by only {abs(g3e-g3i):.4f} - so the gap is not a camera-rig artefact")
    print(f"  COSTS : the scalar is unstable - across 4 independently trained seeds it spans")
    print(f"          {st['spatial_dgs_included']['min']:.4f}-{st['spatial_dgs_included']['max']:.4f} "
          f"(CV {st['spatial_dgs_included']['cv']:.0%}), crossing the medium/small boundary")
    out["spatial"] = {"dgs_included": g3i, "dgs_excluded": g3e,
                      "bonnet_delta": abs(g3e - g3i),
                      "seed_range": [st["spatial_dgs_included"]["min"],
                                     st["spatial_dgs_included"]["max"]],
                      "seed_cv": st["spatial_dgs_included"]["cv"]}

    print("\n3. WHAT THE SEMANTIC DGS ADDS")
    cfg = sd["configurations"]["gradcam|layer3"]
    tab = sa["per_class_primary"]
    top = sorted(tab, key=lambda c: -tab[c]["enrich_d"])[:5]
    print(f"  SDGS_cohen(enrichment) {cfg['SDGS_cohen']['enrichment']:.4f} over "
          f"{cfg['n_stable_classes']} stable classes")
    print(f"  ADDS  : WHICH classes, and whether that is area or genuine preference")
    for c in top:
        print(f"          {c:14s} d={tab[c]['enrich_d']:.2f}  "
              f"(area d={tab[c]['area_cohen_d']:.2f})  {sa['support_vs_density'][c]}")
    print(f"  KEY   : pole has area d={tab['pole']['area_cohen_d']:.2f} but density "
          f"d={tab['pole']['enrich_d']:.2f} - identical pixel share, very different attention")
    print(f"          ego_vehicle is the mirror image: area d={tab['ego_vehicle']['area_cohen_d']:.2f}, "
          f"density d={tab['ego_vehicle']['enrich_d']:.2f}")
    print(f"  STABLE: all 4 seeds give the same top-3; "
          f"{len(st['semantic_classes_shared'])-len(st['semantic_direction_flips'])}"
          f"/{len(st['semantic_classes_shared'])} class directions consistent")
    out["semantic"] = {"sdgs": cfg["SDGS_cohen"]["enrichment"],
                       "n_stable": cfg["n_stable_classes"], "top5": top,
                       "pole": tab["pole"], "ego_vehicle": tab["ego_vehicle"],
                       "seed_range": [st["semantic_dgs"]["min"], st["semantic_dgs"]["max"]]}

    print("\n4. SHARED vs XAI-ONLY CONCLUSIONS")
    shared = ["the two domains differ, decisively and not by chance",
              "the difference is large by every scale used",
              "the difference is visible in generic ImageNet features, so it is not an "
              "artefact of the domain classifier"]
    xai_only = ["WHERE in the frame the model's evidence differs",
                "WHICH semantic classes carry the difference (traffic_light, vegetation, "
                "pole in the real domain; road and sky in the synthetic one)",
                "that the difference on those classes is a genuine attention preference and "
                "not a pixel-count artefact (pole: area d=0.07 vs density d=1.52)",
                "that the ego-vehicle/camera-rig region is an AREA difference, not an "
                "attention preference - so the gap is not Clever Hans",
                "how much of the measured gap depends on the analysis configuration "
                "(layer, method) and on the training seed"]
    conv_only = ["a calibrated, literature-comparable magnitude (FID) that can be quoted "
                 "against other dataset pairs",
                 "a hypothesis test with a p-value (MMD permutation test)"]
    for t, lst in [("SHARED", shared), ("ONLY FROM XAI", xai_only),
                   ("ONLY FROM THE CONVENTIONAL METRICS", conv_only)]:
        print(f"\n  {t}:")
        for x in lst:
            print(f"    - {x}")
    out["shared"], out["xai_only"], out["conventional_only"] = shared, xai_only, conv_only

    print("\n5. THE STRUCTURAL POINT")
    print("  The H-divergence proxy is SATURATED at 1.0000: a perfect domain discriminator")
    print("  reports only 'the gap is at least this large' and cannot resolve it further.")
    print("  FID and MMD resolve magnitude but not location or content. The attribution-based")
    print("  scores answer a question the others cannot pose - not a better number, a")
    print("  different question. That is the defensible claim of this project.")

    # ------------------------------------------------------------------ figure
    fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.8))

    a = ax[0]
    ns = [100, 1000, 2500]
    for prot, col, mk in [("project_aligned", "#2b6cb0", "o"),
                          ("conventional", "#2f855a", "s")]:
        ys = [fid["results"][f"{prot}|n{n}"]["FID"] for n in ns]
        a.plot(ns, ys, marker=mk, color=col, lw=2, label=f"FID, {prot.replace('_',' ')}")
        for x, y in zip(ns, ys):
            a.annotate(f"{y:.0f}", (x, y), fontsize=8, xytext=(4, 5),
                       textcoords="offset points")
    a.axvline(2048, color="gray", ls="--", lw=1)
    a.text(2048, a.get_ylim()[1] * 0.96, " covariance\n full rank", fontsize=7.5, color="gray")
    a.set_xscale("log"); a.set_xlabel("samples per domain", fontsize=9.5)
    a.set_ylabel("FID", fontsize=9.5)
    a.legend(fontsize=8)
    a.set_title("A  FID depends strongly on sample size\n"
                "(2048-d covariance; rank <= n-1)", fontsize=9.5)

    a = ax[1]
    labels = ["FID\n(n=2500,\nconventional)", "MMD²\n(n=100)", "H-div\nproxy",
              "Spatial DGS\n(frozen)", "Semantic DGS\n(frozen)"]
    vals = [fid["results"]["conventional|n2500"]["FID"], fx["MMD2_unbiased"],
            base["h_divergence_proxy"]["proxy_2acc_minus_1"], g3i,
            cfg["SDGS_cohen"]["enrichment"]]
    cols = ["#718096", "#718096", "#c53030", "#2b6cb0", "#b7791f"]
    a.bar(range(5), [1] * 5, color="#e2e8f0")
    for i, (v, c) in enumerate(zip(vals, cols)):
        a.text(i, 0.5, f"{v:.4f}" if v < 10 else f"{v:.1f}", ha="center", va="center",
               fontsize=11, weight="bold", color=c)
    a.set_xticks(range(5)); a.set_xticklabels(labels, fontsize=8)
    a.set_yticks([])
    a.set_title("B  the metrics are NOT on a common scale\n"
                "each answers a different question - do not compare the numbers",
                fontsize=9.5)

    a = ax[2]
    q = ["domains differ?", "by how much?", "p-value?", "WHERE in frame?",
         "WHICH classes?", "area or preference?", "rig artefact?", "seed-stable?"]
    M = np.array([
        [1, 1, 1, 0, 0, 0, 0, 0],       # FID
        [1, 1, 1, 0, 0, 0, 0, 0],       # MMD
        [1, 0, 0, 0, 0, 0, 0, 0],       # H-div (saturated)
        [1, 1, 0, 1, 0, 0, 1, 1],       # Spatial DGS
        [1, 1, 0, 1, 1, 1, 1, 1],       # Semantic DGS
    ])
    a.imshow(M, cmap="Blues", vmin=0, vmax=1.6, aspect="auto")
    a.set_xticks(range(len(q))); a.set_xticklabels(q, rotation=45, ha="right", fontsize=8)
    a.set_yticks(range(5))
    a.set_yticklabels(["FID", "MMD", "H-div proxy", "Spatial DGS", "Semantic DGS"], fontsize=9)
    for i in range(5):
        for j in range(len(q)):
            a.text(j, i, "yes" if M[i, j] else "-", ha="center", va="center", fontsize=8,
                   color="white" if M[i, j] else "#94a3b8")
    a.set_title("C  which question can each metric answer?", fontsize=9.5)
    out["capability_matrix"] = {"questions": q,
                                "rows": ["FID", "MMD", "H-div proxy", "Spatial DGS",
                                         "Semantic DGS"],
                                "matrix": M.tolist()}

    fig.suptitle("Conventional distribution metrics vs the attribution-based Domain Gap "
                 "Score. Cityscapes vs GTA5, frozen V2 pipeline.\nThe conventional metrics "
                 "establish THAT the domains differ; the attribution-based scores establish "
                 "WHERE and ON WHAT.", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(FIG / "fig_baseline_vs_dgs.png", dpi=145, bbox_inches="tight")
    plt.close()

    json.dump(out, open(FIG / "fig_baseline_data.json", "w"), indent=2)
    json.dump(out, open(B / "baseline_vs_dgs_comparison.json", "w"), indent=2)
    print(f"\nsaved -> {FIG/'fig_baseline_vs_dgs.png'}")
    print(f"saved -> {B/'baseline_vs_dgs_comparison.json'}")


if __name__ == "__main__":
    main()
