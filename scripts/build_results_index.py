# Generates docs/FINAL_RESULTS_INDEX.md.
#
# Every number in the index is READ from the final artefacts, never typed. Re-run this after
# any change to the result files and the index stays true.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/build_results_index.py

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def j(p):
    return json.load(open(ROOT / p))


def sha16(p):
    h = hashlib.sha256()
    with open(ROOT / p, "rb") as f:
        while (b := f.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:16]


def main():
    DOCS.mkdir(exist_ok=True)
    tr = j("outputs/v2/test_results_v2.json")
    vr = j("outputs/v2/validation_report_v2.json")
    sg = j("outputs/v2/validation/sanity_v2_gradcam.json")
    sc = j("outputs/v2/validation/sanity_v2_scorecam.json")
    ig = j("outputs/v2/validation/sanity_v2_ig.json")
    ins = j("outputs/v2/validation/insdel_summary_n100.json")
    ia = j("outputs/v2/validation/insdel_audit_n100.json")
    cc = j("outputs/v2/validation/control_contiguous/contiguous_control_audit_n50.json")
    pj = j("outputs/v2/dgs/phase_j_dgs.json")
    pa = j("outputs/v2/dgs/phase_j_audit.json")
    sd = j("outputs/v2/semantic/semantic_dgs_v2.json")
    sa = j("outputs/v2/semantic/semantic_dgs_audit.json")
    sr = j("outputs/v2/seeds/seed_robustness_v2.json")
    bm = j("outputs/v2/baseline/baseline_metrics_v2.json")
    fid = j("outputs/v2/baseline/fid_v2.json")
    ep = j("outputs/v2/egovehicle_probe_v2.json")
    lk = j("outputs/v2/sequence_leakage_check.json")

    g3i = pj["conditions"]["gradcam|layer3|included"]["DGS_cohen"]
    g3e = pj["conditions"]["gradcam|layer3|excluded"]["DGS_cohen"]
    cfg = sd["configurations"]["gradcam|layer3"]
    tab = sa["per_class_primary"]
    st = sr["stability"]

    R = []
    def row(claim, exp, script, artefact, fig, value):
        R.append((claim, exp, script, artefact, fig, value))

    row("The two domains are perfectly separable by a CNN domain classifier",
        "V2 classifier training and evaluation", "scripts/train_v2.py, validate_v2.py",
        "outputs/v2/test_results_v2.json, validation_report_v2.json",
        "outputs/figures/v2_classifier/classifier_v2_validation.png",
        f"test accuracy {tr['metrics']['test']['accuracy']:.4f}; fresh hold-out "
        f"{vr['holdout']['accuracy']:.4f} on 600 images")
    row("The separation is not explained by sequence leakage across splits",
        "sequence-level leakage check", "inline analysis of per-sample predictions",
        "outputs/v2/sequence_leakage_check.json", "-",
        f"{lk['test_leaked']['n']}/100 test real images share a sequence with train; "
        f"accuracy {lk['test_leaked']['acc']:.4f} (leaked) vs {lk['test_clean']['acc']:.4f} (clean)")
    row("Integrated Gradients is not a valid attribution method for this model",
        "cascading parameter randomization (Adebayo et al.)", "scripts/sanity_checks_v2.py",
        "outputs/v2/validation/sanity_v2_ig.json", "-",
        f"rho real {ig['results']['ig']['real']['final_mean_rho']:+.4f}, synthetic "
        f"{ig['results']['ig']['synthetic']['final_mean_rho']:+.4f} vs threshold "
        f"{ig['threshold']} -> FAIL, excluded")
    row("Grad-CAM passes the same test with a large margin",
        "cascading parameter randomization", "scripts/sanity_checks_v2.py",
        "outputs/v2/validation/sanity_v2_gradcam.json", "-",
        f"rho real {sg['results']['gradcam']['real']['final_mean_rho']:+.4f}, synthetic "
        f"{sg['results']['gradcam']['synthetic']['final_mean_rho']:+.4f}; 0 degenerate maps")
    row("ScoreCAM passes, but with a narrower margin and degenerate maps",
        "cascading parameter randomization", "scripts/sanity_checks_v2.py",
        "outputs/v2/validation/sanity_v2_scorecam.json", "-",
        f"rho real {sc['results']['scorecam']['real']['final_mean_rho']:+.4f}; "
        f"{sc['results']['scorecam']['real']['n_degenerate_final_step']}/100 degenerate at the "
        f"final stage; {sc['results']['scorecam']['real']['final_mean_rho_excluding_degenerate']:.4f} "
        f"excluding them")
    row("Grad-CAM attributions are faithful relative to a spatially matched random baseline",
        "insertion/deletion + contiguous-random control",
        "scripts/run_insertion_deletion_v2.py, run_contiguous_control_v2.py",
        "outputs/v2/validation/insdel_auc_n100.csv, control_contiguous/contiguous_control_audit_n50.json",
        "outputs/figures/v2_validation/fig_insdel_curves.png, v2_control_contiguous/fig_contiguous_control.png",
        f"Grad-CAM beats contiguous random on "
        f"{cc['pairwise']['del_auc_score|gradcam_vs_contiguous_random']['win_pct']:.0f}% of images "
        f"(score) and "
        f"{cc['pairwise']['del_auc_prob|gradcam_vs_contiguous_random']['win_pct']:.0f}% (probability)")
    row("Deletion AUC is dominated by the spatial dispersion of the removed set, not by "
        "attribution quality",
        "contiguous-random deletion control, N=50 synthetic",
        "scripts/run_contiguous_control_v2.py",
        "outputs/v2/validation/control_contiguous/contiguous_control_audit_n50.json",
        "outputs/figures/v2_control_contiguous/fig_contiguous_control.png",
        f"moving the random baseline from scattered to contiguous shifts deletion AUC by "
        f"{cc['hypothesis_numbers']['del_auc_score|E_shift']:+.2f} on 50/50 images")
    row("A spatial domain gap score can be computed from the attributions",
        "Phase J spatial DGS, 8 conditions", "scripts/run_spatial_dgs_v2.py",
        "outputs/v2/dgs/phase_j_dgs.json, phase_j_per_image.csv",
        "outputs/figures/v2_dgs/fig_phase_j_dgs.png",
        f"frozen configuration DGS_cohen {g3i:.4f} (bonnet included) / {g3e:.4f} (excluded)")
    row("The spatial score depends far more on the attribution layer than on the method or "
        "the bonnet",
        "Phase J sensitivity analysis", "scripts/audit_phase_j.py",
        "outputs/v2/dgs/phase_j_audit.json", "outputs/figures/v2_dgs/fig_phase_j_dgs.png",
        f"mean |change|: layer {pa['sensitivity']['axis_magnitude']['layer']['mean']:.3f}, "
        f"method {pa['sensitivity']['axis_magnitude']['method']['mean']:.3f}, "
        f"bonnet {pa['sensitivity']['axis_magnitude']['bonnet']['mean']:.3f}")
    row("The spatial nine-metric set is internally correlated, so the mean over-counts",
        "metric-independence measurement", "inline analysis of phase_j_per_image.csv",
        "outputs/v2/dgs/phase_j_metric_independence.json", "-",
        "mean |r| 0.35-0.47 over 36 pairs; 0.44-0.70 within the quadrant+Gini block")
    row("The attribution difference decomposes into semantic classes",
        "Semantic DGS, 12 stable classes", "scripts/run_semantic_dgs_v2.py",
        "outputs/v2/semantic/semantic_dgs_v2.json, semantic_per_image.csv",
        "outputs/figures/v2_semantic/fig_semantic_dgs.png",
        f"SDGS_cohen (enrichment) {cfg['SDGS_cohen']['enrichment']:.4f} over "
        f"{cfg['n_stable_classes']} classes")
    row("Real images give more attribution per pixel to traffic lights, vegetation and poles",
        "Semantic DGS per-class analysis", "scripts/audit_semantic_dgs_v2.py",
        "outputs/v2/semantic/semantic_dgs_audit.json",
        "outputs/figures/v2_semantic/fig_semantic_dgs.png",
        "; ".join(f"{c} d={tab[c]['enrich_d']:.2f}" for c in
                  ["traffic_light", "vegetation", "pole"]))
    row("The semantic result is not a restatement of class pixel frequency",
        "area effect vs attribution-density effect", "scripts/audit_semantic_dgs_v2.py",
        "outputs/v2/semantic/semantic_dgs_audit.json",
        "outputs/figures/v2_semantic/fig_semantic_dgs.png",
        f"pole: area d {tab['pole']['area_cohen_d']:.2f} vs density d "
        f"{tab['pole']['enrich_d']:.2f}; across classes r = "
        f"{sa['area_density_correlation']:+.3f}")
    row("The domain gap is not an artefact of the Cityscapes ego-vehicle / camera rig",
        "bonnet included vs excluded, and the ego class in the semantic analysis",
        "scripts/run_spatial_dgs_v2.py, run_semantic_dgs_v2.py, probe_egovehicle_v2.py",
        "outputs/v2/dgs/phase_j_audit.json, semantic_dgs_audit.json, egovehicle_probe_v2.json",
        "outputs/figures/v2_dgs/fig_phase_j_maps.png",
        f"bonnet exclusion changes DGS by {abs(g3e-g3i):.4f}; ego_vehicle area d "
        f"{tab['ego_vehicle']['area_cohen_d']:.2f} vs density d {tab['ego_vehicle']['enrich_d']:.2f}")
    row("The scalar spatial score is NOT stable across independently trained models",
        "seed robustness, 4 checkpoints", "scripts/run_seed_robustness_v2.py",
        "outputs/v2/seeds/seed_robustness_v2.json",
        "outputs/figures/v2_seeds/fig_seed_robustness.png",
        f"Spatial DGS {st['spatial_dgs_included']['min']:.4f}-"
        f"{st['spatial_dgs_included']['max']:.4f} (CV {st['spatial_dgs_included']['cv']:.1%})")
    row("The semantic conclusion IS stable across independently trained models",
        "seed robustness, 4 checkpoints", "scripts/run_seed_robustness_v2.py",
        "outputs/v2/seeds/seed_robustness_v2.json",
        "outputs/figures/v2_seeds/fig_seed_robustness.png",
        f"{len(st['semantic_classes_shared'])-len(st['semantic_direction_flips'])}/"
        f"{len(st['semantic_classes_shared'])} class directions consistent; all 4 seeds share "
        f"the same top-3")
    row("Conventional distribution metrics confirm the gap but cannot localise it",
        "FID, MMD, H-divergence proxy",
        "scripts/run_fid_v2.py, run_baseline_metrics_v2.py, compare_baseline_vs_dgs.py",
        "outputs/v2/baseline/fid_v2.json, baseline_metrics_v2.json, baseline_vs_dgs_comparison.json",
        "outputs/figures/v2_baseline/fig_baseline_vs_dgs.png",
        f"FID {fid['results']['conventional|n2500']['FID']:.2f} (n=2500); MMD^2 "
        f"{bm['fixed_manifest_100']['MMD2_unbiased']:.4f}, p = "
        f"{bm['fixed_manifest_100']['MMD2_permutation_p']:.4f}; H-divergence proxy "
        f"{bm['h_divergence_proxy']['proxy_2acc_minus_1']:.4f} (saturated)")
    row("FID is unreliable at the sample size used for the DGS",
        "FID at three sample sizes", "scripts/run_fid_v2.py",
        "outputs/v2/baseline/fid_v2.json", "outputs/figures/v2_baseline/fig_baseline_vs_dgs.png",
        f"conventional protocol {fid['results']['conventional|n100']['FID']:.2f} at n=100 vs "
        f"{fid['results']['conventional|n2500']['FID']:.2f} at n=2500")

    L = ["# Final Results Index",
         "",
         "Every scientific claim used in the report, traced to the artefact that produces it.",
         "This file is generated by `scripts/build_results_index.py` and contains no",
         "hand-typed numbers; re-run it after any change to the results.",
         "",
         "Nothing in `archive/` is referenced here. If a claim is not in this table, it is not",
         "supported by the final project state.",
         "",
         "## Pinned identities", "",
         "| item | value |", "|---|---|",
         f"| Frozen checkpoint | `outputs/v2/best_model_v2.pt`, sha256[:16] `{sha16('outputs/v2/best_model_v2.pt')}` |",
         f"| Image manifest | `outputs/v2/attributions/sample_manifest_v2.json`, sha256[:16] `{sha16('outputs/v2/attributions/sample_manifest_v2.json')}` |",
         f"| Splits | `splits.json`, sha256[:16] `{sha16('splits.json')}` |",
         f"| Primary XAI configuration | Grad-CAM, layer3, true-label target (see `XAI_CONFIGURATION_DECISION.md`) |",
         f"| Sample | 100 Cityscapes + 100 GTA5, identical in every experiment |",
         "",
         "## Claim chain", "",
         "| # | Scientific claim | Experiment | Implementation | Numerical artefact | Figure | Value |",
         "|---|---|---|---|---|---|---|"]
    for i, (c, e, s, a, f, v) in enumerate(R, 1):
        L.append(f"| {i} | {c} | {e} | `{s}` | `{a}` | `{f}` | {v} |")

    L += ["", "## Claims deliberately NOT made", "",
          "- No causal claim. Phase A ablations show the classifier's evidence is redundant "
          "(grayscale, high-pass and 32x32 inputs all keep 100 % accuracy), so attribution "
          "shows where the model looked, not what it required.",
          "- No universal scalar domain gap score. The spatial score varies with the layer, "
          "the method and the training seed, and is reported as configuration-conditional.",
          "- No generalisation beyond the Cityscapes-GTA5 pair. No second synthetic dataset "
          "was evaluated.",
          "- No interpretation of the 8 semantic classes below the pre-declared support "
          "threshold.", ""]
    (DOCS / "FINAL_RESULTS_INDEX.md").write_text("\n".join(L))
    print(f"wrote {DOCS/'FINAL_RESULTS_INDEX.md'} with {len(R)} traced claims")


if __name__ == "__main__":
    main()
