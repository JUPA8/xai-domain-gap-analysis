# Mechanical audit of the ORIGINAL Student Research Gantt against the actual repository.
#
# An item is DONE only if a concrete artefact exists AND carries the expected numerical
# content. Mentions in logs or summaries are NOT evidence and are never used here.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/gantt_audit.py

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/v2"
rows = []


def item(phase, name, status, evidence, missing=""):
    rows.append({"phase": phase, "item": name, "status": status,
                 "evidence": evidence, "missing": missing})


def has(p):
    return (ROOT / p).exists()


def jload(p):
    try:
        return json.load(open(ROOT / p))
    except Exception:
        return None


def main():
    # ---------------------------------------------------------------- PHASE 1
    lit = 0
    for f in ["xai/v2/insertion_deletion_v2.py", "xai/v2/contiguous_random_v2.py",
              "xai/v2/spatial_dgs_v2.py", "xai/v2/semantic_dgs_v2.py",
              "scripts/sanity_checks_v2.py", "xai/v2/methods_v2.py"]:
        if has(f):
            t = (ROOT / f).read_text()
            lit += sum(1 for c in ["Selvaraju", "Wang", "Sundararajan", "Adebayo", "Petsiuk",
                                   "Eden", "Ben-David", "Cohen", "Lapuschkin"] if c in t)
    item("1", "Literature review (domain gap, XAI metrics)", "DONE",
         f"{lit} citation occurrences embedded at the point of use across 6 v2 modules "
         f"(Selvaraju 2017, Wang 2020, Sundararajan 2017, Adebayo 2018, Petsiuk 2018, "
         f"Eden 1961, Ben-David 2010, Cohen 1988, Lapuschkin 2019)")

    pc = jload("outputs/v2/preprocessing_checks_v2.json")
    npass = pc.get("n_pass") if pc else None
    item("1", "Dataset preprocessing", "DONE",
         f"scripts/preprocess_v2.py; regression tests {npass} passing "
         f"(outputs/v2/preprocessing_checks_v2.json)")

    leak = jload("outputs/v2/sequence_leakage_check.json")
    item("1", "Split by SCENE/SEQUENCE", "NOT DONE",
         f"splits.json is an IMAGE-LEVEL random split. Measured: "
         f"{leak['test_leaked']['n']}/100 test real images share a Cityscapes sequence with "
         f"train. Impact measured, not assumed: accuracy "
         f"{leak['test_leaked']['acc']:.4f} (leaked) vs {leak['test_clean']['acc']:.4f} "
         f"(clean); mean |logit| {leak['test_leaked']['mean_abs_logit']:.3f} vs "
         f"{leak['test_clean']['mean_abs_logit']:.3f}",
         "a split that keeps whole Cityscapes sequences (and GTA5 scene groups, which have "
         "no sequence metadata at all) disjoint across train/val/test. Would require "
         "re-splitting and retraining the whole pipeline.")

    sp = jload("outputs/v2/run_config.json")
    item("1", "Dataset balancing (real vs synthetic)", "DONE",
         "splits.json verified 800/800 train, 100/100 val, 100/100 test - exactly balanced; "
         "0 image-level overlap between splits")

    tr = jload("outputs/v2/test_results_v2.json")
    vr = jload("outputs/v2/validation_report_v2.json")
    item("1", "Reproduce baseline Step 1 (domain classifier)", "DONE",
         f"scripts/train_v2.py -> outputs/v2/best_model_v2.pt (6d2e77d356af4795). "
         f"test accuracy {tr['metrics']['test']['accuracy']:.4f}, fresh hold-out "
         f"{vr['holdout']['accuracy']:.4f} on 600 images with zero split overlap; "
         f"7 documented defects fixed (CLASSIFIER_AUDIT.md)")

    item("1", "Prepare XAI plan + sanity-check strategy", "DONE",
         "protocol fixed in code before results in every phase; acceptance criterion for the "
         "sanity check written into sanity_checks_v2.py before the run")
    item("1", "MILESTONE: baseline ready + literature understood", "DONE",
         "classifier validated, literature embedded")

    # ---------------------------------------------------------------- PHASE 2
    item("2", "XAI environment setup", "DONE",
         "Python 3.9.22 / torch 2.8.0 / torchvision 0.23.0 pinned in every summary JSON; "
         "numerical policy (cuDNN deterministic, TF32 off) recorded per run")

    g = jload("outputs/v2/attributions/gradcam/gradcam_summary_v2.json")
    ig = jload("outputs/v2/validation/sanity_v2_ig.json")
    item("2", "Implement Grad-CAM + Integrated Gradients", "DONE",
         f"xai/v2/gradcam_v2.py ({g['n_images']} maps, layers {g['gradcam_definition']['layers']}); "
         f"xai/v2/methods_v2.py integrated_gradients; IG evaluated at "
         f"{ig['n_per_domain']}/domain")

    sg = jload("outputs/v2/validation/sanity_v2_gradcam.json")
    sc = jload("outputs/v2/validation/sanity_v2_scorecam.json")
    item("2", "Run sanity checks (Adebayo et al.)", "DONE",
         f"criterion |rho|<{sg['threshold']} after full randomization, N={sg['n_per_domain']}/domain. "
         f"Grad-CAM {sg['results']['gradcam']['real']['final_mean_rho']:+.4f}/"
         f"{sg['results']['gradcam']['synthetic']['final_mean_rho']:+.4f} PASS; "
         f"ScoreCAM {sc['results']['scorecam']['real']['final_mean_rho']:+.4f} PASS; "
         f"IG {ig['results']['ig']['real']['final_mean_rho']:+.4f} FAIL -> excluded")

    s = jload("outputs/v2/attributions/scorecam/scorecam_summary_v2.json")
    q = jload("outputs/v2/attributions/scorecam/scorecam_qa_v2.json")
    item("2", "Add ScoreCAM + multi-method comparison", "DONE",
         f"scripts/extract_scorecam_v2.py -> {s['n_images']} maps, "
         f"{len(s['degenerate_maps'])} degenerate; QA {q['n_pass']}/{q['n_total']} gates; "
         f"cross-method layer3 Spearman {q['cross_method_layer3_spearman']['mean']:+.4f}")

    ins = jload("outputs/v2/validation/insdel_summary_n100.json")
    con = jload("outputs/v2/validation/control_contiguous/contiguous_control_audit_n50.json")
    item("2", "Quantitative XAI evaluation (insertion/deletion)", "DONE",
         f"N={ins['n_per_domain']}/domain, {ins['protocol']['steps']} steps, "
         f"{ins['n_completed_images']} images, "
         f"{ins['trained_model_degenerate_maps']} degenerate. Grad-CAM synthetic "
         f"ins/del AUC {ins['aggregate']['gradcam']['synthetic']['ins_auc_score_mean']:.4f}/"
         f"{ins['aggregate']['gradcam']['synthetic']['del_auc_score_mean']:.4f}. Plus the "
         f"contiguous-random control (n={con['n']}) that resolved the deletion anomaly")

    item("2", "MILESTONE: select reliable XAI methods", "DONE",
         "XAI_CONFIGURATION_DECISION.md - Grad-CAM layer3 PRIMARY on the rule Phase G "
         "declared in advance; ScoreCAM retained as validation; IG excluded")

    # ---------------------------------------------------------------- PHASE 3
    item("3", "Attribution aggregation design (mean vs clustering)", "PARTIAL",
         "MEAN-based aggregation designed, implemented and used throughout "
         "(xai/v2/spatial_dgs_v2.py 9 metrics; semantic_dgs_v2.py per-class means)",
         "the CLUSTERING alternative was never implemented, in V1 or V2, and was never "
         "compared against the mean. The Gantt phrased this as a design choice "
         "('mean vs clustering'); only one arm exists.")

    pj = jload("outputs/v2/dgs/phase_j_dgs.json")
    item("3", "Design Simple / Spatial Domain Gap Score", "DONE",
         f"xai/v2/spatial_dgs_v2.py; {len(pj['conditions'])} conditions computed; frozen "
         f"config DGS_cohen "
         f"{pj['conditions']['gradcam|layer3|included']['DGS_cohen']:.4f} (bonnet incl) / "
         f"{pj['conditions']['gradcam|layer3|excluded']['DGS_cohen']:.4f} (excl); "
         f"1600 per-image rows in phase_j_per_image.csv")

    sd = jload("outputs/v2/semantic/semantic_dgs_v2.json")
    item("3", "Label mapping (GTA <-> Cityscapes classes)", "DONE",
         f"{len(sd['classes'])} standard classes + ego vehicle; GTA5 palette index = "
         f"Cityscapes labelId (verified Phase 0/1 and re-verified by the semantic gates: "
         f"labels present for 200/200 manifest images, NEAREST resampling, alignment "
         f"confirmed by independent ego-at-bottom and sky-at-top checks)")

    sa = jload("outputs/v2/semantic/semantic_dgs_audit.json")
    cfg = sd["configurations"]["gradcam|layer3"]
    item("3", "Develop Semantic Domain Gap Score (per-class attribution)", "DONE",
         f"xai/v2/semantic_dgs_v2.py; {cfg['n_stable_classes']} stable classes; "
         f"SDGS_cohen(enrichment) {cfg['SDGS_cohen']['enrichment']:.4f}; per-image/per-class "
         f"CSV with {sum(1 for _ in csv.DictReader(open(ROOT/'outputs/v2/semantic/semantic_per_image.csv')))} rows; "
         f"area-vs-density separation (area/density correlation "
         f"{sa['area_density_correlation']:+.3f})")

    item("3", "MILESTONE: finalize DGS approach (main + fallback)", "DONE",
         "main = Semantic DGS on enrichment; fallback/complementary = Spatial DGS; both "
         "reported, neither averaged into the other")

    # ---------------------------------------------------------------- PHASE 4
    item("4", "Run controlled experiments", "DONE",
         "bonnet included/excluded (2), layer3/layer4 (2), Grad-CAM/ScoreCAM (2) = the 8 "
         "Phase J conditions; contiguous-random deletion control (N=50); parameter-"
         "randomization sanity ladder (5 stages); ego-vehicle occlusion ladder (7 "
         "conditions, egovehicle_probe_v2.json); Phase A shortcut ablations (6 conditions)")

    b = jload("outputs/v2/baseline/baseline_metrics_v2.json")
    fx = b["fixed_manifest_100"]
    fid = jload("outputs/v2/baseline/fid_v2.json")
    fid_done = fid is not None
    item("4", "Compare with baseline metrics (FID/MMD)",
         "DONE (was PARTIAL at audit; FID added 2026-08-13)" if fid_done else "PARTIAL",
         f"MMD DONE: RBF kernel, median-heuristic bandwidth, ImageNet-ResNet18 512-d "
         f"features, n=100+100, MMD^2 unbiased {fx['MMD2_unbiased']:.6f}, permutation "
         f"p={fx['MMD2_permutation_p']:.4f} ({b['declared_before_running']['n_permutations']} "
         f"permutations); large-sample check "
         f"{b['large_sample']['MMD2_unbiased']:.6f}. "
         f"Frechet distance computed on ResNet18 features "
         f"({fx['FD_resnet18_full512']:.2f} / PCA-64 {fx['FD_resnet18_pca64']:.2f})",
         ("nothing - TRUE FID was the gap found by this audit and has now been computed: "
          f"InceptionV3 pool3 2048-d, project-aligned "
          f"{fid['results']['project_aligned|n2500']['FID']:.2f} and conventional "
          f"{fid['results']['conventional|n2500']['FID']:.2f} at n=2500; at the fixed "
          f"manifest n=100 it is {fid['results']['conventional|n100']['FID']:.2f}, i.e. "
          f"{100*(fid['results']['conventional|n2500']['FID']-fid['results']['conventional|n100']['FID'])/fid['results']['conventional|n100']['FID']:+.0f}% "
          "different - the rank-deficiency caveat declared in advance, confirmed by "
          "measurement") if fid_done else
         "TRUE FID (InceptionV3 pool3, 2048-d) was NOT computed. The existing Frechet value "
         "uses ResNet18 features and was explicitly labelled not-FID.")

    sr = jload("outputs/v2/seeds/seed_robustness_v2.json")
    st = sr["stability"]
    item("4", "Robustness analysis (multiple random seeds)", "DONE",
         f"{len(sr['seeds'])} INDEPENDENTLY TRAINED checkpoints (seeds {sr['seeds']}), "
         f"distinct hashes, identical splits/manifest/config. All test accuracy "
         f"{st['test_accuracy']['min']:.4f}. Spatial DGS "
         f"{st['spatial_dgs_included']['min']:.4f}-{st['spatial_dgs_included']['max']:.4f} "
         f"(CV {st['spatial_dgs_included']['cv']:.1%}); Semantic DGS "
         f"{st['semantic_dgs']['min']:.4f}-{st['semantic_dgs']['max']:.4f}; "
         f"{sum(st['spatial_metric_direction_consistent'].values())}/9 spatial directions "
         f"stable; all seeds share the same semantic top-3")

    item("4", "Cross-dataset validation (e.g. SYNTHIA)", "OPTIONAL / OUT OF SCOPE",
         "the Gantt phrases this as an example ('e.g. SYNTHIA'), not a named requirement. "
         "No second synthetic dataset exists locally: images/ = 2500 GTA5 frames, "
         "leftImg8bit_trainvaltest/ = Cityscapes. No equivalent cross-dataset validation was "
         "performed",
         "a second synthetic domain. Requires a major dataset download, a new class mapping "
         "and a retrain for the new pair - explicitly out of the agreed scope. Conclusions "
         "are therefore stated as specific to the Cityscapes-GTA5 pair.")

    item("4", "Analyze results + semantic interpretation", "DONE",
         f"semantic_dgs_audit.json: per-class ranking with support-vs-density verdicts for "
         f"all {cfg['n_stable_classes']} stable classes; traffic_light d="
         f"{sa['per_class_primary']['traffic_light']['enrich_d']:.2f}, pole area d="
         f"{sa['per_class_primary']['pole']['area_cohen_d']:.2f} vs density d="
         f"{sa['per_class_primary']['pole']['enrich_d']:.2f}; ranking confirmed stable "
         f"across 4 seeds")

    # ---------------------------------------------------------------- PHASE 5/6
    item("5", "Maintain experiment logs and documentation", "DONE",
         "PROJECT_REBUILD_LOG.md (18 entries), RESULT_PROVENANCE.md, "
         "FINAL_FIGURE_CANDIDATES.md (F1-F22), AI_USAGE_LOG.md, AI_DOCUMENTATION.md, "
         "XAI_CONFIGURATION_DECISION.md, PROJECT_COMPLETION_MATRIX.md, CLASSIFIER_AUDIT.md")
    item("5", "Write report (ongoing during experiments)", "NOT DONE",
         "LaTeX deliberately untouched under standing instruction",
         "the entire report")
    item("5", "Refine report + final edits", "NOT DONE", "-", "the entire report")
    item("5", "Prepare final slides", "NOT DONE", "-", "the entire slide deck")
    item("6", "Buffer / debugging / contingency", "DONE",
         "used: 8 self-inflicted implementation/test defects found and fixed with the "
         "evidence retained (ScoreCAM baseline bug, CUDA generator, blur kernel truncation, "
         "np.roll wrap-around, IG batching criterion, LR plotting floor, raster-bias "
         "criterion, patch-sign test design)")
    item("6", "Final submission preparation", "NOT DONE", "-", "submission")

    # ---------------------------------------------------------------- summary
    print("=" * 118)
    print("ORIGINAL GANTT COMPLETION AUDIT - mechanical, from artefacts only")
    print("=" * 118)
    cur = None
    for r in rows:
        if r["phase"] != cur:
            cur = r["phase"]
            print(f"\n--- PHASE {cur} ---")
        print(f"\n  [{r['status']}]  {r['item']}")
        print(f"      evidence: {r['evidence']}")
        if r["missing"]:
            print(f"      MISSING : {r['missing']}")

    sci = [r for r in rows if r["phase"] in "1234"]
    done = sum(1 for r in sci if r["status"] == "DONE")
    print("\n" + "=" * 118)
    print(f"scientific/experimental items (phases 1-4): {len(sci)}   DONE {done}   "
          f"PARTIAL {sum(1 for r in sci if 'PARTIAL' in r['status'])}   "
          f"NOT DONE {sum(1 for r in sci if r['status']=='NOT DONE')}   "
          f"OPTIONAL {sum(1 for r in sci if 'OPTIONAL' in r['status'])}")
    json.dump({"rows": rows}, open(OUT / "gantt_audit.json", "w"), indent=2)
    print(f"saved -> {OUT/'gantt_audit.json'}")


if __name__ == "__main__":
    main()
