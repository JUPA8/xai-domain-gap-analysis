# ONE final project-wide audit. Not a re-audit of individual results - those were audited in
# their own phases. This checks the project as a deliverable:
#   every canonical result traces to a saved artefact, every figure has its numbers on disk,
#   hashes are pinned, and obsolete / V1 / INVALID outputs are identified.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/final_project_audit.py

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/v2"

CANONICAL = {
    "classifier": ["outputs/v2/test_results_v2.json", "outputs/v2/validation_report_v2.json",
                   "outputs/v2/training_history_v2.json", "outputs/v2/lr_schedule_realised.json",
                   "outputs/v2/per_sample_test.csv", "outputs/v2/per_sample_holdout.csv",
                   "outputs/v2/shortcut_probe_v2.json", "outputs/v2/sequence_leakage_check.json"],
    "attributions": ["outputs/v2/attributions/gradcam/cams_224_v2.npz",
                     "outputs/v2/attributions/gradcam/gradcam_summary_v2.json",
                     "outputs/v2/attributions/scorecam/scorecam_224_v2.npz",
                     "outputs/v2/attributions/scorecam/scorecam_summary_v2.json",
                     "outputs/v2/attributions/scorecam/scorecam_qa_v2.json"],
    "sanity": ["outputs/v2/validation/sanity_v2_gradcam.json",
               "outputs/v2/validation/sanity_v2_scorecam.json",
               "outputs/v2/validation/sanity_v2_ig.json"],
    "faithfulness": ["outputs/v2/validation/insdel_auc_n100.csv",
                     "outputs/v2/validation/insdel_curves_n100.csv",
                     "outputs/v2/validation/insdel_summary_n100.json",
                     "outputs/v2/validation/insdel_audit_n100.json",
                     "outputs/v2/validation/control_contiguous/contiguous_random_control_n50_auc.csv",
                     "outputs/v2/validation/control_contiguous/contiguous_control_audit_n50.json"],
    "spatial_dgs": ["outputs/v2/dgs/phase_j_per_image.csv", "outputs/v2/dgs/phase_j_dgs.json",
                    "outputs/v2/dgs/phase_j_audit.json",
                    "outputs/v2/dgs/phase_j_metric_independence.json"],
    "semantic_dgs": ["outputs/v2/semantic/semantic_per_image.csv",
                     "outputs/v2/semantic/semantic_dgs_v2.json",
                     "outputs/v2/semantic/semantic_dgs_audit.json"],
    "baselines": ["outputs/v2/baseline/baseline_metrics_v2.json",
                  "outputs/v2/baseline/fid_v2.json",
                  "outputs/v2/baseline/baseline_vs_dgs_comparison.json"],
    "seeds": ["outputs/v2/seeds/seed_robustness_v2.json"],
    "ego_probe": ["outputs/v2/egovehicle_probe_v2.json"],
}

FIGURES = {
    "outputs/figures/v2_classifier/classifier_v2_validation.png": None,
    "outputs/figures/v2_validation/fig_insdel_curves.png": "outputs/figures/v2_validation/fig_insdel_data.json",
    "outputs/figures/v2_validation/fig_insdel_paired.png": "outputs/figures/v2_validation/fig_insdel_data.json",
    "outputs/figures/v2_control_contiguous/fig_contiguous_control.png": "outputs/figures/v2_control_contiguous/fig_contiguous_control_data.json",
    "outputs/figures/v2_control_contiguous/fig_contiguous_examples.png": "outputs/figures/v2_control_contiguous/fig_contiguous_control_data.json",
    "outputs/figures/v2_scorecam/fig_scorecam_qa.png": "outputs/v2/attributions/scorecam/scorecam_qa_v2.json",
    "outputs/figures/v2_scorecam/fig_scorecam_aggregate.png": "outputs/v2/attributions/scorecam/scorecam_qa_v2.json",
    "outputs/figures/v2_dgs/fig_phase_j_dgs.png": "outputs/figures/v2_dgs/fig_phase_j_data.json",
    "outputs/figures/v2_dgs/fig_phase_j_maps.png": "outputs/figures/v2_dgs/fig_phase_j_data.json",
    "outputs/figures/v2_semantic/fig_semantic_dgs.png": "outputs/figures/v2_semantic/fig_semantic_data.json",
    "outputs/figures/v2_semantic/fig_semantic_examples.png": "outputs/figures/v2_semantic/fig_semantic_data.json",
    "outputs/figures/v2_seeds/fig_seed_robustness.png": "outputs/figures/v2_seeds/fig_seed_data.json",
    "outputs/figures/v2_baseline/fig_baseline_vs_dgs.png": "outputs/figures/v2_baseline/fig_baseline_data.json",
}

OBSOLETE_PATTERNS = ["archive/legacy_v1", "archive/invalid", "archive/development"]


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:16]


def main():
    print("=" * 96)
    print("FINAL PROJECT AUDIT")
    print("=" * 96)
    rep = {"pinned_hashes": {}, "canonical": {}, "figures": {}, "obsolete": [], "problems": []}

    # ---------------------------------------------------------------- hashes
    print("\n1. PINNED IDENTITIES")
    for name, p in [("frozen_checkpoint", "outputs/v2/best_model_v2.pt"),
                    ("manifest", "outputs/v2/attributions/sample_manifest_v2.json"),
                    ("splits", "splits.json"),
                    ("run_config", "outputs/v2/run_config.json")]:
        f = ROOT / p
        if f.exists():
            rep["pinned_hashes"][name] = {"path": p, "sha256_16": sha16(f)}
            print(f"  {name:20s} {sha16(f)}  {p}")
        else:
            rep["problems"].append(f"missing {p}")
    for s in [101, 202, 303]:
        f = ROOT / f"outputs/v2/seeds/seed{s}/best_model_v2.pt"
        if f.exists():
            rep["pinned_hashes"][f"seed{s}_checkpoint"] = {"path": str(f.relative_to(ROOT)),
                                                           "sha256_16": sha16(f)}
            print(f"  {'seed'+str(s)+'_checkpoint':20s} {sha16(f)}")

    # ---------------------------------------------------------------- canonical results
    print("\n2. CANONICAL RESULT ARTEFACTS")
    for group, files in CANONICAL.items():
        ok, miss = [], []
        for p in files:
            (ok if (ROOT / p).exists() else miss).append(p)
        rep["canonical"][group] = {"present": ok, "missing": miss}
        if miss:
            rep["problems"] += [f"missing canonical artefact {p}" for p in miss]
        print(f"  {group:16s} {len(ok):2d}/{len(files)} present"
              + (f"   MISSING: {miss}" if miss else ""))

    # ---------------------------------------------------------------- figures
    print("\n3. FIGURES AND THEIR NUMERICAL SOURCES")
    for fig, data in FIGURES.items():
        f_ok = (ROOT / fig).exists()
        d_ok = data is None or (ROOT / data).exists()
        rep["figures"][fig] = {"exists": f_ok, "data_source": data,
                               "data_source_exists": d_ok}
        if not f_ok:
            rep["problems"].append(f"missing figure {fig}")
        if not d_ok:
            rep["problems"].append(f"figure without saved numbers: {fig}")
        flag = "OK " if (f_ok and d_ok) else "!! "
        print(f"  [{flag}] {Path(fig).name:34s} <- "
              f"{Path(data).name if data else 'generated directly from result JSON/CSV'}")

    # ---------------------------------------------------------------- obsolete
    print("\n4. OBSOLETE / V1 / INVALID OUTPUTS  (retained for transparency, NOT to be cited)")
    for pat in OBSOLETE_PATTERNS:
        p = ROOT / pat
        if p.exists():
            n = len(list(p.rglob("*"))) if p.is_dir() else 1
            rep["obsolete"].append({"path": pat, "entries": n, "status": "V1 / superseded"})
            print(f"  {pat:34s} {n:4d} entries   V1 / superseded")
    for p in (ROOT / "archive/invalid").rglob("INVALID_*"):
        rep["obsolete"].append({"path": str(p.relative_to(ROOT)), "entries": 1,
                                "status": "INVALID - buggy ScoreCAM, retained as evidence"})
        print(f"  {str(p.relative_to(ROOT)):34s}    1 entries   INVALID (buggy ScoreCAM)")

    # ---------------------------------------------------------------- documentation
    print("\n5. DOCUMENTATION")
    # Published with the repository.
    for p in ["outputs/results/RESULT_PROVENANCE.md", "docs/FINAL_RESULTS_INDEX.md",
              "AI_USAGE_LOG.md", "AI_DOCUMENTATION.md", "XAI_CONFIGURATION_DECISION.md",
              "CLASSIFIER_AUDIT.md", "CLASSIFIER_VALIDATION_V2.md", "README.md"]:
        e = (ROOT / p).exists()
        if not e:
            rep["problems"].append(f"missing documentation {p}")
        print(f"  [{'OK ' if e else '!! '}] {p}")
    # Development records kept on the author's machine only. Their absence in a fresh
    # clone is expected and is not a problem.
    for p in ["PROJECT_REBUILD_LOG.md", "PROJECT_COMPLETION_MATRIX.md",
              "outputs/results/FINAL_FIGURE_CANDIDATES.md",
              "outputs/results/DOWNSTREAM_REBUILD_CHECKLIST.md"]:
        print(f"  [{'local' if (ROOT / p).exists() else ' -- '}] {p}  (local-only)")

    # ---------------------------------------------------------------- consistency
    print("\n6. CROSS-ARTEFACT CONSISTENCY")
    checks = []
    gs = json.load(open(ROOT / "outputs/v2/attributions/gradcam/gradcam_summary_v2.json"))
    ss = json.load(open(ROOT / "outputs/v2/attributions/scorecam/scorecam_summary_v2.json"))
    ck = rep["pinned_hashes"]["frozen_checkpoint"]["sha256_16"]
    checks.append(("both attribution datasets use the frozen checkpoint",
                   gs["checkpoint_sha256_16"] == ss["checkpoint_sha256_16"] == ck))
    pj = json.load(open(ROOT / "outputs/v2/dgs/phase_j_dgs.json"))
    checks.append(("Phase J uses the frozen checkpoint", pj["checkpoint_sha256_16"] == ck))
    sd = json.load(open(ROOT / "outputs/v2/semantic/semantic_dgs_v2.json"))
    checks.append(("Semantic DGS uses the frozen checkpoint", sd["checkpoint_sha256_16"] == ck))
    checks.append(("Semantic DGS uses the frozen PRIMARY configuration",
                   sd["primary_configuration"]["method"] == "gradcam"
                   and sd["primary_configuration"]["layer"] == "layer3"))
    mh = rep["pinned_hashes"]["manifest"]["sha256_16"]
    checks.append(("Phase J and Semantic DGS use the same manifest",
                   pj["manifest_sha256_16"] == sd["manifest_sha256_16"] == mh))
    sr = json.load(open(ROOT / "outputs/v2/seeds/seed_robustness_v2.json"))
    checks.append(("seed experiment includes the frozen model as one seed",
                   "42" in sr["runs"] and sr["runs"]["42"]["checkpoint_sha256_16"] == ck))
    checks.append(("all seed models reach test accuracy 1.0000",
                   all(v["test_accuracy"] == 1.0 for v in sr["runs"].values())))
    fid = json.load(open(ROOT / "outputs/v2/baseline/fid_v2.json"))
    checks.append(("true FID uses InceptionV3 pool3 2048-d, not a substitute feature space",
                   "inception" in fid["feature_extractor"].lower()
                   and fid["results"]["conventional|n2500"]["feature_dim"] == 2048))
    checks.append(("the n=100 FID uses exactly the fixed DGS manifest",
                   fid["results"]["conventional|n100"]["is_fixed_manifest"] is True
                   and fid["provenance"]["manifest_sha256_16"] == mh))
    checks.append(("FID and the ResNet18 Frechet distance are kept as distinct quantities",
                   "FID" in fid["metric"]
                   and "FD_resnet18_full512" in json.load(
                       open(ROOT / "outputs/v2/baseline/baseline_metrics_v2.json"))["fixed_manifest_100"]))
    checks.append(("IG recorded as failing its sanity criterion",
                   json.load(open(ROOT / "outputs/v2/validation/sanity_v2_ig.json"))
                   ["results"]["ig"]["real"]["passes"] is False))
    for n, o in checks:
        print(f"  [{'PASS' if o else 'FAIL':4s}] {n}")
        if not o:
            rep["problems"].append(n)
    rep["consistency"] = [{"check": n, "pass": bool(o)} for n, o in checks]

    print("\n" + "=" * 96)
    if rep["problems"]:
        print(f"{len(rep['problems'])} PROBLEM(S):")
        for p in rep["problems"]:
            print(f"  - {p}")
    else:
        print("NO PROBLEMS FOUND. Every canonical result traces to a saved artefact, every")
        print("figure has its numbers on disk, and all hashes are consistent.")
    json.dump(rep, open(OUT / "final_project_audit.json", "w"), indent=2)
    print(f"\nsaved -> {OUT/'final_project_audit.json'}")
    return 1 if rep["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
