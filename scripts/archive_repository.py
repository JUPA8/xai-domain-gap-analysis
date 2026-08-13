# One-off repository reorganisation: classify and ARCHIVE superseded material.
#
# Nothing is deleted. Every move is recorded in archive/ARCHIVE_MANIFEST.md and
# archive/archive_manifest.json with original path, new path, classification, reason and
# the artefact that replaced it.
#
# Deliberately NOT archived, despite being V1 code:
#   utils/preprocessing.py   - imported on purpose by scripts/checks_preprocessing_v2.py as
#                              the V1 reference for the guard that proves no V2 module uses
#                              V1 geometry. Archiving it would break an active test.
#   scripts/model.py         - shared architecture definition used by both V1 and V2.
#
# Run:  python scripts/archive_repository.py --apply     (omit --apply for a dry run)

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCH = ROOT / "archive"

# (source, class, reason, replaced_by)
PLAN = [
    # ---------------------------------------------------------------- LEGACY V1
    ("best_model.pt", "legacy_v1",
     "V1 classifier checkpoint. Trained with the defects documented in CLASSIFIER_AUDIT.md "
     "(val/test ran at a 512 crop while xAI ran at 224; the warmup zeroed the learning rate).",
     "outputs/v2/best_model_v2.pt (sha 6d2e77d356af4795)"),
    ("config.json", "legacy_v1", "V1 run configuration.", "outputs/v2/run_config.json"),
    ("test_results.json", "legacy_v1", "V1 test metrics.", "outputs/v2/test_results_v2.json"),
    ("training_history.json", "legacy_v1", "V1 training history.",
     "outputs/v2/training_history_v2.json"),
    ("scripts/config.py", "legacy_v1", "V1 training configuration (source of DEF-1).",
     "the CFG dict in scripts/train_v2.py"),
    ("scripts/dataset.py", "legacy_v1", "V1 dataset/augmentation (source of DEF-3).",
     "scripts/data_v2.py + scripts/preprocess_v2.py"),
    ("scripts/trainer.py", "legacy_v1", "V1 training loop (source of DEF-2).",
     "scripts/train_v2.py"),
    ("scripts/train.py", "legacy_v1", "V1 training entry point.", "scripts/train_v2.py"),
    ("scripts/evaluate.py", "legacy_v1", "V1 evaluation.", "scripts/validate_v2.py"),
    ("xai/analysis", "legacy_v1",
     "V1 analysis package: pattern_analysis, dgs, dgs_final, semantic_dgs, semantic_overlap "
     "and their N100 variants. Superseded definitions; dgs.py and dgs_final.py additionally "
     "define DGS_snr two incompatible ways under one name.",
     "xai/v2/spatial_dgs_v2.py and xai/v2/semantic_dgs_v2.py"),
    ("xai/methods", "legacy_v1", "V1 attribution implementations.",
     "xai/v2/gradcam_v2.py and xai/v2/methods_v2.py"),
    ("xai/evaluation", "legacy_v1", "V1 sanity checks, insertion/deletion, layer comparison.",
     "scripts/sanity_checks_v2.py and xai/v2/insertion_deletion_v2.py"),
    ("xai/visualization", "legacy_v1",
     "V1 table and report-figure generators. generate_tables.py and report_figures.py both "
     "read a JSON that only exists in archive_unused/ and crash.",
     "the per-experiment figure scripts in scripts/ (figure_*.py)"),
    ("outputs/results/csv", "legacy_v1", "V1 result CSVs.", "outputs/v2/**"),
    ("outputs/results/json", "legacy_v1", "V1 result JSONs.", "outputs/v2/**"),
    ("outputs/results/tables", "legacy_v1",
     "V1 LaTeX table fragments built from V1 numbers.",
     "tables written directly in the report from outputs/v2 artefacts"),
    ("outputs/results/N100", "legacy_v1", "V1 N=100 scale-up results.", "outputs/v2/**"),
    ("archive_unused", "legacy_v1", "Pre-existing unused-material folder from the V1 era.",
     "-"),
    ("outputs/figures/01_gradcam_smoke_test", "legacy_v1", "V1 figure set.", "outputs/figures/v2_*"),
    ("outputs/figures/02_method_comparison", "legacy_v1", "V1 figure set.", "outputs/figures/v2_*"),
    ("outputs/figures/03_sanity_checks", "legacy_v1", "V1 figure set.", "outputs/figures/v2_validation"),
    ("outputs/figures/04_insertion_deletion", "legacy_v1", "V1 figure set.", "outputs/figures/v2_validation"),
    ("outputs/figures/05_layer_comparison", "legacy_v1", "V1 figure set.", "outputs/figures/v2_dgs"),
    ("outputs/figures/06_multiscale_gradcam", "legacy_v1", "V1 figure set.", "outputs/figures/v2_gradcam"),
    ("outputs/figures/07_pattern_analysis", "legacy_v1", "V1 figure set.", "outputs/figures/v2_dgs"),
    ("outputs/figures/08_semantic_overlap", "legacy_v1", "V1 figure set.", "outputs/figures/v2_semantic"),
    ("outputs/figures/09_dgs", "legacy_v1", "V1 figure set.", "outputs/figures/v2_dgs"),
    ("outputs/figures/10_report_figures", "legacy_v1", "V1 figure set.", "outputs/figures/v2_*"),
    ("outputs/figures/N100", "legacy_v1", "V1 N=100 figure set.", "outputs/figures/v2_*"),
    ("outputs/figures/FIGURE_VERIFICATION.md", "legacy_v1",
     "Verification notes for the V1 figure set.", "outputs/results/FINAL_FIGURE_CANDIDATES.md"),
    ("outputs/results/TABLE_VERIFICATION.md", "legacy_v1", "Verification notes for V1 tables.",
     "outputs/results/RESULT_PROVENANCE.md"),
    ("outputs/results/result_traceability.md", "legacy_v1", "V1 traceability notes.",
     "outputs/results/RESULT_PROVENANCE.md"),
    ("outputs/results/N20_vs_N100_comparison.md", "legacy_v1", "V1 sample-size comparison.",
     "outputs/v2/seeds/seed_robustness_v2.json"),
    ("outputs/results/rebuild_log_N20.md", "legacy_v1", "V1 rebuild notes.",
     "PROJECT_REBUILD_LOG.md"),
    ("outputs/results/training_summary.md", "legacy_v1", "V1 training summary.",
     "CLASSIFIER_VALIDATION_V2.md"),
    ("outputs/results/gradcam_explanation.md", "legacy_v1", "V1 explanatory note.", "-"),
    ("outputs/results/model_prediction_explanation.md", "legacy_v1", "V1 explanatory note.", "-"),
    ("experiment_log.md", "legacy_v1", "V1 running experiment log.", "PROJECT_REBUILD_LOG.md"),
    ("PROJECT_WALKTHROUGH.md", "legacy_v1", "V1 walkthrough.", "README.md"),
    ("PROJECT_DEFENSE.md", "legacy_v1",
     "V1 defence notes. Contains claims contradicted by the rebuild, e.g. the 'sky zone' "
     "interpretation (0/20 Cityscapes crops actually contained sky).", "the final report"),
    ("MEETING_CHEAT_SHEET.md", "legacy_v1", "V1 meeting preparation.", "-"),
    ("FINAL_MEETING_SCRIPT.md", "legacy_v1", "V1 meeting preparation.", "-"),
    ("PRESENTATION_SCRIPT.md", "legacy_v1", "V1 presentation script.", "-"),
    ("REBUILD_AUDIT.md", "legacy_v1", "Superseded audit from the V1 era.",
     "PROJECT_REBUILD_LOG.md"),
    ("PHASE_0_FINAL_AUDIT.md", "legacy_v1", "Phase 0 audit of the V1 repository.",
     "PROJECT_REBUILD_LOG.md"),

    # ---------------------------------------------------------------- INVALID
    ("outputs/v2/validation/INVALID_sanity_v2_scorecam_buggy.csv", "invalid",
     "ScoreCAM sanity results produced with a channel-weight bug: the weight referenced the "
     "full-image score instead of a baseline, so ReLU zeroed every weight and 771/1000 maps "
     "collapsed to zero. Retained as evidence of the defect. NEVER to be quoted as a result.",
     "outputs/v2/validation/sanity_v2_scorecam.{csv,json}"),
    ("outputs/v2/validation/INVALID_sanity_v2_scorecam_buggy.json", "invalid",
     "As above.", "outputs/v2/validation/sanity_v2_scorecam.{csv,json}"),

    # ---------------------------------------------------------------- DEVELOPMENT
    ("outputs/v2/validation/sanity_v2_smoke.csv", "development", "Smoke-test output.",
     "sanity_v2_gradcam/scorecam/ig"),
    ("outputs/v2/validation/sanity_v2_smoke.json", "development", "Smoke-test output.",
     "sanity_v2_gradcam/scorecam/ig"),
    ("outputs/v2/dgs/smoke_roundtrip.csv", "development",
     "CSV round-trip fixture written by the Phase J smoke gates.", "-"),
    ("outputs/v2/validation/control_contiguous/engineering_roundtrip.csv", "development",
     "CSV round-trip fixture written by the contiguous-control engineering gates.", "-"),
    ("HPC_TODO.md", "development", "Working notes for the HPC migration.",
     "outputs/v2/hpc/HPC_RUNBOOK.md"),
    ("GTA5_LABEL_REQUIREMENTS.md", "development", "Working notes on GTA5 label availability.",
     "the semantic gates in scripts/run_semantic_dgs_v2.py"),
]

# resume/partial checkpoint files, matched by pattern
PARTIAL_GLOBS = ["outputs/v2/**/*.partial.jsonl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    moves, skipped = [], []
    plan = list(PLAN)
    for pat in PARTIAL_GLOBS:
        for p in sorted(ROOT.glob(pat)):
            plan.append((str(p.relative_to(ROOT)), "development",
                         "Per-image resume checkpoint written during a long run. The final "
                         "CSV/JSON for that run is the result.",
                         str(p.parent.relative_to(ROOT)) + "/ final CSV and JSON"))

    for src, cls, reason, repl in plan:
        s = ROOT / src
        if not s.exists():
            skipped.append((src, "does not exist"))
            continue
        dst = ARCH / cls / src
        moves.append({"original_path": src, "new_path": str(dst.relative_to(ROOT)),
                      "classification": cls.upper(), "reason": reason,
                      "replaced_by": repl,
                      "kind": "directory" if s.is_dir() else "file"})
        if args.apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(dst))

    # cache/OS clutter is deleted, not archived - it carries no information
    deleted = []
    if args.apply:
        for p in list(ROOT.rglob("__pycache__")) + list(ROOT.rglob(".DS_Store")):
            if "archive" in p.parts or ".git" in p.parts:
                continue
            deleted.append(str(p.relative_to(ROOT)))
            shutil.rmtree(p) if p.is_dir() else p.unlink()

    print(f"{'APPLIED' if args.apply else 'DRY RUN'}: {len(moves)} items to archive, "
          f"{len(skipped)} skipped, {len(deleted)} cache/OS files deleted")
    for m in moves:
        print(f"  [{m['classification']:11s}] {m['original_path']}")
    for s, why in skipped:
        print(f"  [SKIP       ] {s}  ({why})")

    if args.apply:
        ARCH.mkdir(exist_ok=True)
        json.dump({"moves": moves, "deleted_cache_files": deleted,
                   "not_archived_on_purpose": {
                       "utils/preprocessing.py":
                           "V1 preprocessing, imported deliberately by "
                           "scripts/checks_preprocessing_v2.py as the reference for the guard "
                           "proving no V2 module uses V1 geometry. Archiving it breaks an "
                           "active test.",
                       "scripts/model.py":
                           "Shared architecture definition used by both V1 and V2 code.",
                       "scripts/historical_v1_reproduction.py":
                           "Reproduces the V1 defects offline and is the evidence behind "
                           "CLASSIFIER_AUDIT.md. Supporting evidence, not legacy.",
                       "splits.json":
                           "Used unchanged by the V2 pipeline."}},
                  open(ARCH / "archive_manifest.json", "w"), indent=2)
        print(f"\nmanifest -> {ARCH/'archive_manifest.json'}")


if __name__ == "__main__":
    sys.exit(main())
