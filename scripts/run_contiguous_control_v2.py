# Contiguous-random deletion control, N = 50 synthetic images.
#
# DIAGNOSTIC CONTROL, NOT A NEW EXPERIMENT. It exists to test one hypothesis raised by the
# Phase I audit: that scattered random deletion beat both CAMs on 100/100 synthetic images
# because it destroys spatially distributed texture, not because the CAMs are unfaithful.
#
# WHAT THIS SCRIPT COMPUTES:  the contiguous-random ordering only.
# WHAT IT DOES NOT DO:        it does not re-run Grad-CAM, ScoreCAM or the Phase I scattered
#                             random baseline. Those curves already exist and are treated as
#                             immutable evidence; the audit reads them from
#                             insdel_auc_n100.csv / insdel_curves_n100.csv without writing
#                             to either file.
#
# Everything else - target, preprocessing, baseline image, deletion direction, step count,
# AUC rule, checkpoint, numerical policy - is imported unchanged from the Phase I modules.
#
# SAMPLE SELECTION. The manifest stores its 100 synthetic entries sorted by image_id, so the
# first 50 would be the 50 lowest-numbered GTA5 frames - a systematic slice of the dataset,
# not a random one. A seeded uniform subsample of the 100 Phase I images is used instead.
#
# Usage:
#   python scripts/run_contiguous_control_v2.py --n 2 --tag smoke
#   python scripts/run_contiguous_control_v2.py --n 50

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_v2 import load_image
from sanity_checks_v2 import _ckpt_sha, configure_backend, fresh_model
from xai.v2.contiguous_random_v2 import contiguous_random_ranking
from xai.v2.insertion_deletion_v2 import N_STEPS, PER_STEP, auc, curves

OUT = ROOT / "outputs/v2/validation/control_contiguous"
PHASE_I = ROOT / "outputs/v2/validation"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"

SELECT_SEED = 20260813      # picks WHICH 50 of the 100 Phase I synthetic images
CONTIG_SEED = 30260812      # per-image growth seed = CONTIG_SEED + phase_i_index
PHASE_I_RANDOM_SEED = 20260812   # recorded for traceability; not used to generate anything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    policy = configure_backend(args.device)

    man = json.load(open(MANIFEST))
    synth = man["synthetic"]
    assert len(synth) == 100, "expected the 100-image Phase I synthetic manifest"

    # deterministic subsample, recorded seed, no cherry-picking
    rng = np.random.default_rng(SELECT_SEED)
    pick = np.sort(rng.choice(len(synth), size=args.n, replace=False))
    items = [(int(p), synth[int(p)]) for p in pick]

    # every selected image must already exist in the completed Phase I run
    phase_i_ids = {r["image_id"] for r in csv.DictReader(open(PHASE_I / "insdel_auc_n100.csv"))
                   if r["domain"] == "synthetic"}
    missing = [it["image_id"] for _, it in items if it["image_id"] not in phase_i_ids]
    assert not missing, f"selected images not in the Phase I set: {missing}"

    model = fresh_model(args.device)
    fp = hashlib.sha256(json.dumps({
        "control": "contiguous_random_eden_growth", "n": args.n, "domain": "synthetic",
        "steps": N_STEPS, "per_step": PER_STEP, "select_seed": SELECT_SEED,
        "contig_seed": CONTIG_SEED,
        "baseline": "zeros in normalised space (ImageNet mean colour)",
        "checkpoint_sha": _ckpt_sha(), "manifest_seed": man["seed"],
        "images": [it["image_id"] for _, it in items]}, sort_keys=True).encode()).hexdigest()[:16]

    tag = args.tag or f"n{args.n}"
    print(f"contiguous-random control  n={args.n} synthetic  {N_STEPS} steps x {PER_STEP} px "
          f"device={args.device}")
    print(f"config fingerprint: {fp}")
    print(f"numerical policy  : {policy}")
    print(f"checkpoint sha    : {_ckpt_sha()}")
    print(f"selection         : seed {SELECT_SEED}, {args.n} of 100, "
          f"first ids {[it['image_id'] for _, it in items[:3]]}")

    part_p = OUT / f"contiguous_control_{tag}.partial.jsonl"
    done = set()
    if part_p.exists():
        keep = []
        for line in open(part_p):
            rec = json.loads(line)
            if rec.get("fingerprint") == fp:
                keep.append(rec); done.add(rec["image_id"])
            else:
                print("  [resume] discarding a record with a different fingerprint")
        with open(part_p, "w") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        print(f"  [resume] {len(done)} images already complete")

    rows, summary_rows = [], []
    if part_p.exists():
        for line in open(part_p):
            rec = json.loads(line)
            rows += rec["rows"]; summary_rows += rec["summary"]

    t0 = time.time()
    for pos, (idx100, it) in enumerate(items):
        if it["image_id"] in done:
            continue
        # the Phase I global index for this image: synthetic entries follow the 100 real ones
        phase_i_index = 100 + idx100
        seed = CONTIG_SEED + phase_i_index
        x = load_image(ROOT / it["path"]).to(args.device)
        order = contiguous_random_ranking(seed)
        c = curves(model, x, it["label"], order, batch=args.batch)

        img_rows = [{"image_id": it["image_id"], "domain": it["domain"],
                     "method": "contiguous_random", "step": k,
                     "fraction": round(float(c["fraction"][k]), 6),
                     "insertion_prob": round(float(c["insertion_prob"][k]), 8),
                     "insertion_score": round(float(c["insertion_score"][k]), 6),
                     "deletion_prob": round(float(c["deletion_prob"][k]), 8),
                     "deletion_score": round(float(c["deletion_score"][k]), 6)}
                    for k in range(len(c["fraction"]))]
        img_summary = [{
            "image_id": it["image_id"], "domain": it["domain"], "method": "contiguous_random",
            "true_label": it["label"], "target": "+logit" if it["label"] == 1 else "-logit",
            "phase_i_index": phase_i_index, "growth_seed": seed,
            "ins_auc_prob": round(auc(c["insertion_prob"], c["fraction"]), 6),
            "del_auc_prob": round(auc(c["deletion_prob"], c["fraction"]), 6),
            "ins_auc_score": round(auc(c["insertion_score"], c["fraction"]), 6),
            "del_auc_score": round(auc(c["deletion_score"], c["fraction"]), 6),
            "score_original": round(float(c["deletion_score"][0]), 6),
            "score_baseline": round(float(c["deletion_score"][-1]), 6),
            "config_fingerprint": fp}]
        rows += img_rows; summary_rows += img_summary
        with open(part_p, "a") as f:
            f.write(json.dumps({"fingerprint": fp, "image_id": it["image_id"],
                                "rows": img_rows, "summary": img_summary}) + "\n")
        if (pos + 1) % 10 == 0 or pos == 0:
            el = time.time() - t0
            print(f"  {pos+1:3d}/{len(items)}  {el/60:5.1f} min elapsed, "
                  f"eta {(len(items)-pos-1)*el/(pos+1)/60:5.1f} min")

    dt = time.time() - t0
    cp = OUT / f"contiguous_random_control_{tag}_curves.csv"
    ap_ = OUT / f"contiguous_random_control_{tag}_auc.csv"
    with open(cp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(ap_, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)

    g = lambda k: float(np.mean([r[k] for r in summary_rows]))
    sd = lambda k: float(np.std([r[k] for r in summary_rows], ddof=1))
    print(f"\n  contiguous_random  n={len(summary_rows)}")
    print(f"    del AUC (score) {g('del_auc_score'):8.4f} +/- {sd('del_auc_score'):.4f}")
    print(f"    del AUC (prob)  {g('del_auc_prob'):8.5f} +/- {sd('del_auc_prob'):.5f}")
    print(f"    ins AUC (score) {g('ins_auc_score'):8.4f} +/- {sd('ins_auc_score'):.4f}")
    print(f"    ins AUC (prob)  {g('ins_auc_prob'):8.5f} +/- {sd('ins_auc_prob'):.5f}")

    json.dump({
        "role": "DIAGNOSTIC CONTROL for the Phase I synthetic-deletion anomaly. Not a "
                "replacement for Phase I and not a new attribution method.",
        "protocol_source": "xai/v2/insertion_deletion_v2.py, imported unchanged",
        "ordering_source": "xai/v2/contiguous_random_v2.py (Eden growth, 4-connected)",
        "protocol": {
            "target": "+logit for synthetic (true label)",
            "primary_metric": "probability of the true class, sigmoid(target)",
            "secondary_metric": "raw sign-corrected class score (pre-declared in Phase I)",
            "baseline": "zeros in normalised space = ImageNet mean colour "
                        "RGB (123.7, 116.3, 103.5)",
            "steps": N_STEPS, "pixels_per_step": PER_STEP,
            "auc": "numpy.trapezoid over the stored curve",
            "direction": "deletion AUC lower is better; insertion AUC higher is better; "
                         "reported separately, no combined score"},
        "seeds": {"selection": SELECT_SEED, "contiguous_growth_base": CONTIG_SEED,
                  "phase_i_random_seed_for_reference": PHASE_I_RANDOM_SEED,
                  "per_image_growth_seed": "CONTIG_SEED + phase_i_index"},
        "config_fingerprint": fp, "device": args.device, "numerical_policy": policy,
        "checkpoint": "outputs/v2/best_model_v2.pt", "checkpoint_sha": _ckpt_sha(),
        "manifest": str(MANIFEST.relative_to(ROOT)), "manifest_seed": man["seed"],
        "n_images": len(summary_rows), "domain": "synthetic",
        "image_ids": [r["image_id"] for r in summary_rows],
        "all_images_in_phase_i_set": True,
        "runtime_min": round(dt / 60, 2),
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
        "aggregate": {"del_auc_score_mean": g("del_auc_score"),
                      "del_auc_score_sd": sd("del_auc_score"),
                      "del_auc_prob_mean": g("del_auc_prob"),
                      "del_auc_prob_sd": sd("del_auc_prob"),
                      "ins_auc_score_mean": g("ins_auc_score"),
                      "ins_auc_score_sd": sd("ins_auc_score"),
                      "ins_auc_prob_mean": g("ins_auc_prob"),
                      "ins_auc_prob_sd": sd("ins_auc_prob")}},
        open(OUT / f"contiguous_random_control_{tag}_summary.json", "w"), indent=2)
    print(f"  runtime {dt/60:.1f} min")
    for f_ in [cp.name, ap_.name, f"contiguous_random_control_{tag}_summary.json"]:
        print(f"  saved -> {OUT/f_}  ({(OUT/f_).stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
