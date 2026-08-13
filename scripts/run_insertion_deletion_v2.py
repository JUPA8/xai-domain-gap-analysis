# Phase I - insertion/deletion for the two surviving attribution methods.
#
# The protocol is defined in xai/v2/insertion_deletion_v2.py and was fixed before any
# comparative result was produced. Integrated Gradients is NOT evaluated here: it was
# excluded in Phase G for failing the predefined sanity criterion.
#
# Every per-step score is written to CSV. AUCs are computed from that file, never from a
# figure, and the figure is generated from the same file afterwards.
#
# Usage:
#   python scripts/run_insertion_deletion_v2.py --n 5 --tag smoke     # small check
#   python scripts/run_insertion_deletion_v2.py --n 100               # full run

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
from xai.v2.gradcam_v2 import gradcam, upsample_norm
from xai.v2.insertion_deletion_v2 import (N_STEPS, PER_STEP, auc, curves, random_ranking,
                                          rank_pixels)
from xai.v2.methods_v2 import scorecam

OUT = ROOT / "outputs/v2/validation"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
METHODS = ["gradcam", "scorecam", "random"]
TIE_SEED = 5          # tie-breaking seed, fixed for every method and image
RANDOM_SEED = 20260812


def saliency(method, model, x, label, image_index):
    if method == "gradcam":
        cams, _ = gradcam(model, x, label=label, layers=("layer3",))
        return upsample_norm(cams["layer3"]), None
    if method == "scorecam":
        return scorecam(model, x, label, layer_name="layer4", k=128, batch=128), None
    if method == "random":
        # a distinct ranking per image, reproducible from the recorded seed
        return None, random_ranking(RANDOM_SEED + image_index)
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="images per domain")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--batch", type=int, default=128, help="perturbed states per forward")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    policy = configure_backend(args.device)

    man = json.load(open(MANIFEST))
    items = man["real"][:args.n] + man["synthetic"][:args.n]
    model = fresh_model(args.device)

    fp = hashlib.sha256(json.dumps({
        "methods": METHODS, "n": args.n, "steps": N_STEPS, "per_step": PER_STEP,
        "tie_seed": TIE_SEED, "random_seed": RANDOM_SEED, "scorecam_k": 128,
        "gradcam_layer": "layer3", "scorecam_layer": "layer4",
        "baseline": "zeros in normalised space (ImageNet mean colour)",
        "checkpoint_sha": _ckpt_sha(), "manifest_seed": man["seed"],
        "images": [i["image_id"] for i in items]}, sort_keys=True).encode()).hexdigest()[:16]

    tag = args.tag or f"n{args.n}"
    print(f"methods {METHODS}  n={args.n}/domain  {len(items)} images  "
          f"{N_STEPS} steps x {PER_STEP} px  device={args.device}")
    print(f"config fingerprint: {fp}")
    print(f"numerical policy  : {policy}")

    # Per-image checkpointing, guarded by the configuration fingerprint. A partial run may
    # only be resumed by a run with an identical fingerprint; anything else is discarded.
    part_p = OUT / f"insdel_{tag}.partial.jsonl"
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

    rows, summary_rows, degenerate = [], [], {"gradcam": 0, "scorecam": 0}
    if part_p.exists():
        for line in open(part_p):
            rec = json.loads(line)
            rows += rec["rows"]; summary_rows += rec["summary"]
            for k in degenerate:
                degenerate[k] += rec["degenerate"].get(k, 0)

    t0 = time.time()
    for i, it in enumerate(items):
        if it["image_id"] in done:
            continue
        x = load_image(ROOT / it["path"]).to(args.device)
        img_rows, img_summary, img_deg = [], [], {"gradcam": 0, "scorecam": 0}
        for method in METHODS:
            sal, order = saliency(method, model, x, it["label"], i)
            if sal is not None:
                if float(np.std(sal)) < 1e-10:
                    degenerate[method] += 1
                    img_deg[method] += 1
                order = rank_pixels(sal, seed=TIE_SEED)
            c = curves(model, x, it["label"], order, batch=args.batch)
            for k in range(len(c["fraction"])):
                img_rows.append({"image_id": it["image_id"], "domain": it["domain"],
                             "method": method, "step": k,
                             "fraction": round(float(c["fraction"][k]), 6),
                             "insertion_prob": round(float(c["insertion_prob"][k]), 8),
                             "insertion_score": round(float(c["insertion_score"][k]), 6),
                             "deletion_prob": round(float(c["deletion_prob"][k]), 8),
                             "deletion_score": round(float(c["deletion_score"][k]), 6)})
            img_summary.append({
                "image_id": it["image_id"], "domain": it["domain"], "method": method,
                "true_label": it["label"], "target": "+logit" if it["label"] == 1 else "-logit",
                "ins_auc_prob": round(auc(c["insertion_prob"], c["fraction"]), 6),
                "del_auc_prob": round(auc(c["deletion_prob"], c["fraction"]), 6),
                "ins_auc_score": round(auc(c["insertion_score"], c["fraction"]), 6),
                "del_auc_score": round(auc(c["deletion_score"], c["fraction"]), 6),
                "score_original": round(float(c["deletion_score"][0]), 6),
                "score_baseline": round(float(c["deletion_score"][-1]), 6),
                "config_fingerprint": fp})
        rows += img_rows; summary_rows += img_summary
        with open(part_p, "a") as f:
            f.write(json.dumps({"fingerprint": fp, "image_id": it["image_id"],
                                "rows": img_rows, "summary": img_summary,
                                "degenerate": img_deg}) + "\n")
        if (i + 1) % 10 == 0 or i == 0:
            el = time.time() - t0
            print(f"  {i+1:4d}/{len(items)}  {el/60:5.1f} min elapsed, "
                  f"eta {(len(items)-i-1)*el/(i+1)/60:5.1f} min")

    dt = time.time() - t0
    with open(OUT / f"insdel_curves_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(OUT / f"insdel_auc_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)

    print(f"\n  {'method':10s} {'domain':10s} {'ins AUC (score)':>17s} {'del AUC (score)':>17s} "
          f"{'ins AUC (prob)':>16s} {'del AUC (prob)':>16s}")
    agg = {}
    for method in METHODS:
        agg[method] = {}
        for dom in ["real", "synthetic"]:
            sel = [r for r in summary_rows if r["method"] == method and r["domain"] == dom]
            g = lambda k: float(np.mean([r[k] for r in sel]))
            sd = lambda k: float(np.std([r[k] for r in sel], ddof=1))
            agg[method][dom] = {"n": len(sel),
                                "ins_auc_score_mean": g("ins_auc_score"),
                                "ins_auc_score_sd": sd("ins_auc_score"),
                                "del_auc_score_mean": g("del_auc_score"),
                                "del_auc_score_sd": sd("del_auc_score"),
                                "ins_auc_prob_mean": g("ins_auc_prob"),
                                "del_auc_prob_mean": g("del_auc_prob")}
            print(f"  {method:10s} {dom:10s} {g('ins_auc_score'):17.4f} "
                  f"{g('del_auc_score'):17.4f} {g('ins_auc_prob'):16.5f} "
                  f"{g('del_auc_prob'):16.5f}")

    json.dump({"protocol": {
                   "target": "+logit for synthetic, -logit for real (true label)",
                   "primary_metric": "probability of the true class, sigmoid(target)",
                   "secondary_metric": "raw sign-corrected class score (pre-declared)",
                   "baseline": "zeros in normalised space = ImageNet mean colour "
                               "RGB (123.7, 116.3, 103.5)",
                   "ranking": "most important first; ties broken by seeded permutation "
                              "then stable sort",
                   "steps": N_STEPS, "pixels_per_step": PER_STEP,
                   "auc": "numpy.trapezoid over the stored curve",
                   "direction": "insertion AUC higher is better; deletion AUC lower is "
                                "better; reported separately, no combined score"},
               "config_fingerprint": fp, "device": args.device,
               "numerical_policy": policy, "checkpoint": "outputs/v2/best_model_v2.pt",
               "checkpoint_sha": _ckpt_sha(), "manifest_seed": man["seed"],
               "n_per_domain": args.n, "n_images": len(items),
               "trained_model_degenerate_maps": degenerate,
               "runtime_min": round(dt / 60, 2),
               "n_completed_images": len({r["image_id"] for r in summary_rows}),
               "environment": {"python": platform.python_version(), "torch": torch.__version__},
               "aggregate": agg},
              open(OUT / f"insdel_summary_{tag}.json", "w"), indent=2)
    print(f"\n  degenerate trained-model maps: {degenerate}")
    print(f"  runtime {dt/60:.1f} min")
    for f_ in [f"insdel_curves_{tag}.csv", f"insdel_auc_{tag}.csv", f"insdel_summary_{tag}.json"]:
        print(f"  saved -> {OUT/f_}  ({(OUT/f_).stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
