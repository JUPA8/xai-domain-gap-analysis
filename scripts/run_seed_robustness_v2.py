# Seed robustness: are the main domain-gap conclusions stable to model-training randomness?
#
# WHAT VARIES        only the training seed (weight init of the head, batch order, augmentation
#                    draws). Each seed is an INDEPENDENTLY TRAINED MODEL.
# WHAT IS HELD FIXED the splits, the fixed 100+100 manifest, the preprocessing, the training
#                    configuration, the frozen XAI configuration (Grad-CAM layer3) and every
#                    DGS rule. Recomputing attributions on the SAME checkpoint would not be a
#                    seed experiment; these are different checkpoints.
#
# For each seed: classifier performance, checkpoint hash, Grad-CAM layer3 attributions on the
# same 200 images, Spatial DGS (both bonnet conditions) and Semantic DGS.
#
# The objective is NOT to reproduce numbers exactly. It is to determine whether the
# conclusions hold.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/run_seed_robustness_v2.py

import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_v2 import CROP, denormalize, load_image, load_mask
from xai.v2.semantic_dgs_v2 import CLASSES, EGO_NAME, MIN_N, class_stats, per_image
from xai.v2.spatial_dgs_v2 import METRICS, dgs, edge_mask, metrics

SEEDS = [101, 202, 303]
BASE = ROOT / "outputs/v2/seeds"
OUT = ROOT / "outputs/v2/seeds"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
PY = "/opt/anaconda3/envs/ki/bin/python"
BOOT_SEED = 20260815


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:16]


def mask_path(item):
    p = Path(item["path"])
    if item["domain"] == "real":
        return (ROOT / "gtFine_trainvaltest/gtFine" / p.parent.parent.name / p.parent.name /
                (p.stem.replace("_leftImg8bit", "") + "_gtFine_labelIds.png"))
    return ROOT / "labels" / p.name


def ego(item):
    return np.array(load_mask(mask_path(item))) == 1


def main():
    man = json.load(open(MANIFEST))
    items = man["real"] + man["synthetic"]
    print("=" * 100)
    print("SEED ROBUSTNESS - independently trained models, identical everything else")
    print("=" * 100)

    # shared per-image inputs
    edges = {it["image_id"]: edge_mask(denormalize(load_image(ROOT / it["path"]))
                                       .permute(1, 2, 0).numpy()) for it in items}
    keeps = {it["image_id"]: ~ego(it) for it in items}
    masks = {it["image_id"]: np.array(load_mask(mask_path(it))) for it in items}

    runs = {}
    # seed 42 is the frozen main model; include it as one of the seeds
    entries = [(42, ROOT / "outputs/v2/best_model_v2.pt",
                ROOT / "outputs/v2/attributions/gradcam/cams_224_v2.npz",
                ROOT / "outputs/v2/test_results_v2.json")]
    for s in SEEDS:
        entries.append((s, BASE / f"seed{s}/best_model_v2.pt",
                        BASE / f"seed{s}/gradcam/cams_224_v2.npz",
                        BASE / f"seed{s}/test_results_v2.json"))

    for seed, ckpt, npz, testjson in entries:
        if not ckpt.exists():
            print(f"  seed {seed}: checkpoint missing at {ckpt} - SKIPPED")
            continue
        if not npz.exists():
            print(f"  seed {seed}: extracting Grad-CAM ...", flush=True)
            subprocess.run([PY, str(ROOT / "scripts/extract_gradcam_v2.py"),
                            "--ckpt", str(ckpt), "--out", str(npz.parent)],
                           check=True, capture_output=True,
                           env={**__import__("os").environ, "KMP_DUPLICATE_LIB_OK": "TRUE"})
        maps = np.load(npz)
        tr = json.load(open(testjson))

        # spatial DGS, frozen configuration, both bonnet conditions
        sp = {}
        for bon in ["included", "excluded"]:
            per = {"real": [], "synthetic": []}
            for it in items:
                cam = maps[f"{it['image_id']}|layer3"].astype(np.float64)
                keep = None if bon == "included" else keeps[it["image_id"]]
                per[it["domain"]].append(metrics(cam, edges[it["image_id"]], keep))
            D = dgs(per["real"], per["synthetic"])
            sp[bon] = {"DGS_cohen": D["DGS_cohen"], "DGS_raw": D["DGS_raw"],
                       "per_metric_d": {k: D["per_metric"][k]["cohen_d"] for k in METRICS},
                       "per_metric_signed_gap": {k: D["per_metric"][k]["signed_gap"]
                                                 for k in METRICS}}

        # semantic DGS, frozen configuration
        vals = {}
        for it in items:
            cam = maps[f"{it['image_id']}|layer3"].astype(np.float64)
            for cname, v in per_image(cam, masks[it["image_id"]]).items():
                if v["present"]:
                    vals.setdefault(cname, {"real": [], "synthetic": []})
                    vals[cname][it["domain"]].append(v["enrichment"])
        sem = {}
        for cname in list(CLASSES.values()) + [EGO_NAME]:
            if cname not in vals:
                continue
            nr, ns = len(vals[cname]["real"]), len(vals[cname]["synthetic"])
            if nr < MIN_N or ns < MIN_N:
                continue
            st = class_stats(vals[cname]["real"], vals[cname]["synthetic"], BOOT_SEED, 1000)
            sem[cname] = {"cohen_d": st["cohen_d"], "signed_d": st["signed_d"],
                          "gap": st["gap"], "n_real": nr, "n_synth": ns}
        sdgs = float(np.mean([v["cohen_d"] for v in sem.values()]))

        runs[str(seed)] = {
            "seed": seed, "checkpoint": str(ckpt.relative_to(ROOT)),
            "checkpoint_sha256_16": sha16(ckpt),
            "test_accuracy": tr["metrics"]["test"]["accuracy"],
            "test_loss": tr["metrics"]["test"]["loss"],
            "val_accuracy": tr["metrics"]["val"]["accuracy"],
            "spatial": sp, "semantic": sem, "SDGS_cohen_enrichment": sdgs,
            "n_stable_classes": len(sem)}
        print(f"  seed {seed:3d}  sha {sha16(ckpt)}  test acc {tr['metrics']['test']['accuracy']:.4f}  "
              f"SpatialDGS {sp['included']['DGS_cohen']:.4f} / {sp['excluded']['DGS_cohen']:.4f}  "
              f"SemanticDGS {sdgs:.4f}  ({len(sem)} classes)")

    if len(runs) < 2:
        print("\nnot enough seeds available yet")
        return 1

    # ------------------------------------------------------------------ stability
    print("\n" + "=" * 100)
    print("ARE THE CONCLUSIONS STABLE?")
    print("=" * 100)
    ks = sorted(runs, key=lambda k: int(k))
    sd_inc = np.array([runs[k]["spatial"]["included"]["DGS_cohen"] for k in ks])
    sd_exc = np.array([runs[k]["spatial"]["excluded"]["DGS_cohen"] for k in ks])
    se = np.array([runs[k]["SDGS_cohen_enrichment"] for k in ks])
    acc = np.array([runs[k]["test_accuracy"] for k in ks])
    print(f"  seeds: {ks}")
    print(f"  test accuracy       {acc.min():.4f} - {acc.max():.4f}")
    print(f"  Spatial DGS (incl)  {sd_inc.mean():.4f} +/- {sd_inc.std(ddof=1):.4f}   "
          f"range {sd_inc.min():.4f} - {sd_inc.max():.4f}   CV {sd_inc.std(ddof=1)/sd_inc.mean():.1%}")
    print(f"  Spatial DGS (excl)  {sd_exc.mean():.4f} +/- {sd_exc.std(ddof=1):.4f}   "
          f"range {sd_exc.min():.4f} - {sd_exc.max():.4f}")
    print(f"  Semantic DGS        {se.mean():.4f} +/- {se.std(ddof=1):.4f}   "
          f"range {se.min():.4f} - {se.max():.4f}   CV {se.std(ddof=1)/se.mean():.1%}")
    print(f"  every seed gives a medium-or-larger spatial effect (>=0.5): "
          f"{bool((sd_inc >= 0.5).all())}")

    # per-metric direction stability
    print(f"\n  direction of each spatial metric across seeds (bonnet included):")
    dirstab = {}
    for m in METRICS:
        sg = [np.sign(runs[k]["spatial"]["included"]["per_metric_signed_gap"][m]) for k in ks]
        dirstab[m] = bool(len(set(sg)) == 1)
        print(f"    {m:12s} {'CONSISTENT' if dirstab[m] else '*** FLIPS ***':14s} "
              + " ".join(f"{'R>S' if x>0 else 'S>R'}" for x in sg))

    # semantic class ranking stability
    print(f"\n  semantic class ranking across seeds (by enrichment effect size):")
    base = sorted(runs[ks[0]]["semantic"], key=lambda c: -runs[ks[0]]["semantic"][c]["cohen_d"])
    rankrho = {}
    for k in ks:
        rk = sorted(runs[k]["semantic"], key=lambda c: -runs[k]["semantic"][c]["cohen_d"])
        common = [c for c in base if c in rk]
        a = np.array([base.index(c) for c in common])
        b = np.array([rk.index(c) for c in common])
        rho = float(np.corrcoef(a, b)[0, 1]) if len(common) > 2 else float("nan")
        rankrho[k] = rho
        print(f"    seed {k:>3s}  top-3: {', '.join(rk[:3]):46s} rank corr vs seed {ks[0]} "
              f"{rho:+.3f}")
    # per-class direction stability
    common = set.intersection(*[set(runs[k]["semantic"]) for k in ks])
    flips = []
    for c in sorted(common):
        sg = [np.sign(runs[k]["semantic"][c]["signed_d"]) for k in ks]
        if len(set(sg)) > 1:
            flips.append(c)
    print(f"\n  classes stable in {len(common)} shared: direction consistent for "
          f"{len(common)-len(flips)}/{len(common)}; flips: {flips if flips else 'none'}")

    out = {"design": {
        "what_varies": "training seed only (head init, batch order, augmentation draws)",
        "what_is_fixed": "splits, fixed 100+100 manifest, preprocessing, training config, "
                         "frozen XAI configuration (Grad-CAM layer3), all DGS rules",
        "note": "these are independently trained models, not repeated XAI runs on one "
                "checkpoint"},
        "seeds": ks, "runs": runs,
        "stability": {
            "test_accuracy": {"min": float(acc.min()), "max": float(acc.max())},
            "spatial_dgs_included": {"mean": float(sd_inc.mean()),
                                     "sd": float(sd_inc.std(ddof=1)),
                                     "min": float(sd_inc.min()), "max": float(sd_inc.max()),
                                     "cv": float(sd_inc.std(ddof=1) / sd_inc.mean())},
            "spatial_dgs_excluded": {"mean": float(sd_exc.mean()),
                                     "sd": float(sd_exc.std(ddof=1)),
                                     "min": float(sd_exc.min()), "max": float(sd_exc.max())},
            "semantic_dgs": {"mean": float(se.mean()), "sd": float(se.std(ddof=1)),
                             "min": float(se.min()), "max": float(se.max()),
                             "cv": float(se.std(ddof=1) / se.mean())},
            "all_seeds_medium_or_larger": bool((sd_inc >= 0.5).all()),
            "spatial_metric_direction_consistent": dirstab,
            "semantic_rank_correlation_vs_first_seed": rankrho,
            "semantic_classes_shared": sorted(common),
            "semantic_direction_flips": flips}}
    json.dump(out, open(OUT / "seed_robustness_v2.json", "w"), indent=2)
    print(f"\nsaved -> {OUT/'seed_robustness_v2.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
