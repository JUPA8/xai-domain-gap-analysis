# Phase J - Spatial Domain Gap Score for all eight conditions.
#
#   2 methods (Grad-CAM, ScoreCAM) x 2 layers (layer3, layer4) x 2 bonnet conditions
#
# The DGS formula is imported unchanged from xai/v2/spatial_dgs_v2.py, which reconstructs the
# existing project definition. No metric, aggregation rule, sample, checkpoint, preprocessing
# or target convention is altered here.
#
# Method, layer and bonnet condition stay separately traceable in every output row. Nothing
# is averaged across methods or across layers.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/run_spatial_dgs_v2.py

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

from preprocess_v2 import CROP, denormalize, load_image, load_mask
from xai.v2.spatial_dgs_v2 import METRICS, dgs, edge_mask, metrics

GC = ROOT / "outputs/v2/attributions/gradcam"
SC = ROOT / "outputs/v2/attributions/scorecam"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
CKPT = ROOT / "outputs/v2/best_model_v2.pt"
OUT = ROOT / "outputs/v2/dgs"
METHODS = ["gradcam", "scorecam"]
LAYERS = ["layer3", "layer4"]
BONNET = ["included", "excluded"]
EGO_ID = 1


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:16]


def ego_mask(path, domain):
    """Cityscapes labelId 1, per image, in BOTH domains (student decision 2026-08-12)."""
    if domain == "real":
        p = Path(path)
        q = (ROOT / "gtFine_trainvaltest/gtFine" / p.parent.parent.name / p.parent.name /
             (p.stem.replace("_leftImg8bit", "") + "_gtFine_labelIds.png"))
    else:
        q = ROOT / "labels" / Path(path).name
    return np.array(load_mask(q)) == EGO_ID


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.load(open(MANIFEST))
    items = man["real"] + man["synthetic"]
    gmaps = np.load(GC / "cams_224_v2.npz")
    smaps = np.load(SC / "scorecam_224_v2.npz")
    src = {"gradcam": gmaps, "scorecam": smaps}

    fp = hashlib.sha256(json.dumps({
        "phase": "J", "methods": METHODS, "layers": LAYERS, "bonnet": BONNET,
        "metrics": METRICS, "primary": "DGS_cohen",
        "bonnet_rule": "per-image labelId 1 in BOTH domains",
        "renormalise_after_mask": False,
        "checkpoint_sha": sha16(CKPT),
        "manifest_sha": hashlib.sha256(open(MANIFEST, "rb").read()).hexdigest()[:16],
        "images": [i["image_id"] for i in items]}, sort_keys=True).encode()).hexdigest()[:16]

    print(f"Phase J  {len(METHODS)} methods x {len(LAYERS)} layers x {len(BONNET)} bonnet "
          f"conditions = {len(METHODS)*len(LAYERS)*len(BONNET)} conditions")
    print(f"images            : {len(items)} (100 real + 100 synthetic), identical for every condition")
    print(f"config fingerprint: {fp}")
    print(f"checkpoint sha    : {sha16(CKPT)}")

    # per-image inputs that do NOT depend on method/layer/bonnet - computed once
    t0 = time.time()
    edges, keeps, ego_area = {}, {}, {}
    for n, it in enumerate(items):
        rgb = denormalize(load_image(ROOT / it["path"])).permute(1, 2, 0).numpy()
        edges[it["image_id"]] = edge_mask(rgb)
        e = ego_mask(it["path"], it["domain"])
        keeps[it["image_id"]] = ~e
        ego_area[it["image_id"]] = float(e.mean())
        if (n + 1) % 50 == 0:
            print(f"  edge/ego masks {n+1}/{len(items)}  {time.time()-t0:.0f}s")

    rows, results = [], {}
    for meth in METHODS:
        for lay in LAYERS:
            for bon in BONNET:
                per_dom = {"real": [], "synthetic": []}
                for it in items:
                    cam = src[meth][f"{it['image_id']}|{lay}"].astype(np.float64)
                    keep = None if bon == "included" else keeps[it["image_id"]]
                    m = metrics(cam, edges[it["image_id"]], keep)
                    per_dom[it["domain"]].append(m)
                    rows.append({"method": meth, "layer": lay, "bonnet": bon,
                                 "image_id": it["image_id"], "domain": it["domain"],
                                 "ego_area_frac": round(ego_area[it["image_id"]], 6),
                                 "kept_frac": round(1.0 if bon == "included"
                                                    else float(keeps[it["image_id"]].mean()), 6),
                                 **{k: repr(m[k]) for k in METRICS}})
                D = dgs(per_dom["real"], per_dom["synthetic"])
                key = f"{meth}|{lay}|{bon}"
                results[key] = {"method": meth, "layer": lay, "bonnet": bon,
                                "n_real": len(per_dom["real"]),
                                "n_synth": len(per_dom["synthetic"]), **D}
                print(f"  {key:34s} DGS_cohen {D['DGS_cohen']:.4f}   raw {D['DGS_raw']:.4f}   "
                      f"snr_ratio {D['DGS_snr_ratio']:.4f}   snr_weighted {D['DGS_snr_weighted']:.4f}")

    # ---------------------------------------------------------------- audits
    vals = np.array([float(r[k]) for r in rows for k in METRICS])
    audit = {"n_rows": len(rows),
             "expected_rows": len(items) * len(METHODS) * len(LAYERS) * len(BONNET),
             "n_nan": int(np.isnan(vals).sum()), "n_inf": int(np.isinf(vals).sum()),
             "n_unique_images": len({r["image_id"] for r in rows}),
             "missing_images": sorted({i["image_id"] for i in items}
                                      - {r["image_id"] for r in rows}),
             "degenerate_maps": 0}
    for meth in METHODS:
        for lay in LAYERS:
            audit["degenerate_maps"] += sum(
                1 for it in items if float(src[meth][f"{it['image_id']}|{lay}"].std()) < 1e-6)
    print(f"\n  rows {audit['n_rows']} (expected {audit['expected_rows']}), "
          f"NaN {audit['n_nan']}, Inf {audit['n_inf']}, "
          f"missing images {len(audit['missing_images'])}, "
          f"degenerate maps {audit['degenerate_maps']}")

    with open(OUT / "phase_j_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    dt = time.time() - t0
    json.dump({
        "phase": "J - Spatial DGS robustness across method, layer and bonnet condition",
        "definition_source": "xai/v2/spatial_dgs_v2.py (reconstructed from "
                             "xai/analysis/pattern_analysis.py and dgs_final.py; unchanged)",
        "primary_score": "DGS_cohen = mean over 9 metrics of |mu_r - mu_s| / pooled_std",
        "secondary_scores": ["DGS_raw", "DGS_snr_ratio (dgs_final.py spelling)",
                             "DGS_snr_weighted (dgs.py spelling)"],
        "snr_note": "the project defines DGS_snr two incompatible ways under one name; both "
                    "are reported under distinct names rather than one being chosen silently",
        "bonnet_rule": "ego vehicle = labelId 1, taken PER IMAGE in BOTH domains "
                       "(Cityscapes gtFine and GTA5 label PNGs use the same convention)",
        "renormalise_after_mask": False,
        "masking_rule": "the mask restricts the SUPPORT of every metric; the map values "
                        "themselves are untouched",
        "config_fingerprint": fp,
        "checkpoint": str(CKPT.relative_to(ROOT)), "checkpoint_sha256_16": sha16(CKPT),
        "manifest": str(MANIFEST.relative_to(ROOT)),
        "manifest_sha256_16": hashlib.sha256(open(MANIFEST, "rb").read()).hexdigest()[:16],
        "manifest_seed": man["seed"],
        "attribution_datasets": {
            "gradcam": {"file": "outputs/v2/attributions/gradcam/cams_224_v2.npz",
                        "summary": "gradcam_summary_v2.json"},
            "scorecam": {"file": "outputs/v2/attributions/scorecam/scorecam_224_v2.npz",
                         "summary": "scorecam_summary_v2.json"}},
        "n_real": 100, "n_synthetic": 100,
        "conditions": results, "audit": audit,
        "runtime_seconds": round(dt, 1),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__},
    }, open(OUT / "phase_j_dgs.json", "w"), indent=2)
    print(f"  runtime {dt/60:.2f} min")
    for f_ in ["phase_j_per_image.csv", "phase_j_dgs.json"]:
        print(f"  saved -> {OUT/f_}  ({(OUT/f_).stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
