# Extract the V2 Grad-CAM attribution dataset.
#
# This produces the ONE trusted attribution dataset that every later phase (spatial metrics,
# layer analysis, semantic overlap, DGS, robustness) reads. Later phases must not recompute
# their own slightly different Grad-CAM.
#
# What is saved:
#   cams_raw_v2.npz    per-layer CAMs at their native resolution (28x28, 14x14, 7x7).
#                      Authoritative - everything else is derived from these.
#   cams_224_v2.npz    per-layer maps upsampled to 224 and max-normalised, plus the fused
#                      map. float16, which is ample for values in [0,1].
#   gradcam_meta_v2.csv  one row per image: identity, logit, prediction, CAM statistics.
#   gradcam_summary_v2.json  run-level provenance.
#
# Usage:
#   python scripts/extract_gradcam_v2.py --limit 5     # correctness gate
#   python scripts/extract_gradcam_v2.py --benchmark   # timing only
#   python scripts/extract_gradcam_v2.py               # full run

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

from model import create_model
from preprocess_v2 import CROP, load_image
from xai.v2.gradcam_v2 import LAYERS, cam_stats, fuse, gradcam, upsample_norm

OUT = ROOT / "outputs/v2/attributions/gradcam"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
CKPT = ROOT / "outputs/v2/best_model_v2.pt"


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:16]


def main():
    global CKPT
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="images per domain (0 = all)")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--ckpt", default=str(CKPT), help="additive: seed-robustness "
                    "runs point this at an alternative checkpoint; the default is "
                    "the frozen V2 model, so existing behaviour is unchanged")
    args = ap.parse_args()
    CKPT = Path(args.ckpt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    man = json.load(open(MANIFEST))
    items = man["real"] + man["synthetic"]
    if args.limit:
        items = man["real"][:args.limit] + man["synthetic"][:args.limit]

    # Grad-CAM needs gradients, so autocast/no_grad cannot be used; MPS gives little here
    # and CPU keeps the numbers bit-comparable with the audit. Default is cpu.
    dev = torch.device(args.device)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = create_model(backbone="resnet18", pretrained=False, hidden_dim=512,
                         dropout_rate=0.3)
    model.load_state_dict(ck["model_state_dict"])
    model = model.to(dev).eval()

    print(f"checkpoint : {CKPT.relative_to(ROOT)}  sha256[:16]={sha16(CKPT)}  "
          f"epoch {ck['epoch']+1}")
    print(f"device     : {dev}")
    print(f"images     : {len(items)}  ({sum(1 for i in items if i['label']==0)} real, "
          f"{sum(1 for i in items if i['label']==1)} synthetic)")

    rows, raw_store, up_store = [], {}, {}
    mismatches = []
    t0 = time.time()

    for n, it in enumerate(items):
        p = ROOT / it["path"]
        x = load_image(p).to(dev)
        cams, info = gradcam(model, x, label=it["label"])

        logit = info["logit"]
        prob = float(torch.sigmoid(torch.tensor(logit)))
        pred = int(logit > 0)
        if pred != it["label"]:
            mismatches.append(it["image_id"])

        ups = {L: upsample_norm(cams[L], CROP) for L in LAYERS}
        fused = fuse(ups)

        key = it["image_id"]
        for L in LAYERS:
            raw_store[f"{key}|{L}"] = cams[L].astype(np.float32)
            up_store[f"{key}|{L}"] = ups[L].astype(np.float16)
        up_store[f"{key}|fused"] = fused.astype(np.float16)

        row = {"image_id": key, "path": it["path"], "domain": it["domain"],
               "city": it["city"] or "", "source_split": it["source_split"],
               "true_label": it["label"], "prediction": pred,
               "correct": int(pred == it["label"]),
               "logit": round(logit, 6), "probability_synthetic": round(prob, 10),
               "target_score": info["target"]}
        for L in LAYERS:
            d = info["layers"][L]
            row[f"{L}_grad_abs_mean"] = round(d["grad_abs_mean"], 10)
            row[f"{L}_cam_raw_max"] = round(d["cam_max_raw"], 8)
            row[f"{L}_cam_nonzero_frac"] = round(d["cam_nonzero_frac"], 6)
            s = cam_stats(ups[L])
            for k, v in s.items():
                row[f"{L}_up_{k}"] = round(v, 8)
        for k, v in cam_stats(fused).items():
            row[f"fused_{k}"] = round(v, 8)
        rows.append(row)

        if (n + 1) % 20 == 0 or n == 0:
            el = time.time() - t0
            print(f"  {n+1:4d}/{len(items)}  {key[:34]:36s} logit={logit:+8.3f}  "
                  f"{el/(n+1):.2f}s/img  eta {(len(items)-n-1)*el/(n+1)/60:.1f} min")

    dt = time.time() - t0
    print(f"\nprocessed {len(items)} images in {dt/60:.2f} min ({dt/len(items):.2f} s/image)")
    if args.benchmark:
        print(f"projected for {2*man['n_per_domain']} images: "
              f"{dt/len(items)*2*man['n_per_domain']/60:.1f} min")
        return

    if mismatches:
        print(f"[WARNING] prediction != true label for {len(mismatches)} images: {mismatches}")
    else:
        print("all predictions match the true label")

    np.savez_compressed(out / "cams_raw_v2.npz", **raw_store)
    np.savez_compressed(out / "cams_224_v2.npz", **up_store)
    fields = list(rows[0].keys())
    with open(out / "gradcam_meta_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = {
        "version": "v2",
        "checkpoint": str(CKPT.relative_to(ROOT)),
        "checkpoint_sha256_16": sha16(CKPT),
        "checkpoint_epoch": ck["epoch"] + 1,
        "preprocessing": "scripts/preprocess_v2.py (resize short side 224, centre crop 224)",
        "manifest": str(MANIFEST.relative_to(ROOT)),
        "manifest_seed": man["seed"],
        "gradcam_definition": {
            "reference": "Selvaraju et al. 2017, eq. 1-2",
            "alpha_k": "spatial mean of d(target)/dA_k",
            "cam": "ReLU(sum_k alpha_k A_k)",
            "target_score": "+logit for synthetic, -logit for real (true label, not prediction)",
            "layers": list(LAYERS),
            "upsampling": "bilinear to 224, align_corners=False",
            "normalisation": "per-map division by its maximum",
            "fusion": "equal-weight mean of the three normalised maps, renormalised",
        },
        "n_images": len(items),
        "n_real": sum(1 for r in rows if r["true_label"] == 0),
        "n_synthetic": sum(1 for r in rows if r["true_label"] == 1),
        "prediction_mismatches": mismatches,
        "device": str(dev),
        "runtime_seconds": round(dt, 1),
        "environment": {"python": platform.python_version(),
                        "torch": torch.__version__,
                        "numpy": np.__version__,
                        "platform": platform.platform()},
        "outputs": {"raw_cams": "cams_raw_v2.npz", "upsampled_cams": "cams_224_v2.npz",
                    "metadata": "gradcam_meta_v2.csv"},
    }
    json.dump(summary, open(out / "gradcam_summary_v2.json", "w"), indent=2)
    for f in ["cams_raw_v2.npz", "cams_224_v2.npz", "gradcam_meta_v2.csv",
              "gradcam_summary_v2.json"]:
        print(f"  saved -> {out/f}  ({(out/f).stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
