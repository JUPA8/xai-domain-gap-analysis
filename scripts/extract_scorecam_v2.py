# Extract the V2 ScoreCAM attribution dataset.
#
# Purpose: give ScoreCAM an attribution dataset EQUIVALENT to the trusted Grad-CAM one, so
# that the Spatial DGS can be computed independently from both methods and the domain-gap
# conclusion can be tested for attribution-method sensitivity. Same manifest, same
# checkpoint, same preprocessing, same true-label target convention.
#
# THIS IS THE TRAINED MODEL. The Phase H sanity-check ScoreCAM outputs come from randomised
# models and are not an attribution dataset; they are not reused here.
#
# WHAT "RAW" MEANS FOR SCORECAM
#   Grad-CAM produces a CAM at the layer's own resolution which is then upsampled, so a raw
#   map exists. ScoreCAM does not: it is defined (Wang et al. 2020, eq. 3-5) as a weighted
#   sum of masks that have ALREADY been upsampled to the input size, so its native output is
#   224x224. Inventing a "raw" ScoreCAM by pooling the 224 map back down would store a
#   derived quantity as if it were the method's output.
#   What is stored instead is the 224 map (the method's actual output) plus the per-channel
#   WEIGHTS and the selected channel indices - the ScoreCAM analogue of Grad-CAM's alpha_k,
#   and everything needed to reconstruct the map from the activations.
#
# LAYERS. All three of the Grad-CAM dataset's layers are produced, so Phase J can compare
# like with like instead of inheriting a layer by accident:
#   layer2  128 channels, 28x28   k=128 => ALL channels, i.e. the exact method
#   layer3  256 channels, 14x14   k=128 => top 128 of 256 (50%)   <- Grad-CAM's Phase I layer
#   layer4  512 channels,  7x7    k=128 => top 128 of 512 (25%)   <- ScoreCAM's Phase I layer
# The top-k restriction is an approximation and its exact fraction is recorded per layer.
#
# Usage:
#   python scripts/extract_scorecam_v2.py --limit 3     # correctness gate
#   python scripts/extract_scorecam_v2.py               # full run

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
from xai.v2.gradcam_v2 import LAYERS, cam_stats, fuse
from xai.v2.methods_v2 import scorecam

OUT = ROOT / "outputs/v2/attributions/scorecam"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
CKPT = ROOT / "outputs/v2/best_model_v2.pt"
EXPECTED_SHA = "6d2e77d356af4795"      # the V2 checkpoint; guards against a V1 mix-in
K = 128
BATCH = 128


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="images per domain (0 = all)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    man = json.load(open(MANIFEST))
    items = man["real"] + man["synthetic"]
    if args.limit:
        items = man["real"][:args.limit] + man["synthetic"][:args.limit]

    assert sha16(CKPT) == EXPECTED_SHA, \
        f"checkpoint is not the V2 model: {sha16(CKPT)} != {EXPECTED_SHA}"

    dev = torch.device(args.device)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = create_model(backbone="resnet18", pretrained=False, hidden_dim=512,
                         dropout_rate=0.3)
    model.load_state_dict(ck["model_state_dict"])
    model = model.to(dev).eval()

    manifest_sha = hashlib.sha256(open(MANIFEST, "rb").read()).hexdigest()[:16]
    print(f"checkpoint : {CKPT.relative_to(ROOT)}  sha256[:16]={sha16(CKPT)}  "
          f"epoch {ck['epoch']+1}")
    print(f"manifest   : {MANIFEST.relative_to(ROOT)}  sha256[:16]={manifest_sha}  "
          f"seed {man['seed']}")
    print(f"device     : {dev}   layers {list(LAYERS)}   k={K}")
    print(f"images     : {len(items)}  ({sum(1 for i in items if i['label']==0)} real, "
          f"{sum(1 for i in items if i['label']==1)} synthetic)")

    rows, up_store, w_store = [], {}, {}
    degenerate, mismatches = [], []
    chan = {}
    t0 = time.time()

    for n, it in enumerate(items):
        x = load_image(ROOT / it["path"]).to(dev)
        with torch.no_grad():
            logit = float(model(x.unsqueeze(0))[0, 0])
        prob = float(torch.sigmoid(torch.tensor(logit)))
        pred = int(logit > 0)
        if pred != it["label"]:
            mismatches.append(it["image_id"])

        key = it["image_id"]
        maps = {}
        row = {"image_id": key, "path": it["path"], "domain": it["domain"],
               "city": it["city"] or "", "source_split": it["source_split"],
               "true_label": it["label"], "prediction": pred,
               "correct": int(pred == it["label"]),
               "logit": round(logit, 6), "probability_synthetic": round(prob, 10),
               "target_score": round(logit if it["label"] == 1 else -logit, 6)}

        for L in LAYERS:
            cam, parts = scorecam(model, x, it["label"], layer_name=L, k=K, batch=BATCH,
                                  return_parts=True)
            maps[L] = cam
            up_store[f"{key}|{L}"] = cam.astype(np.float16)
            w_store[f"{key}|{L}|weight"] = parts["weight"].astype(np.float32)
            w_store[f"{key}|{L}|channel_index"] = parts["channel_index"].astype(np.int16)
            chan[L] = (parts["n_channels_total"], parts["k_used"])
            if float(cam.std()) < 1e-10 or float(cam.max()) <= 0:
                degenerate.append(f"{key}|{L}")
            row[f"{L}_baseline_score"] = round(parts["baseline_score"], 6)
            row[f"{L}_weight_nonzero_frac"] = round(float((parts["weight"] > 0).mean()), 6)
            row[f"{L}_weight_max"] = round(float(parts["weight"].max()), 6)
            row[f"{L}_weight_sum"] = round(float(parts["weight"].sum()), 6)
            for k_, v in cam_stats(cam).items():
                row[f"{L}_map_{k_}"] = round(v, 8)

        fused = fuse(maps)                      # same fusion rule as the Grad-CAM dataset
        up_store[f"{key}|fused"] = fused.astype(np.float16)
        for k_, v in cam_stats(fused).items():
            row[f"fused_{k_}"] = round(v, 8)
        rows.append(row)

        if (n + 1) % 20 == 0 or n == 0:
            el = time.time() - t0
            print(f"  {n+1:4d}/{len(items)}  {key[:34]:36s} logit={logit:+8.3f}  "
                  f"{el/(n+1):.2f}s/img  eta {(len(items)-n-1)*el/(n+1)/60:.1f} min")

    dt = time.time() - t0
    print(f"\nprocessed {len(items)} images in {dt/60:.2f} min ({dt/len(items):.2f} s/image)")
    print(f"prediction mismatches : {len(mismatches)}  {mismatches if mismatches else ''}")
    print(f"degenerate maps       : {len(degenerate)}  {degenerate if degenerate else ''}")

    np.savez_compressed(out / "scorecam_224_v2.npz", **up_store)
    np.savez_compressed(out / "scorecam_weights_v2.npz", **w_store)
    with open(out / "scorecam_meta_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    json.dump({
        "version": "v2",
        "role": "trusted ScoreCAM attribution dataset from the TRAINED model; the Phase H "
                "randomised-model ScoreCAM outputs are sanity-check artefacts and are not "
                "used here",
        "checkpoint": str(CKPT.relative_to(ROOT)),
        "checkpoint_sha256_16": sha16(CKPT),
        "checkpoint_epoch": ck["epoch"] + 1,
        "preprocessing": "scripts/preprocess_v2.py (resize short side 224, centre crop 224)",
        "manifest": str(MANIFEST.relative_to(ROOT)),
        "manifest_sha256_16": manifest_sha,
        "manifest_seed": man["seed"],
        "scorecam_definition": {
            "reference": "Wang et al. 2020",
            "channel_mask": "activation channel upsampled bilinearly to 224, min-max "
                            "normalised to [0,1]",
            "channel_weight": "ReLU( score(x * mask) - score(baseline) )",
            "baseline": "zero tensor in normalised space = ImageNet mean colour, the same "
                        "reference input used by insertion/deletion and by IG",
            "cam": "ReLU( sum_k w_k * mask_k ), divided by its maximum",
            "target_score": "+logit for synthetic, -logit for real (TRUE label, not "
                            "prediction) - identical to the Grad-CAM dataset",
            "native_resolution": "224x224 - ScoreCAM sums already-upsampled masks, so there "
                                 "is no lower-resolution raw CAM to store",
            "layers": list(LAYERS),
            "k": K,
            "channels_per_layer": {L: {"total": chan[L][0], "k_used": chan[L][1],
                                       "fraction": round(chan[L][1] / chan[L][0], 4)}
                                   for L in LAYERS},
            "top_k_rule": "channels ranked by max activation; k=128 is the exact method at "
                          "layer2 (128 channels) and an approximation at layer3 (50%) and "
                          "layer4 (25%)",
            "fusion": "equal-weight mean of the three normalised maps, renormalised - the "
                      "same rule as the Grad-CAM dataset",
        },
        "n_images": len(items),
        "n_real": sum(1 for r in rows if r["true_label"] == 0),
        "n_synthetic": sum(1 for r in rows if r["true_label"] == 1),
        "prediction_mismatches": mismatches,
        "degenerate_maps": degenerate,
        "device": str(dev),
        "runtime_seconds": round(dt, 1),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "platform": platform.platform()},
        "outputs": {"maps_224": "scorecam_224_v2.npz",
                    "channel_weights": "scorecam_weights_v2.npz",
                    "metadata": "scorecam_meta_v2.csv"},
    }, open(out / "scorecam_summary_v2.json", "w"), indent=2)
    for f in ["scorecam_224_v2.npz", "scorecam_weights_v2.npz", "scorecam_meta_v2.csv",
              "scorecam_summary_v2.json"]:
        print(f"  saved -> {out/f}  ({(out/f).stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
