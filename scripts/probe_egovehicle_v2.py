# Is the classifier using the ego-vehicle hood?
#
# Figure C showed a tight hot spot at the bottom centre of the Cityscapes mean attribution
# map. Every Cityscapes image contains the same car bonnet with a Mercedes emblem, because
# the whole dataset was recorded from one vehicle. GTA5 images contain a different bonnet.
# If the classifier keys on that, the "domain gap" it measures is a property of the camera
# rig, not of rendering - a Clever Hans cue in the sense of Lapuschkin et al. (2019).
#
# The V1 224-centre crop cut the bonnet off entirely; the V2 geometry keeps the full height,
# so this question only arises now and must be answered before any DGS is built.
#
# Three measurements:
#   A  where is the ego vehicle, objectively (Cityscapes labels it as class 1)
#   B  how much attention mass falls on it, relative to its area
#   C  occlusion: does accuracy survive if the bottom of the image is removed
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/probe_egovehicle_v2.py

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data_v2 import load_splits
from model import create_model
from preprocess_v2 import CROP, load_image, load_mask

G = ROOT / "outputs/v2/attributions/gradcam"
OUT = ROOT / "outputs/v2"
EGO_ID = 1          # Cityscapes labelId 1 = "ego vehicle"


def cs_mask_path(p):
    return (ROOT / "gtFine_trainvaltest/gtFine" / p.parent.parent.name / p.parent.name /
            (p.stem.replace("_leftImg8bit", "") + "_gtFine_labelIds.png"))


def main():
    model_ck = torch.load(OUT / "best_model_v2.pt", map_location="cpu", weights_only=False)
    model = create_model(backbone="resnet18", pretrained=False, hidden_dim=512,
                         dropout_rate=0.3)
    model.load_state_dict(model_ck["model_state_dict"])
    model.eval()

    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    up = np.load(G / "cams_224_v2.npz")
    report = {}

    # ---------------------------------------------------------------- A
    print("=" * 84)
    print("A. WHERE IS THE EGO VEHICLE?  (Cityscapes labelId 1, under V2 geometry)")
    print("=" * 84)
    ego_masks, areas, tops = {}, [], []
    for r in man["real"]:
        m = np.array(load_mask(cs_mask_path(ROOT / r["path"])))
        e = (m == EGO_ID)
        ego_masks[r["image_id"]] = e
        areas.append(e.mean())
        rows = np.where(e.any(1))[0]
        tops.append(int(rows.min()) if len(rows) else CROP)
    areas = np.array(areas)
    print(f"  images with an ego-vehicle region : {int((areas>0).sum())}/100")
    print(f"  mean area share                   : {areas.mean()*100:.1f}% of the crop")
    print(f"  topmost ego-vehicle row           : median {int(np.median(tops))}, "
          f"min {min(tops)}, max {max(tops)}  (image is {CROP} rows)")
    report["ego_area_share_mean"] = float(areas.mean())
    report["ego_top_row_median"] = int(np.median(tops))

    # ---------------------------------------------------------------- B
    print("\n" + "=" * 84)
    print("B. HOW MUCH ATTENTION FALLS ON IT?")
    print("=" * 84)
    print("  ratio = (share of attention mass on the ego vehicle) / (its share of pixels)")
    print("  1.0 would mean the model treats it like any other region.\n")
    for L in ["layer2", "layer3", "layer4", "fused"]:
        ratios = []
        for r in man["real"]:
            e = ego_masks[r["image_id"]]
            if e.sum() == 0:
                continue
            a = up[f"{r['image_id']}|{L}"].astype(np.float32)
            ratios.append((a[e].sum() / a.sum()) / e.mean())
        ratios = np.array(ratios)
        report[f"ego_attention_ratio_{L}"] = float(ratios.mean())
        print(f"  {L:7s} mean ratio {ratios.mean():5.2f}   median {np.median(ratios):5.2f}   "
              f"images above 1.5x: {int((ratios>1.5).sum())}/{len(ratios)}")

    # ---------------------------------------------------------------- C
    print("\n" + "=" * 84)
    print("C. OCCLUSION — does the classifier still work without the bottom of the image?")
    print("=" * 84)
    print("  Occluded pixels are set to 0 after normalisation, i.e. the ImageNet mean")
    print("  colour, so no new edge content is introduced beyond the boundary itself.\n")
    splits = load_splits()
    test = splits["test"]

    def accuracy(mod):
        logits, labels = [], []
        for i in range(0, len(test), 25):
            xs = []
            for p, l in test[i:i + 25]:
                x = load_image(p).clone()
                mod(x)
                xs.append(x)
                labels.append(l)
            with torch.no_grad():
                logits.append(model(torch.stack(xs)).squeeze(1))
        lg = torch.cat(logits).numpy()
        y = np.array(labels, float)
        return float((((lg > 0).astype(float)) == y).mean()), float(np.abs(lg).mean()), lg, y

    conds = [("none (reference)", lambda x: None)]
    for k in (28, 56, 84, 112):
        conds.append((f"bottom {k} rows removed ({k/CROP*100:.0f}%)",
                      lambda x, k=k: x[:, CROP - k:, :].zero_()))
    for k in (28, 56):
        conds.append((f"top {k} rows removed (control)",
                      lambda x, k=k: x[:, :k, :].zero_()))

    print(f"  {'condition':38s} {'test acc':>9} {'real':>7} {'synth':>7} {'mean |logit|':>13}")
    occ = {}
    for name, fn in conds:
        acc, mabs, lg, y = accuracy(fn)
        ra = float((((lg[y == 0] > 0).astype(float)) == 0).mean())
        sa = float((((lg[y == 1] > 0).astype(float)) == 1).mean())
        occ[name] = {"accuracy": acc, "real_acc": ra, "synth_acc": sa, "mean_abs_logit": mabs}
        print(f"  {name:38s} {acc:9.4f} {ra:7.3f} {sa:7.3f} {mabs:13.2f}")
    report["occlusion"] = occ

    json.dump(report, open(OUT / "egovehicle_probe_v2.json", "w"), indent=2)
    print(f"\nsaved -> {OUT/'egovehicle_probe_v2.json'}")


if __name__ == "__main__":
    main()
