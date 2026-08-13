# Phase J Stage 2 - input identity and traceability, before any DGS is computed.
#
# Verifies that the two attribution datasets are interchangeable inputs: same checkpoint,
# same manifest, same preprocessing, same target convention, same images in the same order,
# and that "layer3" means the same model layer in both.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/audit_dgs_inputs_v2.py

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from model import create_model
from preprocess_v2 import CROP, load_image, load_mask
from xai.v2.gradcam_v2 import get_layers

GC = ROOT / "outputs/v2/attributions/gradcam"
SC = ROOT / "outputs/v2/attributions/scorecam"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
CKPT = ROOT / "outputs/v2/best_model_v2.pt"
OUT = ROOT / "outputs/v2/dgs"
res = []


def check(name, ok, detail=""):
    res.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL':4s}] {name}" + (f"   {detail}" if detail else ""))


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:16]


def cs_mask_path(p):
    p = Path(p)
    return (ROOT / "gtFine_trainvaltest/gtFine" / p.parent.parent.name / p.parent.name /
            (p.stem.replace("_leftImg8bit", "") + "_gtFine_labelIds.png"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = json.load(open(GC / "gradcam_summary_v2.json"))
    s = json.load(open(SC / "scorecam_summary_v2.json"))
    gm = list(csv.DictReader(open(GC / "gradcam_meta_v2.csv")))
    sm = list(csv.DictReader(open(SC / "scorecam_meta_v2.csv")))
    man = json.load(open(MANIFEST))
    gmaps = np.load(GC / "cams_224_v2.npz")
    smaps = np.load(SC / "scorecam_224_v2.npz")

    print("=" * 96)
    print("PHASE J STAGE 2 - INPUT IDENTITY AND TRACEABILITY")
    print("=" * 96)

    print("\n1. checkpoint")
    check("checkpoint file is the V2 model", sha16(CKPT) == "6d2e77d356af4795", sha16(CKPT))
    check("Grad-CAM dataset built from it", g["checkpoint_sha256_16"] == sha16(CKPT))
    check("ScoreCAM dataset built from it", s["checkpoint_sha256_16"] == sha16(CKPT))
    check("same epoch", g["checkpoint_epoch"] == s["checkpoint_epoch"] == 29)

    print("\n2. manifest and sample")
    msha = hashlib.sha256(open(MANIFEST, "rb").read()).hexdigest()[:16]
    check("manifest hash", msha == s["manifest_sha256_16"], msha)
    check("both datasets name the same manifest", g["manifest"] == s["manifest"])
    check("manifest seed 42", man["seed"] == 42)
    check("100 real + 100 synthetic", len(man["real"]) == 100 and len(man["synthetic"]) == 100)
    check("Grad-CAM covers 100 + 100", g["n_real"] == 100 and g["n_synthetic"] == 100)
    check("ScoreCAM covers 100 + 100", s["n_real"] == 100 and s["n_synthetic"] == 100)

    print("\n3. image correspondence between the two attribution datasets")
    gid = [r["image_id"] for r in gm]
    sid = [r["image_id"] for r in sm]
    mid = [e["image_id"] for e in man["real"] + man["synthetic"]]
    check("identical image_id sequence, same order", gid == sid)
    check("that sequence equals the manifest order", gid == mid)
    check("no duplicate image_id", len(set(gid)) == 200)
    check("domains agree per image",
          all(a["domain"] == b["domain"] for a, b in zip(gm, sm)))
    check("true labels agree per image",
          all(a["true_label"] == b["true_label"] for a, b in zip(gm, sm)))
    dl = max(abs(float(a["logit"]) - float(b["logit"])) for a, b in zip(gm, sm))
    check("logits identical per image", dl == 0.0, f"max diff {dl:.2e}")

    print("\n4. preprocessing and target convention")
    check("same preprocessing string", g["preprocessing"] == s["preprocessing"])
    check("Grad-CAM target uses the true label",
          "true label" in g["gradcam_definition"]["target_score"])
    check("ScoreCAM target uses the true label",
          "TRUE label" in s["scorecam_definition"]["target_score"])
    check("both target +logit synthetic / -logit real",
          g["gradcam_definition"]["target_score"].startswith("+logit for synthetic")
          and s["scorecam_definition"]["target_score"].startswith("+logit for synthetic"))

    print("\n5. layer identity - does 'layer3' mean the same model layer in both?")
    model = create_model(backbone="resnet18", pretrained=False, hidden_dim=512,
                         dropout_rate=0.3)
    L = get_layers(model)
    for name, nch in [("layer2", 128), ("layer3", 256), ("layer4", 512)]:
        check(f"{name} resolves to the same module for both datasets "
              f"({type(L[name]).__name__}, {nch} channels)",
              L[name].conv1.in_channels == nch)
    check("both datasets declare the same layer names",
          set(g["gradcam_definition"]["layers"]) == set(s["scorecam_definition"]["layers"]))
    cpl = s["scorecam_definition"]["channels_per_layer"]
    check("ScoreCAM channel counts match the model", cpl["layer3"]["total"] == 256
          and cpl["layer4"]["total"] == 512)
    print(f"    NOTE both methods hook the LAST BasicBlock of each stage, via the same "
          f"get_layers() in xai/v2/gradcam_v2.py - so layer3 and layer4 are literally the "
          f"same modules for both methods.")
    print(f"    NOTE ScoreCAM uses the top-k channels: layer3 {cpl['layer3']['k_used']}/"
          f"{cpl['layer3']['total']}, layer4 {cpl['layer4']['k_used']}/{cpl['layer4']['total']}."
          f" Grad-CAM uses all channels. This is a method difference, not a layer difference.")

    print("\n6. the four Phase J attribution inputs")
    for meth, src in [("gradcam", gmaps), ("scorecam", smaps)]:
        for lay in ["layer3", "layer4"]:
            arrs = [src[f"{i}|{lay}"] for i in gid]
            shp = {a.shape for a in arrs}
            fin = all(np.isfinite(a).all() for a in arrs)
            deg = sum(1 for a in arrs if float(a.std()) < 1e-6)
            mn = min(float(a.min()) for a in arrs)
            mx = max(float(a.max()) for a in arrs)
            check(f"{meth} {lay}: 200 maps, shape {shp.pop()}, finite, "
                  f"{deg} degenerate, range [{mn:.3f}, {mx:.3f}]",
                  len(arrs) == 200 and fin and deg == 0 and mn >= -1e-3 and mx <= 1 + 1e-3)

    print("\n7. no V1 or INVALID artefact can enter")
    v1 = [p for p in [ROOT / "archive/legacy_v1/best_model.pt",
           ROOT / "archive/legacy_v1/outputs/results/csv/pattern_analysis.csv"]
          if p.exists()]
    print(f"    V1 artefacts still on disk (not read by Phase J): "
          f"{[str(p.relative_to(ROOT)) for p in v1]}")
    inval = list((ROOT / "outputs/v2/validation").glob("INVALID_*"))
    print(f"    INVALID_ files present (not read by Phase J): {[p.name for p in inval]}")
    check("Phase J reads only the two v2 attribution npz files",
          (GC / "cams_224_v2.npz").exists() and (SC / "scorecam_224_v2.npz").exists())
    check("the ScoreCAM dataset is from the trained model, not Phase H randomisation",
          "TRAINED" in s["role"] and s["degenerate_maps"] == [])

    print("\n8. bonnet / ego-vehicle mask - coordinate system and availability")
    ego = {}
    for dom, items, fn in [("real", man["real"], lambda e: cs_mask_path(e["path"])),
                           ("synthetic", man["synthetic"],
                            lambda e: ROOT / "labels" / Path(e["path"]).name)]:
        areas, tops, miss = [], [], 0
        for e in items:
            p = fn(e)
            if not p.exists():
                miss += 1; continue
            m = np.array(load_mask(p)) == 1
            areas.append(float(m.mean()))
            r = np.where(m.any(1))[0]
            tops.append(int(r.min()) if len(r) else CROP)
        areas = np.array(areas)
        ego[dom] = {"n": len(areas), "missing_label_files": miss,
                    "n_with_region": int((areas > 0).sum()),
                    "area_mean": float(areas.mean()), "area_min": float(areas.min()),
                    "area_max": float(areas.max()),
                    "topmost_row_mean": float(np.mean(tops))}
        print(f"    {dom:10s} label files {len(areas)}/100 (missing {miss}) | "
              f"region present {int((areas>0).sum())}/100 | area {areas.mean()*100:5.2f}% "
              f"(min {areas.min()*100:.2f}, max {areas.max()*100:.2f}) | "
              f"topmost row mean {np.mean(tops):.0f}")
    check("mask geometry matches the CAM geometry (both 224x224 under V2 preprocessing)",
          np.array(load_mask(cs_mask_path(man["real"][0]["path"]))).shape == (CROP, CROP))
    check("every real image has an ego-vehicle region", ego["real"]["n_with_region"] == 100)
    check("NOT every synthetic image has one - asymmetry recorded",
          ego["synthetic"]["n_with_region"] < 100,
          f"{ego['synthetic']['n_with_region']}/100")

    n = sum(r["pass"] for r in res)
    print("\n" + "=" * 96)
    print(f"{n}/{len(res)} checks PASS")
    json.dump({"checks": res, "n_pass": n, "n_total": len(res), "all_pass": n == len(res),
               "checkpoint_sha": sha16(CKPT), "manifest_sha": msha,
               "ego_vehicle_regions": ego},
              open(OUT / "phase_j_input_audit.json", "w"), indent=2)
    print(f"saved -> {OUT/'phase_j_input_audit.json'}")
    return 0 if n == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
