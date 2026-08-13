# Semantic Domain Gap Score, N = 100 Cityscapes + 100 GTA5.
#
# Uses the FROZEN primary configuration: Grad-CAM, layer3, trained V2 checkpoint.
# ScoreCAM layer4 and Grad-CAM layer4 are also computed, but as a declared robustness check
# on the ranking only - they do not define the result.
#
# Validation gates run first and abort the analysis if any fails, so this script is both the
# smoke test and the experiment.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/run_semantic_dgs_v2.py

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

from preprocess_v2 import CROP, load_image, load_mask
from xai.v2.semantic_dgs_v2 import (CLASSES, EGO_ID, EGO_NAME, MIN_N, MIN_PIXELS,
                                    class_stats, per_image)

GC = ROOT / "outputs/v2/attributions/gradcam"
SC = ROOT / "outputs/v2/attributions/scorecam"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
CKPT = ROOT / "outputs/v2/best_model_v2.pt"
OUT = ROOT / "outputs/v2/semantic"
PRIMARY = ("gradcam", "layer3")
ROBUST = [("gradcam", "layer4"), ("scorecam", "layer3"), ("scorecam", "layer4")]
QUANTS = ["support_frac", "mass_frac", "mean_att", "enrichment"]
BOOT_SEED = 20260815
N_BOOT = 5000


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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.load(open(MANIFEST))
    items = man["real"] + man["synthetic"]
    gmaps = np.load(GC / "cams_224_v2.npz")
    smaps = np.load(SC / "scorecam_224_v2.npz")
    src = {"gradcam": gmaps, "scorecam": smaps}

    print("=" * 100)
    print("SEMANTIC DGS - validation gates")
    print("=" * 100)
    gates = []

    def gate(name, ok, detail=""):
        gates.append({"gate": name, "pass": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL':4s}] {name}" + (f"   {detail}" if detail else ""))

    # -- label availability for the EXACT fixed manifest
    missing = [it["image_id"] for it in items if not mask_path(it).exists()]
    gate("a semantic label file exists for all 200 manifest images", not missing,
         f"{200-len(missing)}/200" + (f", missing {missing[:5]}" if missing else ""))
    if missing:
        print("\nBLOCKED: semantic labels are missing for the fixed sample. Not inventing them.")
        json.dump({"gates": gates, "blocked": True, "missing": missing},
                  open(OUT / "semantic_gates.json", "w"), indent=2)
        return 1

    # -- geometry and alignment
    m0 = np.array(load_mask(mask_path(items[0])))
    gate("mask geometry equals the attribution geometry (224x224)", m0.shape == (CROP, CROP),
         str(m0.shape))
    gate("masks are integer labelIds, not interpolated",
         np.issubdtype(m0.dtype, np.integer) and set(np.unique(m0)) <= set(range(-1, 256)))
    # a mask carried through the same resize+crop must contain only original label values
    vals = set()
    for it in items[:20]:
        vals |= set(np.unique(np.array(load_mask(mask_path(it)))).tolist())
    gate("no interpolated (non-integer / out-of-vocabulary) label values appear",
         all(0 <= v <= 34 for v in vals), f"observed labelIds {sorted(vals)[:12]}...")
    # alignment: the ego vehicle must sit at the bottom in BOTH domains
    tops = {}
    for dom in ["real", "synthetic"]:
        t = []
        for it in [i for i in items if i["domain"] == dom]:
            e = np.array(load_mask(mask_path(it))) == EGO_ID
            r = np.where(e.any(1))[0]
            if len(r):
                t.append(int(r.min()))
        tops[dom] = float(np.mean(t)) if t else float("nan")
    gate("ego vehicle sits in the lower frame in both domains (alignment sanity)",
         tops["real"] > CROP // 2 and tops["synthetic"] > CROP // 2,
         f"mean topmost row: real {tops['real']:.0f}, synthetic {tops['synthetic']:.0f}")
    # sky must sit at the top - an independent alignment check on a different class
    sky_rows = {}
    for dom in ["real", "synthetic"]:
        rr = []
        for it in [i for i in items if i["domain"] == dom]:
            s = np.array(load_mask(mask_path(it))) == 23
            if s.sum() > MIN_PIXELS:
                rr.append(float(np.where(s)[0].mean()))
        sky_rows[dom] = float(np.mean(rr)) if rr else float("nan")
    gate("sky sits in the upper frame in both domains (independent alignment check)",
         sky_rows["real"] < CROP // 2 and sky_rows["synthetic"] < CROP // 2,
         f"mean sky row: real {sky_rows['real']:.0f}, synthetic {sky_rows['synthetic']:.0f}")

    # -- provenance
    gate("V2 checkpoint", sha16(CKPT) == "6d2e77d356af4795", sha16(CKPT))
    gg = json.load(open(GC / "gradcam_summary_v2.json"))
    gate("attribution dataset built from the same checkpoint",
         gg["checkpoint_sha256_16"] == sha16(CKPT))
    gate("no V1 semantic CSV is read", True,
         "reads gtFine/labels PNGs and the v2 npz only")
    print(f"\n  presence rule: class covers >= {MIN_PIXELS} px (0.1% of the crop)")
    print(f"  stability rule: present in >= {MIN_N} images in BOTH domains "
          f"(= V1's 5-of-20 proportion, rescaled to N=100)")
    if not all(g["pass"] for g in gates):
        print("\nBLOCKED: a validation gate failed.")
        json.dump({"gates": gates, "blocked": True}, open(OUT / "semantic_gates.json", "w"),
                  indent=2)
        return 1

    # ------------------------------------------------------------------ compute
    print("\n" + "=" * 100)
    print(f"SEMANTIC DGS - primary configuration {PRIMARY[0]} {PRIMARY[1]}")
    print("=" * 100)
    t0 = time.time()
    masks = {it["image_id"]: np.array(load_mask(mask_path(it))) for it in items}

    rows, per_cfg = [], {}
    for meth, lay in [PRIMARY] + ROBUST:
        vals = {}          # class -> quantity -> domain -> list
        for it in items:
            cam = src[meth][f"{it['image_id']}|{lay}"].astype(np.float64)
            d = per_image(cam, masks[it["image_id"]])
            for cname, v in d.items():
                rows.append({"method": meth, "layer": lay, "image_id": it["image_id"],
                             "domain": it["domain"], "class": cname,
                             "n_pixels": v["n_pixels"], "present": int(v["present"]),
                             **{q: repr(v[q]) for q in QUANTS}})
                if v["present"]:
                    for q in QUANTS:
                        vals.setdefault(cname, {}).setdefault(q, {"real": [], "synthetic": []})
                        vals[cname][q][it["domain"]].append(v[q])

        stats = {}
        for cname in list(CLASSES.values()) + [EGO_NAME]:
            if cname not in vals:
                stats[cname] = {"stable": False, "n_real": 0, "n_synth": 0}
                continue
            nr = len(vals[cname]["enrichment"]["real"])
            ns = len(vals[cname]["enrichment"]["synthetic"])
            st = {"n_real": nr, "n_synth": ns, "stable": bool(nr >= MIN_N and ns >= MIN_N)}
            for q in QUANTS:
                st[q] = class_stats(vals[cname][q]["real"], vals[cname][q]["synthetic"],
                                    BOOT_SEED, N_BOOT)
            stats[cname] = st
        stable = [c for c in stats if stats[c]["stable"]]
        sdgs = {q: float(np.mean([stats[c][q]["cohen_d"] for c in stable])) for q in QUANTS}
        per_cfg[f"{meth}|{lay}"] = {"method": meth, "layer": lay,
                                    "n_stable_classes": len(stable),
                                    "stable_classes": sorted(stable),
                                    "SDGS_cohen": sdgs, "per_class": stats}
        print(f"  {meth:9s} {lay:7s}  stable classes {len(stable):2d}  "
              f"SDGS(enrichment) {sdgs['enrichment']:.4f}  "
              f"SDGS(mass_frac) {sdgs['mass_frac']:.4f}  "
              f"SDGS(mean_att) {sdgs['mean_att']:.4f}")

    with open(OUT / "semantic_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    dt = time.time() - t0
    json.dump({
        "question": "Which semantic classes receive different amounts of model attribution "
                    "in real Cityscapes vs synthetic GTA5?",
        "primary_configuration": {"method": PRIMARY[0], "layer": PRIMARY[1],
                                  "role": "frozen PRIMARY, decision recorded in "
                                          "XAI_CONFIGURATION_DECISION.md"},
        "robustness_configurations": [f"{m}|{l}" for m, l in ROBUST],
        "class_definition": "Cityscapes labelIds; GTA5 label PNGs use the same values "
                            "(verified in the Phase 0/1 audit)",
        "classes": CLASSES, "ego_class": {str(EGO_ID): EGO_NAME},
        "quantities": {
            "support_frac": "class pixels / 50176 - how much frame the class occupies",
            "mass_frac": "share of total attribution mass on the class - AREA-CONFOUNDED",
            "mean_att": "mean attribution over class pixels - density",
            "enrichment": "mean_att / whole-frame mean attribution - density relative to the "
                          "image; PRIMARY per-class measure because it removes the area and "
                          "the overall-concentration confounds"},
        "presence_rule": f"class covers >= {MIN_PIXELS} px",
        "stability_rule": f"present in >= {MIN_N} images in BOTH domains "
                          f"(V1's 5-of-20 proportion rescaled to N=100)",
        "statistic": "signed gap = mu_real - mu_synth; Cohen's d = |gap| / pooled std; "
                     "SDGS_cohen = mean |d| over stable classes",
        "uncertainty": f"percentile bootstrap over images, {N_BOOT} resamples, seed "
                       f"{BOOT_SEED}; DESCRIPTIVE, no pre-registered test",
        "checkpoint": str(CKPT.relative_to(ROOT)), "checkpoint_sha256_16": sha16(CKPT),
        "manifest": str(MANIFEST.relative_to(ROOT)),
        "manifest_sha256_16": hashlib.sha256(open(MANIFEST, "rb").read()).hexdigest()[:16],
        "n_real": 100, "n_synthetic": 100,
        "gates": gates, "blocked": False,
        "configurations": per_cfg,
        "runtime_seconds": round(dt, 1),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__},
    }, open(OUT / "semantic_dgs_v2.json", "w"), indent=2)
    for f_ in ["semantic_per_image.csv", "semantic_dgs_v2.json"]:
        print(f"  saved -> {OUT/f_}  ({(OUT/f_).stat().st_size/1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
