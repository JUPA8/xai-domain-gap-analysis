# Phase J Stage 3 - engineering / smoke validation of the Spatial DGS implementation.
#
# Run BEFORE the full 8-condition computation. Nothing here is tuned after seeing a result;
# every gate is a property the implementation must have regardless of the outcome.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/checks_spatial_dgs_v2.py

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_v2 import CROP, denormalize, load_image, load_mask
from xai.v2.spatial_dgs_v2 import (METRICS, dgs, edge_mask, metrics, pooled_std)

GC = ROOT / "outputs/v2/attributions/gradcam"
SC = ROOT / "outputs/v2/attributions/scorecam"
OUT = ROOT / "outputs/v2/dgs"
res = []


def check(name, ok, detail=""):
    res.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL':4s}] {name}" + (f"   {detail}" if detail else ""))


def ego(path, domain):
    if domain == "real":
        p = Path(path)
        q = (ROOT / "gtFine_trainvaltest/gtFine" / p.parent.parent.name / p.parent.name /
             (p.stem.replace("_leftImg8bit", "") + "_gtFine_labelIds.png"))
    else:
        q = ROOT / "labels" / Path(path).name
    return np.array(load_mask(q)) == 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    gmaps = np.load(GC / "cams_224_v2.npz")
    smaps = np.load(SC / "scorecam_224_v2.npz")

    print("=" * 96)
    print("PHASE J STAGE 3 - ENGINEERING / SMOKE VALIDATION")
    print("=" * 96)

    # ---------------------------------------------------------------- 1 synthetic fixtures
    print("\n1. metrics behave correctly on constructed maps (no real data involved)")
    uni = np.full((CROP, CROP), 0.5)
    ed = np.zeros((CROP, CROP), dtype=bool); ed[::8, :] = True
    m = metrics(uni, ed)
    check("uniform map: all four quadrant means equal",
          len({round(m[k], 12) for k in ["tl", "tr", "bl", "br"]}) == 1, f"{m['tl']:.4f}")
    check("uniform map: centre/border ratio is 1", abs(m["cb_ratio"] - 1) < 1e-6,
          f"{m['cb_ratio']:.8f}")
    check("uniform map: Gini is 0", abs(m["gini"]) < 1e-9, f"{m['gini']:.2e}")
    check("uniform map: entropies are log2(224) = maximum",
          abs(m["h_entropy"] - np.log2(CROP)) < 1e-9 and abs(m["v_entropy"] - np.log2(CROP)) < 1e-9,
          f"{m['h_entropy']:.6f} vs {np.log2(CROP):.6f}")
    check("uniform map: edge score is 1", abs(m["edge_score"] - 1) < 1e-6)

    spike = np.zeros((CROP, CROP)); spike[10, 10] = 1.0
    ms = metrics(spike, ed)
    check("single-pixel map: Gini near 1", ms["gini"] > 0.999, f"{ms['gini']:.6f}")
    check("single-pixel map: entropy is 0", abs(ms["h_entropy"]) < 1e-9)
    check("single-pixel map: mass lands in the top-left quadrant only",
          ms["tl"] > 0 and ms["tr"] == 0 and ms["bl"] == 0 and ms["br"] == 0)

    cen = np.zeros((CROP, CROP)); cen[56:168, 56:168] = 1.0
    check("centred block: centre/border ratio is large",
          metrics(cen, ed)["cb_ratio"] > 100, f"{metrics(cen, ed)['cb_ratio']:.1f}")
    bor = 1.0 - cen
    check("border block: centre/border ratio is ~0",
          metrics(bor, ed)["cb_ratio"] < 1e-6)

    # ---------------------------------------------------------------- 2 mask mechanics
    print("\n2. the keep-mask restricts exactly the intended region and nothing else")
    keep_all = np.ones((CROP, CROP), dtype=bool)
    a = metrics(uni, ed)
    b = metrics(uni, ed, keep_all)
    check("keep=None is identical to keep=all-True",
          all(abs(a[k] - b[k]) < 1e-12 for k in METRICS))

    bot = np.ones((CROP, CROP), dtype=bool); bot[174:] = False
    grad = np.tile(np.linspace(0, 1, CROP)[:, None], (1, CROP))    # increases downwards
    full, cut = metrics(grad, ed), metrics(grad, ed, bot)
    check("masking the bottom lowers the bottom quadrant means",
          cut["bl"] < full["bl"] and cut["br"] < full["br"],
          f"bl {full['bl']:.4f} -> {cut['bl']:.4f}")
    check("masking the bottom leaves the TOP quadrant means untouched",
          abs(cut["tl"] - full["tl"]) < 1e-12 and abs(cut["tr"] - full["tr"]) < 1e-12)
    check("a mask that removes nothing changes nothing",
          all(abs(metrics(grad, ed, np.ones((CROP, CROP), bool))[k] - full[k]) < 1e-12
              for k in METRICS))

    # a real ego mask must only ever touch the lower part of the frame
    r0 = man["real"][0]
    e0 = ego(r0["path"], "real")
    rows = np.where(e0.any(1))[0]
    check("real ego mask touches only the lower frame",
          rows.min() >= CROP // 2, f"rows {rows.min()}-{rows.max()}")
    check("ego mask is boolean and 224x224", e0.dtype == bool and e0.shape == (CROP, CROP))

    # ---------------------------------------------------------------- 3 real inputs
    print("\n3. real attribution inputs: shapes, finiteness, no missing or duplicate images")
    ids = [e["image_id"] for e in man["real"] + man["synthetic"]]
    check("200 image ids, no duplicates", len(ids) == 200 == len(set(ids)))
    for meth, src in [("gradcam", gmaps), ("scorecam", smaps)]:
        for lay in ["layer3", "layer4"]:
            miss = [i for i in ids if f"{i}|{lay}" not in src]
            arrs = [src[f"{i}|{lay}"] for i in ids if f"{i}|{lay}" in src]
            check(f"{meth} {lay}: no missing image, all (224,224), all finite, none degenerate",
                  not miss and all(a.shape == (CROP, CROP) for a in arrs)
                  and all(np.isfinite(a).all() for a in arrs)
                  and all(float(a.std()) > 1e-6 for a in arrs))

    # ---------------------------------------------------------------- 4 determinism
    print("\n4. determinism")
    img = load_image(ROOT / r0["path"])
    rgb = denormalize(img).permute(1, 2, 0).numpy()
    ee = edge_mask(rgb)
    cam = gmaps[f"{r0['image_id']}|layer3"].astype(np.float64)
    m1 = metrics(cam, ee, ~e0)
    m2 = metrics(cam, ee, ~e0)
    check("recomputing the same image gives bit-identical metrics",
          all(m1[k] == m2[k] for k in METRICS))
    check("edge mask is deterministic", np.array_equal(edge_mask(rgb), edge_mask(rgb)))
    check("edge mask is non-trivial", 0.01 < ee.mean() < 0.9, f"{ee.mean():.3f} of pixels")

    # ---------------------------------------------------------------- 5 include vs exclude
    print("\n5. included and excluded conditions use otherwise identical inputs")
    inc = metrics(cam, ee, np.ones((CROP, CROP), bool))
    exc = metrics(cam, ee, ~e0)
    diff = [k for k in METRICS if abs(inc[k] - exc[k]) > 1e-12]
    check("the two conditions differ (the mask does something)", len(diff) > 0,
          f"{len(diff)}/9 metrics change")
    check("upper-half quadrant metrics are unchanged by a bottom-only mask",
          abs(inc["tl"] - exc["tl"]) < 1e-12 and abs(inc["tr"] - exc["tr"]) < 1e-12)
    check("no NaN or Inf in either condition",
          all(np.isfinite(inc[k]) for k in METRICS) and all(np.isfinite(exc[k]) for k in METRICS))

    # ---------------------------------------------------------------- 6 aggregation
    print("\n6. per-image values aggregate back to the reported DGS")
    rr = [metrics(gmaps[f"{e['image_id']}|layer3"], ee) for e in man["real"][:20]]
    ss = [metrics(gmaps[f"{e['image_id']}|layer3"], ee) for e in man["synthetic"][:20]]
    D = dgs(rr, ss)
    man_d = []
    for k in METRICS:
        r = np.array([x[k] for x in rr]); s = np.array([x[k] for x in ss])
        man_d.append(abs(r.mean() - s.mean()) / pooled_std(r, s))
    check("DGS_cohen equals the mean of independently recomputed Cohen's d",
          abs(D["DGS_cohen"] - float(np.mean(man_d))) < 1e-12,
          f"{D['DGS_cohen']:.10f}")
    check("DGS_raw equals the mean of the per-metric gaps",
          abs(D["DGS_raw"] - float(np.mean([D["per_metric"][k]["gap"] for k in METRICS])))
          < 1e-12)
    check("all four DGS spellings are finite",
          all(np.isfinite(D[k]) for k in
              ["DGS_cohen", "DGS_raw", "DGS_snr_ratio", "DGS_snr_weighted"]))
    check("the two DGS_snr spellings genuinely differ (project defect is real)",
          abs(D["DGS_snr_ratio"] - D["DGS_snr_weighted"]) > 1e-6,
          f"ratio {D['DGS_snr_ratio']:.4f} vs weighted {D['DGS_snr_weighted']:.4f}")

    # pooled-std equivalence between the project's two spellings, at equal n
    r = np.random.default_rng(0).normal(size=100)
    s = np.random.default_rng(1).normal(size=100)
    alt = float(np.sqrt((r.std(ddof=1) ** 2 + s.std(ddof=1) ** 2) / 2))
    check("pooled std matches dgs_final.py's spelling at n_r = n_s",
          abs(pooled_std(r, s) - alt) < 1e-12, f"{pooled_std(r, s):.10f}")

    # ---------------------------------------------------------------- 7 CSV round-trip
    print("\n7. saved numbers reproduce the computed ones")
    p = OUT / "smoke_roundtrip.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id"] + METRICS)
        w.writeheader()
        for e, x in zip(man["real"][:20], rr):
            w.writerow({"image_id": e["image_id"], **{k: repr(x[k]) for k in METRICS}})
    back = [{k: float(r[k]) for k in METRICS} for r in csv.DictReader(open(p))]
    check("metrics survive a CSV round-trip exactly",
          all(back[i][k] == rr[i][k] for i in range(20) for k in METRICS))

    n = sum(r["pass"] for r in res)
    print("\n" + "=" * 96)
    print(f"{n}/{len(res)} gates PASS")
    json.dump({"gates": res, "n_pass": n, "n_total": len(res), "all_pass": n == len(res)},
              open(OUT / "phase_j_smoke_tests.json", "w"), indent=2)
    print(f"saved -> {OUT/'phase_j_smoke_tests.json'}")
    return 0 if n == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
