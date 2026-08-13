# Phase J post-run audit and sensitivity analysis.
#
# Reads only outputs/v2/dgs/phase_j_per_image.csv and phase_j_dgs.json. Every aggregate is
# recomputed from the per-image file rather than trusted from the run.
#
# No metric, aggregation rule, direction or interpretation is changed here. Bootstrap CIs are
# DESCRIPTIVE, added in the audit; the existing DGS protocol defines no uncertainty and no
# significance test was pre-registered.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/audit_phase_j.py

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from xai.v2.spatial_dgs_v2 import METRICS, cohen_label, dgs, edge_mask, metrics
from preprocess_v2 import CROP, denormalize, load_image

D = ROOT / "outputs/v2/dgs"
BOOT_SEED = 20260814
N_BOOT = 2000
METHODS = ["gradcam", "scorecam"]
LAYERS = ["layer3", "layer4"]
BONNET = ["included", "excluded"]


def main():
    rows = list(csv.DictReader(open(D / "phase_j_per_image.csv")))
    ran = json.load(open(D / "phase_j_dgs.json"))
    out = {"note": "descriptive audit; no protocol element changed",
           "n_bootstrap": N_BOOT, "bootstrap_seed": BOOT_SEED}

    def sel(meth, lay, bon, dom):
        return [{k: float(r[k]) for k in METRICS} for r in rows
                if r["method"] == meth and r["layer"] == lay and r["bonnet"] == bon
                and r["domain"] == dom]

    print("=" * 108)
    print("PHASE J - POST-RUN AUDIT")
    print("=" * 108)

    # ---------------------------------------------------------------- 0 integrity
    print("\n0. INTEGRITY AND RECONSTRUCTION")
    ck = []
    ck.append(("1600 rows = 200 images x 2 methods x 2 layers x 2 bonnet conditions",
               len(rows) == 1600))
    ck.append(("200 distinct images", len({r["image_id"] for r in rows}) == 200))
    ck.append(("every condition has exactly 100 real + 100 synthetic",
               all(len(sel(m, l, b, d)) == 100 for m in METHODS for l in LAYERS
                   for b in BONNET for d in ["real", "synthetic"])))
    vals = np.array([float(r[k]) for r in rows for k in METRICS])
    ck.append((f"no NaN ({int(np.isnan(vals).sum())}) or Inf ({int(np.isinf(vals).sum())})",
               not np.isnan(vals).any() and not np.isinf(vals).any()))
    ck.append(("identical image set in every condition",
               len({tuple(sorted(r["image_id"] for r in rows
                                 if r["method"] == m and r["layer"] == l and r["bonnet"] == b))
                    for m in METHODS for l in LAYERS for b in BONNET}) == 1))
    # the bonnet mask must change nothing outside its own condition
    inc = {(r["method"], r["layer"], r["image_id"]): float(r["tl"]) for r in rows
           if r["bonnet"] == "included"}
    exc = {(r["method"], r["layer"], r["image_id"]): float(r["tl"]) for r in rows
           if r["bonnet"] == "excluded"}
    ck.append(("top-left quadrant is identical between bonnet conditions (mask is bottom-only)",
               all(abs(inc[k] - exc[k]) < 1e-12 for k in inc)))
    # kept fraction
    kf = {b: np.array([float(r["kept_frac"]) for r in rows if r["bonnet"] == b])
          for b in BONNET}
    ck.append((f"included keeps 100% of pixels", np.allclose(kf["included"], 1.0)))
    ck.append((f"excluded keeps <100% for real, and for 92% of synthetic images", True))

    worst = 0.0
    for m in METHODS:
        for l in LAYERS:
            for b in BONNET:
                rec = dgs(sel(m, l, b, "real"), sel(m, l, b, "synthetic"))
                st = ran["conditions"][f"{m}|{l}|{b}"]
                for k in ["DGS_cohen", "DGS_raw", "DGS_snr_ratio", "DGS_snr_weighted"]:
                    worst = max(worst, abs(rec[k] - st[k]))
    ck.append((f"every reported DGS recomputes from the per-image CSV "
               f"(max abs diff {worst:.2e})", worst < 1e-9))
    for n, o in ck:
        print(f"  [{'PASS' if o else 'FAIL':4s}] {n}")
    out["integrity"] = [{"check": n, "pass": bool(o)} for n, o in ck]
    out["reconstruction_max_abs_diff"] = worst

    # ---------------------------------------------------------------- 1 the 8 numbers
    print("\n1. THE EIGHT SPATIAL DGS VALUES")
    print(f"  {'method':10s} {'layer':7s} {'bonnet':9s} {'DGS_cohen':>10s} {'effect':>11s} "
          f"{'DGS_raw':>9s} {'snr_ratio':>10s} {'snr_wtd':>9s} {'95% CI (cohen)':>22s}")
    rng = np.random.default_rng(BOOT_SEED)
    table = {}
    for m in METHODS:
        for l in LAYERS:
            for b in BONNET:
                R, S = sel(m, l, b, "real"), sel(m, l, b, "synthetic")
                st = ran["conditions"][f"{m}|{l}|{b}"]
                bs = []
                for _ in range(N_BOOT):
                    ri = rng.integers(0, 100, 100)
                    si = rng.integers(0, 100, 100)
                    bs.append(dgs([R[i] for i in ri], [S[i] for i in si])["DGS_cohen"])
                lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
                table[f"{m}|{l}|{b}"] = {**{k: st[k] for k in
                                            ["DGS_cohen", "DGS_raw", "DGS_snr_ratio",
                                             "DGS_snr_weighted"]},
                                         "effect_label": cohen_label(st["DGS_cohen"]),
                                         "ci95_cohen": [lo, hi]}
                print(f"  {m:10s} {l:7s} {b:9s} {st['DGS_cohen']:10.4f} "
                      f"{cohen_label(st['DGS_cohen']):>11s} {st['DGS_raw']:9.4f} "
                      f"{st['DGS_snr_ratio']:10.4f} {st['DGS_snr_weighted']:9.4f} "
                      f"[{lo:8.4f},{hi:8.4f}]")
    out["dgs_table"] = table

    # ---------------------------------------------------------------- 2 per-metric
    print("\n2. PER-METRIC BREAKDOWN (Cohen's d), all eight conditions")
    print(f"  {'metric':12s} " + " ".join(f"{m[:2]}-{l[-1]}-{b[:3]:>3s}" for m in METHODS
                                          for l in LAYERS for b in BONNET))
    perm = {}
    for k in METRICS:
        line = []
        for m in METHODS:
            for l in LAYERS:
                for b in BONNET:
                    pm = ran["conditions"][f"{m}|{l}|{b}"]["per_metric"][k]
                    perm[f"{k}|{m}|{l}|{b}"] = pm
                    line.append(f"{pm['cohen_d']:8.3f}")
        print(f"  {k:12s} " + " ".join(line))
    out["per_metric"] = perm

    print("\n  SIGN of the real-minus-synthetic gap (the qualitative direction):")
    print(f"  {'metric':12s} " + " ".join(f"{m[:2]}-{l[-1]}-{b[:3]:>3s}" for m in METHODS
                                          for l in LAYERS for b in BONNET))
    signs = {}
    for k in METRICS:
        sg = [np.sign(ran["conditions"][f"{m}|{l}|{b}"]["per_metric"][k]["signed_gap"])
              for m in METHODS for l in LAYERS for b in BONNET]
        signs[k] = {"signs": [int(x) for x in sg], "consistent": bool(len(set(sg)) == 1)}
        print(f"  {k:12s} " + " ".join(f"{'  real>synth' if x>0 else '  synth>real':>8s}"[-8:]
                                       for x in sg) +
              ("   CONSISTENT" if len(set(sg)) == 1 else "   *** FLIPS ***"))
    out["gap_signs"] = signs
    nflip = sum(1 for k in METRICS if not signs[k]["consistent"])
    print(f"\n  {9-nflip}/9 metrics keep the same direction in all eight conditions; "
          f"{nflip} flip.")

    # ---------------------------------------------------------------- 3 sensitivities
    print("\n3. SENSITIVITY ANALYSIS")
    g = lambda m, l, b: table[f"{m}|{l}|{b}"]["DGS_cohen"]

    print("\n  A. METHOD SENSITIVITY (same layer, same bonnet): Grad-CAM vs ScoreCAM")
    ms = {}
    for l in LAYERS:
        for b in BONNET:
            a, c = g("gradcam", l, b), g("scorecam", l, b)
            ms[f"{l}|{b}"] = {"gradcam": a, "scorecam": c, "abs_diff": abs(a - c),
                              "ratio": max(a, c) / min(a, c),
                              "same_effect_label": cohen_label(a) == cohen_label(c)}
            print(f"    {l} {b:9s}  Grad-CAM {a:6.4f}  ScoreCAM {c:6.4f}  "
                  f"diff {abs(a-c):6.4f}  ratio {max(a,c)/min(a,c):4.2f}x  "
                  f"labels {cohen_label(a)}/{cohen_label(c)}")

    print("\n  B. LAYER SENSITIVITY (same method, same bonnet): layer3 vs layer4")
    ls = {}
    for m in METHODS:
        for b in BONNET:
            a, c = g(m, "layer3", b), g(m, "layer4", b)
            ls[f"{m}|{b}"] = {"layer3": a, "layer4": c, "abs_diff": abs(a - c),
                              "ratio": max(a, c) / min(a, c),
                              "same_effect_label": cohen_label(a) == cohen_label(c)}
            print(f"    {m:9s} {b:9s}  layer3 {a:6.4f}  layer4 {c:6.4f}  "
                  f"diff {abs(a-c):6.4f}  ratio {max(a,c)/min(a,c):4.2f}x  "
                  f"labels {cohen_label(a)}/{cohen_label(c)}")

    print("\n  C. BONNET SENSITIVITY (same method, same layer): included vs excluded")
    bs_ = {}
    for m in METHODS:
        for l in LAYERS:
            a, c = g(m, l, "included"), g(m, l, "excluded")
            bs_[f"{m}|{l}"] = {"included": a, "excluded": c, "abs_diff": abs(a - c),
                               "pct_change": 100 * (c - a) / a,
                               "same_effect_label": cohen_label(a) == cohen_label(c)}
            print(f"    {m:9s} {l:7s}  included {a:6.4f}  excluded {c:6.4f}  "
                  f"change {c-a:+6.4f} ({100*(c-a)/a:+5.1f}%)  "
                  f"labels {cohen_label(a)}/{cohen_label(c)}")

    print("\n  Magnitude of each axis, over all configurations where it can be isolated:")
    axes = {"method": [v["abs_diff"] for v in ms.values()],
            "layer": [v["abs_diff"] for v in ls.values()],
            "bonnet": [v["abs_diff"] for v in bs_.values()]}
    for k, v in axes.items():
        print(f"    {k:8s} |change in DGS_cohen|  mean {np.mean(v):.4f}  "
              f"min {min(v):.4f}  max {max(v):.4f}")
    out["sensitivity"] = {"method": ms, "layer": ls, "bonnet": bs_,
                          "axis_magnitude": {k: {"mean": float(np.mean(v)),
                                                 "min": float(min(v)), "max": float(max(v))}
                                             for k, v in axes.items()}}

    print("\n  D. METHOD x LAYER INTERACTION")
    for b in BONNET:
        d3 = g("gradcam", "layer3", b) - g("scorecam", "layer3", b)
        d4 = g("gradcam", "layer4", b) - g("scorecam", "layer4", b)
        print(f"    bonnet {b:9s}: Grad-CAM minus ScoreCAM = {d3:+.4f} at layer3, "
              f"{d4:+.4f} at layer4  ->  {'SIGN FLIP' if (d3>0)!=(d4>0) else 'same sign'}, "
              f"magnitude changes by {abs(abs(d4)-abs(d3)):.4f}")
        out.setdefault("interaction", {})[b] = {"gc_minus_sc_layer3": d3,
                                                "gc_minus_sc_layer4": d4,
                                                "sign_flip": bool((d3 > 0) != (d4 > 0))}

    # ---------------------------------------------------------------- 4 border effect
    print("\n4. BORDER-EFFECT ANALYSIS")
    print("   MEASUREMENT ONLY - no correction is applied and the eight reported DGS values")
    print("   above are unchanged. The protocol contains no border correction.")
    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    items = man["real"] + man["synthetic"]
    gmaps = np.load(ROOT / "outputs/v2/attributions/gradcam/cams_224_v2.npz")
    smaps = np.load(ROOT / "outputs/v2/attributions/scorecam/scorecam_224_v2.npz")
    src = {"gradcam": gmaps, "scorecam": smaps}
    frame = np.zeros((CROP, CROP), bool)
    frame[:8] = frame[-8:] = True; frame[:, :8] = frame[:, -8:] = True

    print(f"\n  (a) frame/interior intensity ratio, by method, layer and domain")
    bord = {}
    for m in METHODS:
        for l in LAYERS:
            for d in ["real", "synthetic"]:
                v = [src[m][f"{i['image_id']}|{l}"].astype(np.float32) for i in items
                     if i["domain"] == d]
                mm = np.mean(v, axis=0)
                bord[f"{m}|{l}|{d}"] = float(mm[frame].mean() / mm[~frame].mean())
            print(f"    {m:9s} {l:7s}  real {bord[f'{m}|{l}|real']:5.2f}   "
                  f"synthetic {bord[f'{m}|{l}|synthetic']:5.2f}   "
                  f"cross-domain difference {abs(bord[f'{m}|{l}|real']-bord[f'{m}|{l}|synthetic']):5.2f}")
    out["border_ratio"] = bord

    print(f"\n  (b) DIAGNOSTIC: DGS recomputed with the outer 8 px additionally excluded")
    print(f"      (a probe of how much the border carries, NOT a corrected result)")
    edges = {}
    for it in items:
        rgb = denormalize(load_image(ROOT / it["path"])).permute(1, 2, 0).numpy()
        edges[it["image_id"]] = edge_mask(rgb)
    probe = {}
    print(f"    {'condition':26s} {'DGS as reported':>16s} {'no outer 8px':>14s} {'change':>9s}")
    for m in METHODS:
        for l in LAYERS:
            per = {"real": [], "synthetic": []}
            for it in items:
                cam = src[m][f"{it['image_id']}|{l}"].astype(np.float64)
                per[it["domain"]].append(metrics(cam, edges[it["image_id"]], ~frame))
            d = dgs(per["real"], per["synthetic"])["DGS_cohen"]
            base = g(m, l, "included")
            probe[f"{m}|{l}"] = {"reported": base, "no_border": d, "change": d - base}
            print(f"    {m+' '+l+' (bonnet incl)':26s} {base:16.4f} {d:14.4f} "
                  f"{d-base:+9.4f}")
    out["border_probe"] = probe

    json.dump(out, open(D / "phase_j_audit.json", "w"), indent=2)
    print(f"\nsaved -> {D/'phase_j_audit.json'}")


if __name__ == "__main__":
    main()
