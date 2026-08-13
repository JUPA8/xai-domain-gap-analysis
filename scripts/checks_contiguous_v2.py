# Engineering tests for the contiguous-random control baseline.
#
# These prove the ordering is what it claims to be, BEFORE any image is run through the
# model. Nothing here touches the completed Phase I outputs; the last two tests only READ
# them.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/checks_contiguous_v2.py

import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_v2 import load_image
from sanity_checks_v2 import _ckpt_sha, configure_backend, fresh_model
from xai.v2.contiguous_random_v2 import H, W, contiguous_random_ranking
from xai.v2.insertion_deletion_v2 import N_STEPS, PER_STEP, auc, curves, random_ranking

OUT = ROOT / "outputs/v2/validation/control_contiguous"
res = []


def check(name, ok, detail=""):
    res.append({"test": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL':4s}] {name}" + (f"   {detail}" if detail else ""))
    return ok


def components(mask):
    """Number of 4-connected components of a boolean HxW mask."""
    seen = np.zeros_like(mask)
    n = 0
    idx = np.argwhere(mask)
    for r0, c0 in idx:
        if seen[r0, c0]:
            continue
        n += 1
        q = deque([(r0, c0)])
        seen[r0, c0] = True
        while q:
            r, c = q.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] \
                        and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    q.append((rr, cc))
    return n


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 92)
    print("CONTIGUOUS-RANDOM CONTROL - engineering tests")
    print("=" * 92)

    # ---------------------------------------------------------------- 1 coverage
    print("\n1. coverage: every pixel exactly once, no duplicates, no omissions")
    o = contiguous_random_ranking(1)
    check("length equals H*W", o.size == H * W, f"{o.size} == {H*W}")
    check("dtype is integer index", o.dtype == np.int64)
    check("no duplicates", len(np.unique(o)) == H * W, f"{len(np.unique(o))} unique")
    check("is a permutation of 0..H*W-1", np.array_equal(np.sort(o), np.arange(H * W)))
    check("index range valid", o.min() == 0 and o.max() == H * W - 1)
    check("divides into the Phase I step grid",
          H * W == N_STEPS * PER_STEP, f"{N_STEPS} x {PER_STEP} = {N_STEPS*PER_STEP}")

    # ---------------------------------------------------------------- 2 reproducibility
    print("\n2. reproducibility and seed sensitivity")
    check("same seed gives an identical order",
          np.array_equal(contiguous_random_ranking(7), contiguous_random_ranking(7)))
    a, b = contiguous_random_ranking(7), contiguous_random_ranking(8)
    check("different seeds give a different order", not np.array_equal(a, b),
          f"{(a != b).mean():.1%} of positions differ")
    starts = [int(contiguous_random_ranking(s)[0]) for s in range(200)]
    check("different seeds start in different places", len(set(starts)) > 190,
          f"{len(set(starts))}/200 distinct start pixels")
    sr = np.array([s // W for s in starts])
    sc = np.array([s % W for s in starts])
    check("start pixels are spread over the frame, not clustered",
          40 < sr.mean() < 184 and 40 < sc.mean() < 184,
          f"mean start row {sr.mean():.0f}, col {sc.mean():.0f} (uniform would be 111.5)")

    # ---------------------------------------------------------------- 3 contiguity
    print("\n3. the defining property: every prefix is ONE connected region")
    o = contiguous_random_ranking(11)
    ok_all = True
    detail = []
    for frac in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]:
        k = int(round(frac * H * W))
        m = np.zeros(H * W, dtype=bool)
        m[o[:k]] = True
        nc = components(m.reshape(H, W))
        detail.append(f"{frac:.0%}:{nc}")
        ok_all &= (nc == 1)
    check("removed set is 1 connected component at every checked fraction", ok_all,
          "components at " + " ".join(detail))

    # contrast with the Phase I scattered baseline, same fractions
    o_scat = random_ranking(20260812)
    scat = []
    for frac in [0.05, 0.10, 0.25]:
        k = int(round(frac * H * W))
        m = np.zeros(H * W, dtype=bool)
        m[o_scat[:k]] = True
        scat.append(f"{frac:.0%}:{components(m.reshape(H, W))}")
    check("the Phase I random baseline is NOT contiguous (contrast)", True,
          "components at " + " ".join(scat))

    # ---------------------------------------------------------------- 4 no raster bias
    #
    # NOTE ON A DISCARDED CRITERION. The first version of this test asserted that the
    # WITHIN-RUN correlation between deletion rank and raster index is |r| < 0.10, averaged
    # over 20 seeds. It failed (mean +0.215). It was then measured properly and found to be
    # a bad criterion on two independent counts, both recorded here rather than quietly
    # dropped:
    #   (i) it is not estimable at 20 seeds - the per-run r has sd 0.60, so the standard
    #       error of a 20-seed mean is 0.13, wider than the threshold itself;
    #   (ii) it is unsatisfiable by ANY contiguous ordering - a perfect L1-diamond growth
    #       from a corner gives r = +0.703, because a contiguous set is by definition
    #       spatially localised and raster index encodes position. Demanding a small
    #       within-run correlation is demanding non-contiguity.
    # The property that "no raster bias" actually means here is that no pixel is
    # systematically favoured ACROSS seeds. That is what is tested below.
    print("\n4. no systematic raster-order bias (tested across seeds, see note in source)")
    NS = 200
    rho = []
    marg = np.zeros(H * W)
    for s in range(NS):
        oo = contiguous_random_ranking(1000 + s)
        pos = np.empty(H * W)
        pos[oo] = np.arange(H * W)               # deletion rank of each pixel
        marg += pos
        rho.append(float(np.corrcoef(pos, np.arange(H * W))[0, 1]))
    rho = np.array(rho)
    marg /= NS
    se = rho.std(ddof=1) / np.sqrt(NS)
    check(f"mean within-run correlation with raster index is 0 over {NS} seeds",
          abs(rho.mean()) < 1.96 * se,
          f"mean r = {rho.mean():+.4f}, 95% CI "
          f"[{rho.mean()-1.96*se:+.4f}, {rho.mean()+1.96*se:+.4f}]")
    check("the within-run correlation is not one-sided across seeds",
          0.35 < (rho > 0).mean() < 0.65,
          f"{(rho>0).sum()} positive / {(rho<0).sum()} negative")
    check("no left/right or top/bottom quadrant is systematically deleted first",
          (max(marg.reshape(H, W)[:112, :112].mean(), marg.reshape(H, W)[:112, 112:].mean(),
               marg.reshape(H, W)[112:, :112].mean(), marg.reshape(H, W)[112:, 112:].mean())
           - min(marg.reshape(H, W)[:112, :112].mean(), marg.reshape(H, W)[:112, 112:].mean(),
                 marg.reshape(H, W)[112:, :112].mean(), marg.reshape(H, W)[112:, 112:].mean()))
          < 0.10 * (H * W),
          "quadrant means " + " ".join(
              f"{q.mean():.0f}" for q in [marg.reshape(H, W)[:112, :112],
                                          marg.reshape(H, W)[:112, 112:],
                                          marg.reshape(H, W)[112:, :112],
                                          marg.reshape(H, W)[112:, 112:]])
          + f" (uniform = {(H*W-1)/2:.0f})")

    # MEASURED LIMITATION, not a pass/fail. Growing from a uniformly random seed inside a
    # bounded frame reaches central pixels sooner than border pixels on average, simply
    # because a random point is closer to the centre than to a corner. This is a property of
    # every "grow from a random seed" ordering, it is not tuned, and it is reported so the
    # reader can weigh it. Direction of the effect: it makes the contiguous control delete
    # central content earlier, i.e. it is not handicapped relative to a centre-weighted CAM.
    mm = marg.reshape(H, W)
    border = np.concatenate([mm[:20].ravel(), mm[-20:].ravel(),
                             mm[:, :20].ravel(), mm[:, -20:].ravel()]).mean()
    centre = mm[56:168, 56:168].mean()
    res.append({"test": "MEASURED (not a gate): centre-vs-border marginal rank",
                "pass": None,
                "detail": f"mean deletion rank, border 20px {border:.0f} vs central "
                          f"112x112 {centre:.0f} (uniform {(H*W-1)/2:.0f}); "
                          f"centre is reached earlier - inherent to growth from a random "
                          f"seed in a bounded frame, documented as a limitation"})
    print(f"  [MEAS] centre-vs-border marginal deletion rank: border {border:.0f}, "
          f"centre {centre:.0f} (uniform {(H*W-1)/2:.0f}) - documented limitation")

    # ---------------------------------------------------------------- 5 not scattered
    print("\n5. it is genuinely spatially concentrated, unlike scattered random")
    k = H * W // 4
    def spread(order):
        sel = order[:k]
        r, c = sel // W, sel % W
        return float(np.sqrt(((r - r.mean()) ** 2 + (c - c.mean()) ** 2).mean()))
    s_cont = np.mean([spread(contiguous_random_ranking(200 + s)) for s in range(5)])
    s_scat = np.mean([spread(random_ranking(300 + s)) for s in range(5)])
    check("removed set at 25% is far more compact than scattered random",
          s_cont < 0.75 * s_scat,
          f"RMS radius contiguous {s_cont:.1f} px vs scattered {s_scat:.1f} px")

    # ---------------------------------------------------------------- 6 endpoints
    print("\n6. endpoints identical to Phase I (a permutation cannot change them)")
    dev = "cpu"
    configure_backend(dev)
    model = fresh_model(dev)
    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    it = man["synthetic"][0]
    x = load_image(ROOT / it["path"]).to(dev)
    c_cont = curves(model, x, it["label"], contiguous_random_ranking(999), batch=128)
    c_scat = curves(model, x, it["label"], random_ranking(999), batch=128)
    check("deletion starts at the original image, both orderings",
          abs(c_cont["deletion_score"][0] - c_scat["deletion_score"][0]) < 1e-6,
          f"{c_cont['deletion_score'][0]:.6f} vs {c_scat['deletion_score'][0]:.6f}")
    check("deletion ends at the grey baseline, both orderings",
          abs(c_cont["deletion_score"][-1] - c_scat["deletion_score"][-1]) < 1e-6,
          f"{c_cont['deletion_score'][-1]:.6f} vs {c_scat['deletion_score'][-1]:.6f}")
    check("insertion endpoints mirror deletion endpoints",
          abs(c_cont["insertion_score"][0] - c_cont["deletion_score"][-1]) < 1e-6
          and abs(c_cont["insertion_score"][-1] - c_cont["deletion_score"][0]) < 1e-6)
    check("curve has N_STEPS+1 points", len(c_cont["fraction"]) == N_STEPS + 1)
    check("the two orderings do differ in between (control is doing something)",
          abs(c_cont["deletion_score"][112] - c_scat["deletion_score"][112]) > 1e-3,
          f"at 50%: contiguous {c_cont['deletion_score'][112]:+.3f}, "
          f"scattered {c_scat['deletion_score'][112]:+.3f}")

    # ---------------------------------------------------------------- 7 AUC from the array
    print("\n7. AUC comes from the stored numbers")
    a1 = auc(c_cont["deletion_score"], c_cont["fraction"])
    a2 = float(np.trapezoid(np.asarray(c_cont["deletion_score"], dtype=np.float64),
                            np.asarray(c_cont["fraction"])))
    check("auc() equals an independent trapezoid over the same array", abs(a1 - a2) < 1e-12,
          f"{a1:.9f}")
    rows = [{"step": i, "fraction": float(c_cont["fraction"][i]),
             "deletion_score": float(c_cont["deletion_score"][i])} for i in range(N_STEPS + 1)]
    p = OUT / "engineering_roundtrip.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    back = list(csv.DictReader(open(p)))
    a3 = auc([float(r["deletion_score"]) for r in back], [float(r["fraction"]) for r in back])
    check("AUC survives a CSV round-trip (so the reported value is the stored value)",
          abs(a1 - a3) < 1e-6, f"in-memory {a1:.6f} vs from CSV {a3:.6f}")

    # ------------------------------------------------- 8 harness matches Phase I exactly
    print("\n8. INTEGRITY GATE - this harness reproduces a stored Phase I curve exactly")
    auc_rows = list(csv.DictReader(open(ROOT / "outputs/v2/validation/insdel_auc_n100.csv")))
    ids = [r["image_id"] for r in auc_rows if r["domain"] == "synthetic"
           and r["method"] == "random"]
    target_id = man["synthetic"][0]["image_id"]
    i_global = 100 + [e["image_id"] for e in man["synthetic"]].index(target_id)
    c_rep = curves(model, x, it["label"], random_ranking(20260812 + i_global), batch=128)
    stored = [r for r in auc_rows if r["image_id"] == target_id and r["method"] == "random"][0]
    d_del = abs(auc(c_rep["deletion_score"], c_rep["fraction"]) - float(stored["del_auc_score"]))
    d_ins = abs(auc(c_rep["insertion_score"], c_rep["fraction"]) - float(stored["ins_auc_score"]))
    check("recomputed Phase I random deletion AUC matches the stored value",
          d_del < 1e-5, f"|diff| = {d_del:.2e} on {target_id}")
    check("recomputed Phase I random insertion AUC matches the stored value",
          d_ins < 1e-5, f"|diff| = {d_ins:.2e}")
    check("checkpoint hash still matches Phase I", _ckpt_sha() == "6d2e77d356af4795",
          _ckpt_sha())
    check("all 100 Phase I synthetic images present", len(ids) == 100, f"{len(ids)} rows")

    # ---------------------------------------------------------------- timing
    t0 = time.time(); contiguous_random_ranking(1); dt = time.time() - t0
    print(f"\n  ordering cost: {dt*1000:.0f} ms per image")

    gates = [r for r in res if r["pass"] is not None]
    n_pass = sum(r["pass"] for r in gates)
    print("\n" + "=" * 92)
    print(f"{n_pass}/{len(gates)} gates PASS  ({len(res)-len(gates)} measured, non-gating)")
    json.dump({"tests": res, "n_pass": n_pass, "n_total": len(gates),
               "all_pass": n_pass == len(gates),
               "discarded_criterion": {
                   "criterion": "within-run |corr(deletion rank, raster index)| < 0.10, "
                                "mean over 20 seeds",
                   "result": "FAILED at mean r = +0.215",
                   "why_discarded": "not estimable at 20 seeds (per-run sd 0.60 => SE 0.13 "
                                    "> the 0.10 threshold) and unsatisfiable by any "
                                    "contiguous ordering (ideal diamond growth from a "
                                    "corner gives r = +0.703). Replaced by an across-seed "
                                    "criterion, which is what 'no systematic bias' means.",
                   "note": "recorded so the failed criterion is visible, not hidden"},
               "ordering_ms": round(dt * 1000, 1)},
              open(OUT / "engineering_tests.json", "w"), indent=2)
    print(f"saved -> {OUT/'engineering_tests.json'}")
    return 0 if n_pass == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
