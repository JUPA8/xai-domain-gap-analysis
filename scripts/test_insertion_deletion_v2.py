# Engineering tests for the insertion/deletion implementation.
#
# These run BEFORE any comparative experiment. Most use a synthetic scorer whose ground
# truth is known by construction, so the test can assert the expected DIRECTION rather than
# merely that the code executes. A failure here means the metric is wrong, not that a method
# is bad.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/test_insertion_deletion_v2.py

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_v2 import MEAN, STD, load_image
from sanity_checks_v2 import configure_backend, fresh_model
from xai.v2.gradcam_v2 import gradcam, upsample_norm
from xai.v2.insertion_deletion_v2 import (N_STEPS, PER_STEP, PIXELS, auc, baseline_like,
                                          curves, random_ranking, rank_pixels)
from xai.v2.methods_v2 import scorecam

OUT = ROOT / "outputs/v2/validation"
ok = True
report = {}


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


class PatchScorer(nn.Module):
    """Synthetic model: the score is the mean signal inside one known 32x32 patch.

    Ground truth is therefore exactly known - the optimal saliency map is 1 inside the
    patch and 0 outside - so the test can assert direction, not just execution.
    Returns a (B,1) tensor so it matches the real model's interface.
    """

    def __init__(self, top=64, left=48, size=32):
        super().__init__()
        self.box = (top, left, size)

    def forward(self, x):
        t, l, s = self.box
        return x[:, :, t:t + s, l:l + s].mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)


def main():
    configure_backend("cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("1. BASELINE DEFINITION")
    print("=" * 80)
    x = torch.randn(3, 224, 224)
    b = baseline_like(x)
    check("baseline is all zeros in normalised space", bool((b == 0).all()))
    img_space = tuple(round(m * 255, 1) for m in MEAN)
    check("normalised zero corresponds to the ImageNet mean colour",
          img_space == (123.7, 116.3, 103.5), f"RGB {img_space}")
    black = tuple(round(-m / s, 3) for m, s in zip(MEAN, STD))
    check("baseline is NOT black (black would be far from zero)",
          all(abs(v) > 1.5 for v in black), f"black in normalised space = {black}")
    report["baseline"] = {"normalised": 0.0, "image_space_rgb": list(img_space),
                          "black_in_normalised_space": list(black)}

    print("\n" + "=" * 80)
    print("2. STEP ARITHMETIC")
    print("=" * 80)
    check(f"{N_STEPS} steps x {PER_STEP} px = {PIXELS} px, every pixel perturbed exactly once",
          N_STEPS * PER_STEP == PIXELS, f"{N_STEPS}*{PER_STEP}={N_STEPS*PER_STEP}")
    order = rank_pixels(np.random.default_rng(0).random((224, 224)), seed=1)
    check("ranking is a permutation of all pixels (no pixel repeated or skipped)",
          len(order) == PIXELS and len(set(order.tolist())) == PIXELS)

    print("\n" + "=" * 80)
    print("3. TIE-BREAKING")
    print("=" * 80)
    flat = np.zeros((224, 224))               # every value tied
    o1 = rank_pixels(flat, seed=7)
    o2 = rank_pixels(flat, seed=7)
    o3 = rank_pixels(flat, seed=8)
    check("identical seed gives an identical order", np.array_equal(o1, o2))
    check("different seed gives a different order", not np.array_equal(o1, o3))
    check("all-tied input does not resolve into raster order",
          not np.array_equal(o1, np.arange(PIXELS)))
    # a genuine ordering must still dominate the random tie-break
    sal = np.zeros((224, 224)); sal[100:110, 100:110] = 1.0
    o = rank_pixels(sal, seed=3)
    top = set(o[:100].tolist())
    want = {r * 224 + c for r in range(100, 110) for c in range(100, 110)}
    check("non-tied values still rank first", top == want)

    print("\n" + "=" * 80)
    print("4. CURVE ENDPOINTS AND STRUCTURE (synthetic scorer)")
    print("=" * 80)
    m = PatchScorer().eval()
    t, l, s = m.box
    # The patch must carry a CONSTANT POSITIVE signal against the zero baseline. With random
    # signed values inside the patch the score is not monotone in the inserted fraction -
    # partial sums random-walk and can go negative - so "random sits between perfect and
    # reversed" would be false by construction. That was a defect in this test, not in the
    # metric: the first version filled the patch with uniform noise in [-2, 2] and the
    # direction assertions failed for that reason.
    img = torch.randn(3, 224, 224) * 0.1
    img[:, t:t + s, l:l + s] = 1.0
    sal = np.zeros((224, 224))
    sal[t:t + s, l:l + s] = 1.0                      # ground-truth-optimal saliency
    order = rank_pixels(sal, seed=11)
    c = curves(m, img, label=1, order=order)

    n = len(c["fraction"])
    check(f"curve has exactly {N_STEPS}+1 points", n == N_STEPS + 1, str(n))
    check("fraction runs 0 -> 1", c["fraction"][0] == 0.0 and c["fraction"][-1] == 1.0)

    with torch.no_grad():
        s_orig = float(m(img.unsqueeze(0))[0, 0])
        s_base = float(m(baseline_like(img).unsqueeze(0))[0, 0])
    check("insertion STARTS at the baseline score",
          abs(c["insertion_score"][0] - s_base) < 1e-6,
          f"{c['insertion_score'][0]:.6f} vs {s_base:.6f}")
    check("insertion ENDS at the original score",
          abs(c["insertion_score"][-1] - s_orig) < 1e-6,
          f"{c['insertion_score'][-1]:.6f} vs {s_orig:.6f}")
    check("deletion STARTS at the original score",
          abs(c["deletion_score"][0] - s_orig) < 1e-6,
          f"{c['deletion_score'][0]:.6f} vs {s_orig:.6f}")
    check("deletion ENDS at the baseline score",
          abs(c["deletion_score"][-1] - s_base) < 1e-6,
          f"{c['deletion_score'][-1]:.6f} vs {s_base:.6f}")

    print("\n" + "=" * 80)
    print("5. DIRECTION — known-good vs reversed vs random (synthetic scorer)")
    print("=" * 80)
    print("  expectation fixed in advance: insertion AUC higher is better,")
    print("  deletion AUC lower is better; a perfect map should beat random,")
    print("  and a reversed map should be worse than random.\n")
    res = {}
    for name, o in [("perfect (patch first)", rank_pixels(sal, seed=11)),
                    ("reversed (patch last)", rank_pixels(-sal, seed=11)),
                    ("random", random_ranking(seed=11))]:
        cc = curves(m, img, label=1, order=o)
        ia = auc(cc["insertion_score"], cc["fraction"])
        da = auc(cc["deletion_score"], cc["fraction"])
        res[name] = {"insertion_auc": ia, "deletion_auc": da}
        print(f"    {name:24s} insertion AUC {ia:+.5f}   deletion AUC {da:+.5f}")
    check("perfect beats random on insertion",
          res["perfect (patch first)"]["insertion_auc"] > res["random"]["insertion_auc"])
    check("perfect beats random on deletion (lower is better)",
          res["perfect (patch first)"]["deletion_auc"] < res["random"]["deletion_auc"])
    check("reversed is worse than random on insertion",
          res["reversed (patch last)"]["insertion_auc"] < res["random"]["insertion_auc"])
    check("reversed is worse than random on deletion",
          res["reversed (patch last)"]["deletion_auc"] > res["random"]["deletion_auc"])
    cp = curves(m, img, label=1, order=rank_pixels(sal, seed=11))
    check("with a monotone scorer the perfect insertion curve is non-decreasing",
          bool(np.all(np.diff(cp["insertion_score"]) >= -1e-9)))
    check("with a monotone scorer the perfect deletion curve is non-increasing",
          bool(np.all(np.diff(cp["deletion_score"]) <= 1e-9)))
    check("random insertion AUC is near 0.5 of the achievable range",
          0.35 < res["random"]["insertion_auc"] < 0.65,
          f"{res['random']['insertion_auc']:.4f}")
    report["synthetic_direction"] = res

    print("\n" + "=" * 80)
    print("6. AUC COMES FROM THE STORED CURVE")
    print("=" * 80)
    cc = curves(m, img, label=1, order=rank_pixels(sal, seed=11))
    manual = 0.0
    f, y = cc["fraction"], cc["insertion_score"]
    for i in range(len(f) - 1):
        manual += (y[i] + y[i + 1]) / 2 * (f[i + 1] - f[i])
    check("trapezoid AUC equals a hand-computed trapezoid sum",
          abs(manual - auc(y, f)) < 1e-9, f"{manual:.10f} vs {auc(y,f):.10f}")

    print("\n" + "=" * 80)
    print("7. REAL MODEL — target, non-degeneracy, identical inputs across methods")
    print("=" * 80)
    model = fresh_model("cpu")
    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    items = man["real"][:2] + man["synthetic"][:2]
    deg = {"gradcam": 0, "scorecam": 0}
    same_target = True
    for it in items:
        xi = load_image(ROOT / it["path"])
        cams, info = gradcam(model, xi, label=it["label"], layers=("layer3",))
        g = upsample_norm(cams["layer3"])
        sc = scorecam(model, xi, it["label"], layer_name="layer4", k=128)
        if float(np.std(g)) < 1e-10:
            deg["gradcam"] += 1
        if float(np.std(sc)) < 1e-10:
            deg["scorecam"] += 1
        # both methods must be scored on the same image and the same target
        cg = curves(model, xi, it["label"], rank_pixels(g, seed=5))
        cs = curves(model, xi, it["label"], rank_pixels(sc, seed=5))
        same_target &= abs(cg["deletion_score"][0] - cs["deletion_score"][0]) < 1e-5
        same_target &= abs(cg["insertion_score"][0] - cs["insertion_score"][0]) < 1e-5
        # the sign correction must make the trained-model score positive
        same_target &= cg["deletion_score"][0] > 0
    check("trained-model Grad-CAM maps are non-degenerate", deg["gradcam"] == 0,
          f"{deg['gradcam']}/{len(items)}")
    check("trained-model ScoreCAM maps are non-degenerate", deg["scorecam"] == 0,
          f"{deg['scorecam']}/{len(items)}  (Phase H degeneracy was on RANDOMIZED models)")
    check("both methods start from identical image and target score", same_target)
    report["trained_model_degenerate"] = deg

    print("\n" + "=" * 80)
    print("8. SATURATION CHECK — is the probability curve usable on this model?")
    print("=" * 80)
    xi = load_image(ROOT / items[0]["path"])
    cams, _ = gradcam(model, xi, label=items[0]["label"], layers=("layer3",))
    cc = curves(model, xi, items[0]["label"], rank_pixels(upsample_norm(cams["layer3"]), seed=5))
    p, sc_ = cc["deletion_prob"], cc["deletion_score"]
    frac_sat = float((p > 0.99).mean())
    print(f"    deletion probability: start {p[0]:.6f}  end {p[-1]:.6f}  "
          f"fraction of steps above 0.99: {frac_sat:.1%}")
    print(f"    deletion class score : start {sc_[0]:+.3f}  end {sc_[-1]:+.3f}  "
          f"range {sc_.max()-sc_.min():.3f}")
    report["saturation"] = {"frac_prob_above_0.99": frac_sat,
                            "score_range": float(sc_.max() - sc_.min())}
    print("    -> both quantities are stored; this is why the class score was pre-declared")
    print("       as a secondary metric rather than chosen after seeing the curves.")

    report["all_passed"] = bool(ok)
    json.dump(report, open(OUT / "insdel_engineering_tests.json", "w"), indent=2)
    print(f"\nsaved -> {OUT/'insdel_engineering_tests.json'}")
    print("\n" + ("ENGINEERING TESTS PASSED" if ok else "ENGINEERING TESTS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
