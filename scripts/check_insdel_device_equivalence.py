# Is the insertion/deletion result numerically equivalent on CPU and CUDA?
#
# Run this ON THE A100 - it executes both devices in one process so the comparison is
# exact, on the same fixed images, target definition, baseline and step count.
#
#   python scripts/check_insdel_device_equivalence.py --n 2
#
# Two comparisons, because they answer different questions:
#
#   A  FIXED ORDER   the saliency map and the pixel order are computed ONCE on CPU and
#                    reused on both devices. This isolates the perturbation-and-scoring
#                    path: any difference here comes from the forward passes alone.
#
#   B  END-TO-END    each device computes its own saliency map and its own ordering, which
#                    is what the real run does. This is the comparison that decides whether
#                    a CUDA run may stand in for a CPU run.
#
# The decision criterion is stated before the numbers are seen: CUDA is acceptable only if
#   (i)  AUC differences are far smaller than the differences between methods, and
#   (ii) the per-image ranking of the three methods is unchanged on every image.
# A small numerical difference that never reorders the methods cannot change any conclusion
# we intend to draw.

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_v2 import load_image
from sanity_checks_v2 import configure_backend, fresh_model
from xai.v2.gradcam_v2 import gradcam, upsample_norm
from xai.v2.insertion_deletion_v2 import auc, curves, random_ranking, rank_pixels
from xai.v2.methods_v2 import scorecam

OUT = ROOT / "outputs/v2/validation"
METHODS = ["gradcam", "scorecam", "random"]
TIE_SEED = 5
RANDOM_SEED = 20260812
CURVES = ["insertion_score", "deletion_score", "insertion_prob", "deletion_prob"]
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def saliency(method, model, x, label, idx):
    if method == "gradcam":
        cams, _ = gradcam(model, x, label=label, layers=("layer3",))
        return upsample_norm(cams["layer3"])
    if method == "scorecam":
        return scorecam(model, x, label, layer_name="layer4", k=128, batch=128)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2, help="images per domain")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        print("CUDA not available - run this on the A100."); return 2

    policy_cpu = configure_backend("cpu")
    policy_cuda = configure_backend("cuda")
    print(f"torch {torch.__version__}   gpu {torch.cuda.get_device_name(0)}")
    print(f"numerical policy: {policy_cuda}")

    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    items = man["real"][:args.n] + man["synthetic"][:args.n]
    m_cpu, m_gpu = fresh_model("cpu"), fresh_model("cuda")
    report = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
              "numerical_policy": policy_cuda, "n_images": len(items),
              "fixed_order": {}, "end_to_end": {}}

    for mode in ["fixed_order", "end_to_end"]:
        print("\n" + "=" * 92)
        print(f"{'A' if mode=='fixed_order' else 'B'}. {mode.upper().replace('_',' ')}"
              + ("  (order computed once on CPU, reused on both devices)"
                 if mode == "fixed_order" else
                 "  (each device computes its own saliency and order)"))
        print("=" * 92)
        print(f"  {'image':18s} {'method':9s} " +
              "".join(f"{c.split('_')[0][:3]+'_'+c.split('_')[1][:4]:>13s}" for c in CURVES) +
              f"{'insAUC diff':>13s}{'delAUC diff':>13s}")
        per_image_rank = {"cpu": {}, "cuda": {}}
        worst = {c: 0.0 for c in CURVES}
        worst_auc = 0.0
        rows = []
        for i, it in enumerate(items):
            x_c = load_image(ROOT / it["path"])
            x_g = x_c.to("cuda")
            aucs = {"cpu": {}, "cuda": {}}
            for method in METHODS:
                if method == "random":
                    o_cpu = o_gpu = random_ranking(RANDOM_SEED + i)
                elif mode == "fixed_order":
                    o_cpu = o_gpu = rank_pixels(saliency(method, m_cpu, x_c, it["label"], i),
                                                seed=TIE_SEED)
                else:
                    o_cpu = rank_pixels(saliency(method, m_cpu, x_c, it["label"], i),
                                        seed=TIE_SEED)
                    o_gpu = rank_pixels(saliency(method, m_gpu, x_g, it["label"], i),
                                        seed=TIE_SEED)
                c_cpu = curves(m_cpu, x_c, it["label"], o_cpu, batch=args.batch)
                c_gpu = curves(m_gpu, x_g, it["label"], o_gpu, batch=args.batch)

                diffs = {c: float(np.abs(c_cpu[c] - c_gpu[c]).max()) for c in CURVES}
                for c in CURVES:
                    worst[c] = max(worst[c], diffs[c])
                ia = abs(auc(c_cpu["insertion_score"], c_cpu["fraction"]) -
                         auc(c_gpu["insertion_score"], c_gpu["fraction"]))
                da = abs(auc(c_cpu["deletion_score"], c_cpu["fraction"]) -
                         auc(c_gpu["deletion_score"], c_gpu["fraction"]))
                worst_auc = max(worst_auc, ia, da)
                for dev, cc in [("cpu", c_cpu), ("cuda", c_gpu)]:
                    aucs[dev][method] = (auc(cc["insertion_score"], cc["fraction"]),
                                         auc(cc["deletion_score"], cc["fraction"]))
                sp = float(spearmanr(c_cpu["deletion_score"], c_gpu["deletion_score"]).statistic)
                pe = float(pearsonr(c_cpu["deletion_score"], c_gpu["deletion_score"]).statistic)
                rows.append({"image_id": it["image_id"], "method": method,
                             "max_abs_diff": diffs, "ins_auc_diff": ia, "del_auc_diff": da,
                             "deletion_spearman": sp, "deletion_pearson": pe})
                print(f"  {it['image_id'][:16]:18s} {method:9s} " +
                      "".join(f"{diffs[c]:13.2e}" for c in CURVES) +
                      f"{ia:13.2e}{da:13.2e}")
            # ranking of the three methods on this image, by each metric, on each device
            for dev in ["cpu", "cuda"]:
                per_image_rank[dev][it["image_id"]] = {
                    "ins": sorted(METHODS, key=lambda m: -aucs[dev][m][0]),
                    "del": sorted(METHODS, key=lambda m: aucs[dev][m][1])}

        same_rank = all(per_image_rank["cpu"][k] == per_image_rank["cuda"][k]
                        for k in per_image_rank["cpu"])
        report[mode] = {"rows": rows, "worst_curve_diff": worst, "worst_auc_diff": worst_auc,
                        "ranking_identical": bool(same_rank),
                        "per_image_ranking_cpu": per_image_rank["cpu"],
                        "per_image_ranking_cuda": per_image_rank["cuda"]}
        print(f"\n  worst curve difference : " +
              "  ".join(f"{c}={worst[c]:.2e}" for c in CURVES))
        print(f"  worst AUC difference   : {worst_auc:.2e}")
        check(f"[{mode}] per-image method ranking identical on CPU and CUDA", same_rank)
        check(f"[{mode}] probability curves agree to < 1e-3",
              max(worst["insertion_prob"], worst["deletion_prob"]) < 1e-3,
              f"{max(worst['insertion_prob'], worst['deletion_prob']):.2e}")

    # the decision-relevant comparison: is the device difference small next to the
    # between-method difference it might otherwise mask?
    print("\n" + "=" * 92)
    print("C. IS THE DEVICE DIFFERENCE NEGLIGIBLE COMPARED WITH THE METHOD DIFFERENCE?")
    print("=" * 92)
    e2e = report["end_to_end"]["rows"]
    dev_auc = max(max(r["ins_auc_diff"], r["del_auc_diff"]) for r in e2e)
    # spread between methods, measured on CPU, as the scale that matters
    spread = []
    for it in items:
        x = load_image(ROOT / it["path"])
        a = {}
        for method in METHODS:
            o = (random_ranking(RANDOM_SEED + items.index(it)) if method == "random"
                 else rank_pixels(saliency(method, m_cpu, x, it["label"], 0), seed=TIE_SEED))
            c = curves(m_cpu, x, it["label"], o, batch=args.batch)
            a[method] = auc(c["insertion_score"], c["fraction"])
        spread.append(max(a.values()) - min(a.values()))
    method_spread = float(np.mean(spread))
    ratio = dev_auc / method_spread if method_spread > 0 else float("inf")
    print(f"  worst CPU-vs-CUDA AUC difference        : {dev_auc:.3e}")
    print(f"  mean spread between methods (same image): {method_spread:.3e}")
    print(f"  ratio                                    : {ratio:.2e}")
    check("device difference is at least 100x smaller than the method difference",
          ratio < 1e-2, f"ratio {ratio:.2e}")
    report["scale_comparison"] = {"worst_device_auc_diff": dev_auc,
                                  "mean_method_spread": method_spread, "ratio": ratio}

    report["all_passed"] = bool(ok)
    p = OUT / "insdel_device_equivalence.json"
    json.dump(report, open(p, "w"), indent=2, default=float)
    print(f"\nsaved -> {p}")
    print("\n" + ("DEVICE EQUIVALENCE PASSED - the A100 may run the full experiment"
                  if ok else "DEVICE EQUIVALENCE FAILED - keep the experiment on CPU"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
