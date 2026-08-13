# Audit of the FAILED device-equivalence gate. Run on the A100.
#
# The gate failed on one predeclared criterion only: worst end-to-end pointwise probability
# difference 7.31e-03 against a 1e-03 threshold. This script does not re-run the gate and
# does not change it. It locates the discrepancy and measures whether it can affect the
# quantity Phase I actually reports.
#
#   python scripts/audit_insdel_device_gate.py --n 2
#
# Questions, in order:
#   1  CPU vs CUDA agreement of the saliency MAPS themselves
#   2  agreement of the derived pixel RANKING (rank displacement, top-k overlap)
#   3  the exact image / method / curve / step that produces the worst probability gap,
#      with the class score and sigmoid slope at that point
#   4  the effect on AUC and on the between-method comparison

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
TIE_SEED, RANDOM_SEED = 5, 20260812


def sal_of(method, model, x, label):
    if method == "gradcam":
        cams, _ = gradcam(model, x, label=label, layers=("layer3",))
        return upsample_norm(cams["layer3"])
    if method == "scorecam":
        return scorecam(model, x, label, layer_name="layer4", k=128, batch=128)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA not available - run this on the A100."); return 2
    configure_backend("cuda")
    OUT.mkdir(parents=True, exist_ok=True)

    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    items = man["real"][:args.n] + man["synthetic"][:args.n]
    m_cpu, m_gpu = fresh_model("cpu"), fresh_model("cuda")
    rep = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "note": "audit of the FAILED gate; the gate itself is unchanged",
           "saliency": [], "ranking": [], "worst_point": None, "auc_effect": []}

    print("=" * 96)
    print("1. SALIENCY MAP AGREEMENT, CPU vs CUDA")
    print("=" * 96)
    print(f"  {'image':16s} {'method':9s} {'max|diff|':>11s} {'rel to max':>11s} "
          f"{'Spearman':>12s} {'Pearson':>11s}")
    sal_cache = {}
    for it in items:
        xc, xg = load_image(ROOT / it["path"]), load_image(ROOT / it["path"]).to("cuda")
        for meth in ["gradcam", "scorecam"]:
            a, b = sal_of(meth, m_cpu, xc, it["label"]), sal_of(meth, m_gpu, xg, it["label"])
            sal_cache[(it["image_id"], meth)] = (a, b)
            d = float(np.abs(a - b).max()); rel = d / max(float(np.abs(a).max()), 1e-12)
            sp = float(spearmanr(a.ravel(), b.ravel()).statistic)
            pe = float(pearsonr(a.ravel(), b.ravel()).statistic)
            rep["saliency"].append({"image_id": it["image_id"], "method": meth,
                                    "max_abs": d, "relative": rel,
                                    "spearman": sp, "pearson": pe})
            print(f"  {it['image_id'][:14]:16s} {meth:9s} {d:11.2e} {rel:11.2e} "
                  f"{sp:12.8f} {pe:11.8f}")

    print("\n" + "=" * 96)
    print("2. PIXEL RANKING AGREEMENT (this is what the metric consumes)")
    print("=" * 96)
    print(f"  {'image':16s} {'method':9s} {'identical':>10s} {'mean |rank shift|':>18s} "
          f"{'top-1% overlap':>15s} {'top-10% overlap':>16s}")
    for (img, meth), (a, b) in sal_cache.items():
        oa, ob = rank_pixels(a, seed=TIE_SEED), rank_pixels(b, seed=TIE_SEED)
        pos_a = np.empty(oa.size, dtype=np.int64); pos_a[oa] = np.arange(oa.size)
        pos_b = np.empty(ob.size, dtype=np.int64); pos_b[ob] = np.arange(ob.size)
        shift = float(np.abs(pos_a - pos_b).mean())
        k1, k10 = int(0.01 * oa.size), int(0.10 * oa.size)
        ov1 = len(set(oa[:k1]) & set(ob[:k1])) / k1
        ov10 = len(set(oa[:k10]) & set(ob[:k10])) / k10
        rep["ranking"].append({"image_id": img, "method": meth,
                               "identical": bool(np.array_equal(oa, ob)),
                               "mean_rank_shift": shift, "top1pct_overlap": ov1,
                               "top10pct_overlap": ov10})
        print(f"  {img[:14]:16s} {meth:9s} {str(np.array_equal(oa,ob)):>10s} "
              f"{shift:18.1f} {ov1:15.4f} {ov10:16.4f}")

    print("\n" + "=" * 96)
    print("3. WHERE EXACTLY IS THE WORST PROBABILITY GAP?")
    print("=" * 96)
    worst = {"gap": -1.0}
    auc_rows = []
    for i, it in enumerate(items):
        xc, xg = load_image(ROOT / it["path"]), load_image(ROOT / it["path"]).to("cuda")
        for meth in METHODS:
            if meth == "random":
                oa = ob = random_ranking(RANDOM_SEED + i)
            else:
                a, b = sal_cache[(it["image_id"], meth)]
                oa, ob = rank_pixels(a, seed=TIE_SEED), rank_pixels(b, seed=TIE_SEED)
            cc, cg = curves(m_cpu, xc, it["label"], oa, batch=args.batch), \
                     curves(m_gpu, xg, it["label"], ob, batch=args.batch)
            for cname in ["insertion", "deletion"]:
                dp = np.abs(cc[f"{cname}_prob"] - cg[f"{cname}_prob"])
                k = int(dp.argmax())
                if dp[k] > worst["gap"]:
                    s_cpu = float(cc[f"{cname}_score"][k]); s_gpu = float(cg[f"{cname}_score"][k])
                    sig = 1 / (1 + np.exp(-s_cpu))
                    worst = {"gap": float(dp[k]), "image_id": it["image_id"], "method": meth,
                             "curve": cname, "step": k, "fraction": float(cc["fraction"][k]),
                             "class_score_cpu": s_cpu, "class_score_cuda": s_gpu,
                             "class_score_diff": abs(s_cpu - s_gpu),
                             "sigmoid_slope_here": float(sig * (1 - sig))}
            auc_rows.append({
                "image_id": it["image_id"], "domain": it["domain"], "method": meth,
                "ins_cpu": auc(cc["insertion_score"], cc["fraction"]),
                "ins_gpu": auc(cg["insertion_score"], cg["fraction"]),
                "del_cpu": auc(cc["deletion_score"], cc["fraction"]),
                "del_gpu": auc(cg["deletion_score"], cg["fraction"])})
    rep["worst_point"] = worst
    w = worst
    print(f"  worst pointwise probability gap : {w['gap']:.3e}")
    print(f"    image / method / curve        : {w['image_id']} / {w['method']} / {w['curve']}")
    print(f"    step / fraction               : {w['step']} / {w['fraction']:.4f}")
    print(f"    class score  CPU / CUDA       : {w['class_score_cpu']:+.6f} / "
          f"{w['class_score_cuda']:+.6f}")
    print(f"    class-score difference        : {w['class_score_diff']:.3e}")
    print(f"    sigmoid slope at that point   : {w['sigmoid_slope_here']:.4f}  "
          f"(maximum possible is 0.25, at score 0)")
    print(f"    slope x score-diff            : "
          f"{w['sigmoid_slope_here']*w['class_score_diff']:.3e}  <- predicts the gap")

    print("\n" + "=" * 96)
    print("4. DOES IT CHANGE THE AUC OR ANY METHOD COMPARISON?")
    print("=" * 96)
    dins = max(abs(r["ins_cpu"] - r["ins_gpu"]) for r in auc_rows)
    ddel = max(abs(r["del_cpu"] - r["del_gpu"]) for r in auc_rows)
    spread = []
    for it in items:
        sel = [r for r in auc_rows if r["image_id"] == it["image_id"]]
        spread.append(max(r["ins_cpu"] for r in sel) - min(r["ins_cpu"] for r in sel))
    same_rank = True
    for it in items:
        sel = [r for r in auc_rows if r["image_id"] == it["image_id"]]
        same_rank &= ([r["method"] for r in sorted(sel, key=lambda r: -r["ins_cpu"])] ==
                      [r["method"] for r in sorted(sel, key=lambda r: -r["ins_gpu"])])
        same_rank &= ([r["method"] for r in sorted(sel, key=lambda r: r["del_cpu"])] ==
                      [r["method"] for r in sorted(sel, key=lambda r: r["del_gpu"])])
    print(f"  worst insertion AUC difference : {dins:.3e}")
    print(f"  worst deletion  AUC difference : {ddel:.3e}")
    print(f"  mean between-method AUC spread : {np.mean(spread):.3e}")
    print(f"  ratio device / method          : {max(dins,ddel)/np.mean(spread):.3e}")
    print(f"  per-image method ranking identical on both devices: {same_rank}")
    rep["auc_effect"] = {"worst_ins_auc_diff": dins, "worst_del_auc_diff": ddel,
                         "mean_method_spread": float(np.mean(spread)),
                         "ratio": float(max(dins, ddel) / np.mean(spread)),
                         "ranking_identical": bool(same_rank), "rows": auc_rows}

    p = OUT / "insdel_device_gate_audit.json"
    json.dump(rep, open(p, "w"), indent=2, default=float)
    print(f"\nsaved -> {p}")
    print("\nThis is an audit. The gate result is unchanged: it FAILED as written.")


if __name__ == "__main__":
    sys.exit(main())
