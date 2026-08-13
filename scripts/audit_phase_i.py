# Phase I post-run audit: paired comparisons, heterogeneity, saturation, random baseline.
#
# Everything is read from insdel_auc_n100.csv and insdel_curves_n100.csv. No metric,
# baseline, target, direction or interpretation is changed here; the protocol was fixed in
# xai/v2/insertion_deletion_v2.py before the comparison.
#
# Direction, as declared in advance:
#   insertion AUC  HIGHER is better
#   deletion  AUC  LOWER  is better
#   insertion and deletion are reported SEPARATELY; there is no combined score.
#
# Bootstrap CIs below are DESCRIPTIVE UNCERTAINTY added during the audit. No significance
# test was pre-registered, so no p-value threshold is applied and none is implied.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/audit_phase_i.py

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / "outputs/v2/validation"
BOOT_SEED = 20260812
N_BOOT = 10000
METRICS = [("ins_auc_prob", "insertion", "prob"), ("del_auc_prob", "deletion", "prob"),
           ("ins_auc_score", "insertion", "score"), ("del_auc_score", "deletion", "score")]


def boot_ci(d, seed=BOOT_SEED, n=N_BOOT):
    """Percentile bootstrap of the mean paired difference. Descriptive, not a test."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    aucs = list(csv.DictReader(open(V / "insdel_auc_n100.csv")))
    out = {"note": "descriptive audit; protocol unchanged; bootstrap CIs are not a "
                   "pre-registered significance test",
           "n_bootstrap": N_BOOT, "bootstrap_seed": BOOT_SEED}

    def get(method, domain, key):
        rows = sorted([r for r in aucs if r["method"] == method and r["domain"] == domain],
                      key=lambda r: r["image_id"])
        return np.array([float(r[key]) for r in rows]), [r["image_id"] for r in rows]

    # ---------------------------------------------------------------- 8 first: it explains 4
    print("=" * 100)
    print("8. RANDOM BASELINE — what the endpoints actually are")
    print("=" * 100)
    print("  FACT. Per-image original and baseline class scores, by domain:")
    print(f"  {'domain':10s} {'score at original image':>26s} {'score at baseline (grey)':>26s}")
    endp = {}
    for dom in ["real", "synthetic"]:
        rows = [r for r in aucs if r["domain"] == dom and r["method"] == "gradcam"]
        o = np.array([float(r["score_original"]) for r in rows])
        b = np.array([float(r["score_baseline"]) for r in rows])
        endp[dom] = {"original_mean": float(o.mean()), "original_sd": float(o.std(ddof=1)),
                     "baseline_mean": float(b.mean()), "baseline_sd": float(b.std(ddof=1)),
                     "baseline_positive_frac": float((b > 0).mean()),
                     "baseline_min": float(b.min()), "baseline_max": float(b.max())}
        print(f"  {dom:10s} {o.mean():14.3f} +/-{o.std(ddof=1):7.3f} "
              f"{b.mean():14.3f} +/-{b.std(ddof=1):7.3f}")
    for dom in ["real", "synthetic"]:
        e = endp[dom]
        print(f"    {dom:10s} baseline score > 0 in {e['baseline_positive_frac']*100:5.1f}% of images "
              f"(range {e['baseline_min']:+.3f} .. {e['baseline_max']:+.3f})")
    out["endpoints"] = endp
    print("\n  INFERENCE. The baseline is a flat ImageNet-mean grey image. The classifier")
    print("  assigns it to ONE domain, so the sign-corrected target score at the baseline is")
    print("  positive for one domain and negative for the other. That asymmetry, not the")
    print("  pixel ordering, sets where each curve starts and ends.")

    # ---------------------------------------------------------------- 7
    print("\n" + "=" * 100)
    print("7. PROBABILITY SATURATION OVER THE COMPLETE RUN")
    print("=" * 100)
    cur = list(csv.DictReader(open(V / "insdel_curves_n100.csv")))
    print(f"  {'domain':10s} {'method':9s} {'curve':10s} {'>0.99':>8s} {'<0.01':>8s} "
          f"{'score q05':>10s} {'score q50':>10s} {'score q95':>10s}")
    sat = {}
    for dom in ["real", "synthetic"]:
        for meth in ["gradcam", "scorecam", "random"]:
            sel = [r for r in cur if r["domain"] == dom and r["method"] == meth]
            for cname in ["insertion", "deletion"]:
                p = np.array([float(r[f"{cname}_prob"]) for r in sel])
                s = np.array([float(r[f"{cname}_score"]) for r in sel])
                k = f"{dom}|{meth}|{cname}"
                sat[k] = {"frac_above_099": float((p > 0.99).mean()),
                          "frac_below_001": float((p < 0.01).mean()),
                          "score_q05": float(np.percentile(s, 5)),
                          "score_q50": float(np.percentile(s, 50)),
                          "score_q95": float(np.percentile(s, 95))}
                v = sat[k]
                print(f"  {dom:10s} {meth:9s} {cname:10s} {v['frac_above_099']:8.1%} "
                      f"{v['frac_below_001']:8.1%} {v['score_q05']:10.2f} "
                      f"{v['score_q50']:10.2f} {v['score_q95']:10.2f}")
    out["saturation"] = sat

    # ---------------------------------------------------------------- 4
    print("\n" + "=" * 100)
    print("4. XAI vs RANDOM — paired, per image")
    print("=" * 100)
    print("  advantage = method - random for insertion; random - method for deletion")
    print("  (both defined so that POSITIVE means the attribution method is better)\n")
    print(f"  {'domain':10s} {'metric':22s} {'method':9s} {'mean':>9s} {'median':>9s} "
          f"{'sd':>8s} {'95% CI':>20s} {'win rate':>9s}")
    vs_random = {}
    for dom in ["real", "synthetic"]:
        for key, direction, scale in METRICS:
            rnd, _ = get("random", dom, key)
            for meth in ["gradcam", "scorecam"]:
                v, _ = get(meth, dom, key)
                d = (v - rnd) if direction == "insertion" else (rnd - v)
                lo, hi = boot_ci(d)
                vs_random[f"{dom}|{key}|{meth}"] = {
                    "mean": float(d.mean()), "median": float(np.median(d)),
                    "sd": float(d.std(ddof=1)), "ci95": [lo, hi],
                    "win_rate": float((d > 0).mean()), "n": len(d)}
                print(f"  {dom:10s} {direction+' ('+scale+')':22s} {meth:9s} "
                      f"{d.mean():9.4f} {np.median(d):9.4f} {d.std(ddof=1):8.4f} "
                      f"[{lo:8.4f},{hi:8.4f}] {(d>0).mean():9.1%}")
    out["vs_random"] = vs_random

    # ---------------------------------------------------------------- 5
    print("\n" + "=" * 100)
    print("5. GRAD-CAM vs SCORECAM — paired, per image, per domain")
    print("=" * 100)
    print("  Grad-CAM advantage = GradCAM - ScoreCAM for insertion")
    print("                     = ScoreCAM - GradCAM for deletion (lower is better)\n")
    print(f"  {'domain':10s} {'metric':22s} {'GradCAM':>16s} {'ScoreCAM':>16s} "
          f"{'advantage':>10s} {'median':>9s} {'95% CI':>20s} {'GC wins':>8s}")
    head = {}
    for dom in ["real", "synthetic"]:
        for key, direction, scale in METRICS:
            g, ids_g = get("gradcam", dom, key)
            s, ids_s = get("scorecam", dom, key)
            assert ids_g == ids_s, "paired on different images"
            d = (g - s) if direction == "insertion" else (s - g)
            lo, hi = boot_ci(d)
            head[f"{dom}|{key}"] = {
                "gradcam_mean": float(g.mean()), "gradcam_sd": float(g.std(ddof=1)),
                "scorecam_mean": float(s.mean()), "scorecam_sd": float(s.std(ddof=1)),
                "advantage_mean": float(d.mean()), "advantage_median": float(np.median(d)),
                "ci95": [lo, hi], "gradcam_win_rate": float((d > 0).mean()),
                "scorecam_win_rate": float((d < 0).mean()), "ties": int((d == 0).sum()),
                "n": len(d)}
            print(f"  {dom:10s} {direction+' ('+scale+')':22s} "
                  f"{g.mean():9.4f}+/-{g.std(ddof=1):5.2f} {s.mean():9.4f}+/-{s.std(ddof=1):5.2f} "
                  f"{d.mean():10.4f} {np.median(d):9.4f} [{lo:8.4f},{hi:8.4f}] "
                  f"{(d>0).mean():8.1%}")
    out["gradcam_vs_scorecam"] = head

    # ---------------------------------------------------------------- 6
    print("\n" + "=" * 100)
    print("6. HETEROGENEITY — does the advantage change sign across domains?")
    print("=" * 100)
    print(f"  {'metric':22s} {'real advantage':>16s} {'synth advantage':>17s} {'sign flip?':>11s}")
    flips = {}
    for key, direction, scale in METRICS:
        a = head[f"real|{key}"]["advantage_mean"]
        b = head[f"synthetic|{key}"]["advantage_mean"]
        flip = (a > 0) != (b > 0)
        flips[key] = {"real": a, "synthetic": b, "sign_flip": bool(flip)}
        print(f"  {direction+' ('+scale+')':22s} {a:16.4f} {b:17.4f} "
              f"{'YES' if flip else 'no':>11s}")
    out["domain_sign_flips"] = flips

    print(f"\n  per-image AUC quantiles (class-score metric, the unsaturated one):")
    print(f"  {'domain':10s} {'method':9s} {'curve':10s} " +
          "".join(f"{q:>9s}" for q in ["min", "q25", "median", "q75", "max"]))
    quant = {}
    for dom in ["real", "synthetic"]:
        for meth in ["gradcam", "scorecam", "random"]:
            for key, direction, scale in [("ins_auc_score", "insertion", "score"),
                                          ("del_auc_score", "deletion", "score")]:
                v, _ = get(meth, dom, key)
                qs = np.percentile(v, [0, 25, 50, 75, 100])
                quant[f"{dom}|{meth}|{key}"] = qs.tolist()
                print(f"  {dom:10s} {meth:9s} {direction:10s} " +
                      "".join(f"{x:9.3f}" for x in qs))
    out["quantiles"] = quant

    p = V / "insdel_audit_n100.json"
    json.dump(out, open(p, "w"), indent=2)
    print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()
