# Post-run audit of the contiguous-random deletion control.
#
# Reads:  outputs/v2/validation/insdel_auc_n100.csv        (Phase I, READ ONLY)
#         outputs/v2/validation/insdel_curves_n100.csv     (Phase I, READ ONLY)
#         .../control_contiguous/contiguous_random_control_n50_{auc,curves}.csv
# Writes: .../control_contiguous/contiguous_control_audit_n50.json
#
# Nothing in the Phase I directory is opened for writing. The three pre-existing methods are
# taken from the completed Phase I run and are NOT recomputed.
#
# DIRECTION, unchanged from Phase I: deletion AUC LOWER is better.
# Bootstrap CIs are DESCRIPTIVE, added in the audit; no significance test was pre-registered.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/audit_contiguous_control.py

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
P1 = ROOT / "outputs/v2/validation"
CD = P1 / "control_contiguous"
BOOT_SEED = 20260813
N_BOOT = 10000
KEYS = [("del_auc_prob", "deletion AUC (probability, PRIMARY)"),
        ("del_auc_score", "deletion AUC (class score, SECONDARY)")]
LAB = {"gradcam": "Grad-CAM", "scorecam": "ScoreCAM",
       "random": "scattered random", "contiguous_random": "contiguous random"}


def boot_ci(d, seed=BOOT_SEED, n=N_BOOT):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ctrl = list(csv.DictReader(open(CD / "contiguous_random_control_n50_auc.csv")))
    ids = [r["image_id"] for r in ctrl]
    p1 = list(csv.DictReader(open(P1 / "insdel_auc_n100.csv")))
    out = {"role": "diagnostic control audit", "n": len(ids), "domain": "synthetic",
           "direction": "deletion AUC LOWER is better",
           "n_bootstrap": N_BOOT, "bootstrap_seed": BOOT_SEED,
           "phase_i_files_modified": False}

    print("=" * 104)
    print("CONTIGUOUS-RANDOM CONTROL - post-run audit")
    print("=" * 104)

    # ------------------------------------------------------------------ 0 integrity
    print("\n0. INTEGRITY")
    ck = []
    ck.append(("50 control images, all distinct", len(ids) == 50 == len(set(ids))))
    p1_synth = {r["image_id"] for r in p1 if r["domain"] == "synthetic"}
    ck.append(("all 50 belong to the Phase I synthetic set", set(ids) <= p1_synth))
    fps = {r["config_fingerprint"] for r in ctrl}
    ck.append((f"one control fingerprint ({fps.pop() if len(fps)==1 else fps})", len(fps) <= 1))
    seeds = [int(r["growth_seed"]) for r in ctrl]
    ck.append(("growth seeds all distinct", len(set(seeds)) == 50))

    # every method must share the same original and baseline score per image
    def get(meth, key):
        if meth == "contiguous_random":
            d = {r["image_id"]: float(r[key]) for r in ctrl}
        else:
            d = {r["image_id"]: float(r[key]) for r in p1
                 if r["method"] == meth and r["domain"] == "synthetic"}
        return np.array([d[i] for i in ids])

    spread_o = max(np.abs(get(m, "score_original") - get("gradcam", "score_original")).max()
                   for m in ["scorecam", "random", "contiguous_random"])
    spread_b = max(np.abs(get(m, "score_baseline") - get("gradcam", "score_baseline")).max()
                   for m in ["scorecam", "random", "contiguous_random"])
    ck.append((f"identical original score across all 4 methods (max diff {spread_o:.2e})",
               spread_o < 1e-6))
    ck.append((f"identical baseline score across all 4 methods (max diff {spread_b:.2e})",
               spread_b < 1e-6))

    # reconstruct the control AUCs from the stored curves
    cur = list(csv.DictReader(open(CD / "contiguous_random_control_n50_curves.csv")))
    by = {}
    for r in cur:
        by.setdefault(r["image_id"], []).append(r)
    worst = 0.0
    for iid, rr in by.items():
        rr.sort(key=lambda r: int(r["step"]))
        f = np.array([float(r["fraction"]) for r in rr])
        for key, col in [("del_auc_prob", "deletion_prob"), ("del_auc_score", "deletion_score"),
                         ("ins_auc_prob", "insertion_prob"), ("ins_auc_score", "insertion_score")]:
            y = np.array([float(r[col]) for r in rr])
            stored = float([r for r in ctrl if r["image_id"] == iid][0][key])
            worst = max(worst, abs(float(np.trapezoid(y, f)) - stored))
    ck.append((f"every control AUC recomputes from its stored curve (max diff {worst:.2e})",
               worst < 1e-5))
    ck.append(("curve rows = 50 x 225", len(cur) == 50 * 225))
    for name, ok in ck:
        print(f"  [{'PASS' if ok else 'FAIL':4s}] {name}")
    out["integrity"] = [{"check": n, "pass": bool(o)} for n, o in ck]
    out["reconstruction_max_abs_diff"] = worst

    # ------------------------------------------------------------------ 1 distributions
    print("\n1. DISTRIBUTION OF PER-IMAGE DELETION AUC over the 50 synthetic images")
    dist = {}
    for key, title in KEYS:
        print(f"\n  {title}   (lower is better)")
        print(f"    {'method':20s} {'mean':>9s} {'median':>9s} {'sd':>8s} {'min':>9s} "
              f"{'q25':>9s} {'q75':>9s} {'max':>9s}")
        for m in ["gradcam", "scorecam", "random", "contiguous_random"]:
            v = get(m, key)
            q = np.percentile(v, [0, 25, 50, 75, 100])
            dist[f"{key}|{m}"] = {"mean": float(v.mean()), "median": float(np.median(v)),
                                  "sd": float(v.std(ddof=1)), "min": float(q[0]),
                                  "q25": float(q[1]), "q75": float(q[3]), "max": float(q[4]),
                                  "n": len(v)}
            print(f"    {LAB[m]:20s} {v.mean():9.4f} {np.median(v):9.4f} {v.std(ddof=1):8.4f} "
                  f"{q[0]:9.4f} {q[1]:9.4f} {q[3]:9.4f} {q[4]:9.4f}")
    out["distributions"] = dist

    # ------------------------------------------------------------------ 2 pairwise
    PAIRS = [("gradcam", "random"), ("gradcam", "contiguous_random"),
             ("scorecam", "random"), ("scorecam", "contiguous_random"),
             ("contiguous_random", "random")]
    print("\n2. PAIRWISE COMPARISONS, paired per image")
    print("   advantage = baseline AUC - method AUC   (positive = the method deletes better,")
    print("   because for deletion a LOWER AUC is better)")
    pair = {}
    for key, title in KEYS:
        print(f"\n  {title}")
        print(f"    {'comparison':44s} {'mean d':>9s} {'med d':>9s} {'sd d':>8s} "
              f"{'95% CI':>21s} {'win':>10s} {'loss':>10s} {'tie':>5s}")
        for a, b in PAIRS:
            va, vb = get(a, key), get(b, key)
            d = vb - va                       # positive: a has the lower (better) AUC
            lo, hi = boot_ci(d)
            w, l, t = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
            pair[f"{key}|{a}_vs_{b}"] = {
                "method": a, "baseline": b,
                "method_mean": float(va.mean()), "method_median": float(np.median(va)),
                "method_sd": float(va.std(ddof=1)),
                "baseline_mean": float(vb.mean()), "baseline_median": float(np.median(vb)),
                "baseline_sd": float(vb.std(ddof=1)),
                "paired_mean_diff": float(d.mean()),
                "paired_median_diff": float(np.median(d)),
                "paired_sd_diff": float(d.std(ddof=1)),
                "ci95": [lo, hi], "wins": w, "losses": l, "ties": t,
                "win_pct": 100.0 * w / len(d), "n": len(d)}
            print(f"    {LAB[a]+' vs '+LAB[b]:44s} {d.mean():9.4f} {np.median(d):9.4f} "
                  f"{d.std(ddof=1):8.4f} [{lo:9.4f},{hi:9.4f}] "
                  f"{w:4d} ({100*w/len(d):3.0f}%) {l:4d} ({100*l/len(d):3.0f}%) {t:5d}")
    out["pairwise"] = pair

    # ------------------------------------------------------------------ 3 the question
    print("\n3. THE HYPOTHESIS, stated as the five requested numbers")
    hyp = {}
    for key, title in KEYS:
        print(f"\n  {title}")
        for letter, (a, b) in zip("ABCD", [("gradcam", "random"),
                                           ("gradcam", "contiguous_random"),
                                           ("scorecam", "random"),
                                           ("scorecam", "contiguous_random")]):
            p = pair[f"{key}|{a}_vs_{b}"]
            hyp[f"{key}|{letter}"] = p["win_pct"]
            print(f"    {letter})  {LAB[a]:16s} beats {LAB[b]:18s} on "
                  f"{p['wins']:3d}/50 images = {p['win_pct']:5.1f}%")
        rnd, con = get("random", key).mean(), get("contiguous_random", key).mean()
        hyp[f"{key}|E_scattered_mean"] = float(rnd)
        hyp[f"{key}|E_contiguous_mean"] = float(con)
        hyp[f"{key}|E_shift"] = float(con - rnd)
        print(f"    E)  random baseline AUC moves {rnd:.4f} (scattered) -> {con:.4f} "
              f"(contiguous), shift {con-rnd:+.4f}")
    out["hypothesis_numbers"] = hyp

    # ------------------------------------------------------------------ 4 insertion, for completeness
    print("\n4. INSERTION, reported for completeness (higher is better) - NOT the hypothesis")
    ins = {}
    for key in ["ins_auc_prob", "ins_auc_score"]:
        print(f"  {key}: " + "  ".join(
            f"{LAB[m]} {get(m,key).mean():.4f}" for m in
            ["gradcam", "scorecam", "random", "contiguous_random"]))
        for m in ["gradcam", "scorecam", "random", "contiguous_random"]:
            ins[f"{key}|{m}"] = float(get(m, key).mean())
    out["insertion_means"] = ins

    # ------------------------------------------------------------------ 5 undershoot
    # OBSERVATION ADDED DURING THE AUDIT, not a criterion and not a gate. The mean deletion
    # curves fall BELOW the score of the fully-grey baseline itself (-2.7343). A partially
    # perturbed image cannot contain less domain evidence than the baseline, so any
    # undershoot means the perturbation is INJECTING a cue rather than only removing one.
    # This is measured for all four orderings so the comparison is even-handed.
    print("\n5. UNDERSHOOT BELOW THE GREY-BASELINE SCORE (-2.7343)")
    print("   a curve dipping below the baseline means the perturbation adds evidence for")
    print("   'real', it does not merely remove evidence for 'synthetic'")
    print(f"    {'method':20s} {'min score, mean':>16s} {'worst image':>13s} "
          f"{'images dipping below':>21s}")
    under = {}
    p1_by = {}
    for r in csv.DictReader(open(P1 / "insdel_curves_n100.csv")):
        if r["domain"] == "synthetic":
            p1_by.setdefault((r["image_id"], r["method"]), []).append(r)
    for m in ["gradcam", "scorecam", "random", "contiguous_random"]:
        mins = []
        for iid in ids:
            rr = by[iid] if m == "contiguous_random" else p1_by[(iid, m)]
            rr = sorted(rr, key=lambda r: int(r["step"]))
            mins.append(min(float(r["deletion_score"]) for r in rr))
        mins = np.array(mins)
        base = -2.734348
        under[m] = {"min_score_mean": float(mins.mean()), "min_score_worst": float(mins.min()),
                    "frac_below_baseline": float((mins < base - 1e-4).mean()),
                    "mean_undershoot": float((base - mins).clip(0).mean())}
        print(f"    {LAB[m]:20s} {mins.mean():16.4f} {mins.min():13.4f} "
              f"{100*(mins < base-1e-4).mean():20.0f}%")
    out["undershoot_below_baseline"] = under

    p = CD / "contiguous_control_audit_n50.json"
    json.dump(out, open(p, "w"), indent=2)
    print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()
