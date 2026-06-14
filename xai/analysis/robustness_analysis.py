"""
Robustness analysis for spatial and semantic DGS.

Tests how stable the DGS estimates are as a function of sample size.
Uses repeated random subsampling from the existing 20+20 image results —
no model inference is needed.

Sample sizes tested: N = 5, 10, 15, 20 images per domain.
For each N, 50 random subsets are drawn.  At N=20 only one subset exists
(the full data, deterministic).

Two DGS metrics are evaluated:
  spatial_dgs_cohen   — mean Cohen's d across 9 spatial metrics
                         (from pattern_analysis.csv)
  semantic_dgs_cohen  — mean |Cohen's d| on mass fractions, stable classes only
                         (from semantic_overlap_cityscapes.csv + semantic_overlap_gta5.csv)

Outputs:
  outputs/results/csv/robustness_analysis.csv
  outputs/results/json/robustness_summary.json
  outputs/figures/09_dgs/robustness_dgs.png
"""

import csv, json, random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

#  config 
PATTERN_CSV  = Path("outputs/results/csv/pattern_analysis.csv")
REAL_CSV     = Path("outputs/results/csv/semantic_overlap_cityscapes.csv")
SYNTH_CSV    = Path("outputs/results/csv/semantic_overlap_gta5.csv")
OUT_CSV      = Path("outputs/results/csv")
OUT_JSON     = Path("outputs/results/json")
OUT_FIG      = Path("outputs/figures/09_dgs")
SAMPLE_SIZES = [5, 10, 15, 20]
N_REPEATS    = 50   # repeats per sample size (1 repeat used for N=20)
RANDOM_SEED  = 42
MIN_N_STABLE = 5    # same threshold as semantic_dgs.py

SPATIAL_METRICS = ["tl", "tr", "bl", "br", "cb_ratio", "h_entropy", "v_entropy", "gini", "edge_score"]
STABLE_CLASSES  = ["road", "sidewalk", "building", "pole", "vegetation", "terrain", "person", "car"]
OUT_CSV.mkdir(parents=True, exist_ok=True)
OUT_JSON.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)
# 


def pooled_std(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2))


def compute_cohen_d(a, b):
    sp = pooled_std(a, b)
    if np.isnan(sp) or sp == 0:
        return float("nan")
    return abs(float(np.mean(a) - np.mean(b)) / sp)


def spatial_dgs_cohen(real_rows, synth_rows):
    """Compute spatial DGS_cohen from subsets of pattern_analysis rows."""
    ds = []
    for m in SPATIAL_METRICS:
        r = [float(row[m]) for row in real_rows]
        s = [float(row[m]) for row in synth_rows]
        d = compute_cohen_d(r, s)
        if not np.isnan(d):
            ds.append(d)
    return float(np.mean(ds)) if ds else float("nan")


def semantic_dgs_cohen(real_rows, synth_rows):
    """Compute semantic SDGS_cohen from subsets of semantic overlap rows."""
    ds = []
    for cls in STABLE_CLASSES:
        r_vals = [float(row[f"{cls}_mass"]) for row in real_rows
                  if row.get(f"{cls}_mass", "nan") != "nan"]
        s_vals = [float(row[f"{cls}_mass"]) for row in synth_rows
                  if row.get(f"{cls}_mass", "nan") != "nan"]
        if len(r_vals) >= MIN_N_STABLE and len(s_vals) >= MIN_N_STABLE:
            d = compute_cohen_d(s_vals, r_vals)
            if not np.isnan(d):
                ds.append(d)
    return float(np.mean(ds)) if ds else float("nan")


if __name__ == "__main__":
    rng = random.Random(RANDOM_SEED)

    pattern_rows = list(csv.DictReader(open(PATTERN_CSV)))
    real_pat  = [r for r in pattern_rows if r["domain"] == "real"]
    synth_pat = [r for r in pattern_rows if r["domain"] == "synth"]

    real_sem  = list(csv.DictReader(open(REAL_CSV)))
    synth_sem = list(csv.DictReader(open(SYNTH_CSV)))

    print(f"Spatial data:  {len(real_pat)} real, {len(synth_pat)} synth")
    print(f"Semantic data: {len(real_sem)} real, {len(synth_sem)} synth")
    print(f"Sample sizes:  {SAMPLE_SIZES}  |  Repeats: {N_REPEATS}\n")

    records = []

    for n in SAMPLE_SIZES:
        repeats = 1 if n == len(real_pat) else N_REPEATS
        sp_vals, sm_vals = [], []

        for rep in range(repeats):
            r_pat = rng.sample(real_pat,  min(n, len(real_pat)))
            s_pat = rng.sample(synth_pat, min(n, len(synth_pat)))
            r_sem = rng.sample(real_sem,  min(n, len(real_sem)))
            s_sem = rng.sample(synth_sem, min(n, len(synth_sem)))

            sp = spatial_dgs_cohen(r_pat, s_pat)
            sm = semantic_dgs_cohen(r_sem, s_sem)
            sp_vals.append(sp)
            sm_vals.append(sm)

            records.append({
                "n_per_domain": n,
                "repeat":       rep + 1,
                "spatial_dgs_cohen":  round(sp, 4),
                "semantic_dgs_cohen": round(sm, 4) if not np.isnan(sm) else "nan",
            })

        sp_ok = [v for v in sp_vals if not np.isnan(v)]
        sm_ok = [v for v in sm_vals if not np.isnan(v)]
        print(f"N={n:2d}  repeats={repeats:2d}  "
              f"spatial: {np.mean(sp_ok):.3f} ± {np.std(sp_ok):.3f}  "
              f"semantic: {np.mean(sm_ok):.3f} ± {np.std(sm_ok):.3f}")

    # save CSV
    csv_path = OUT_CSV / "robustness_analysis.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n_per_domain","repeat","spatial_dgs_cohen","semantic_dgs_cohen"])
        w.writeheader()
        w.writerows(records)
    print(f"\nsaved -> {csv_path}")

    # summary JSON
    summary = {}
    for n in SAMPLE_SIZES:
        subset = [r for r in records if r["n_per_domain"] == n]
        sp = [float(r["spatial_dgs_cohen"])  for r in subset]
        sm = [float(r["semantic_dgs_cohen"]) for r in subset if r["semantic_dgs_cohen"] != "nan"]
        summary[f"n_{n}"] = {
            "n_per_domain": n,
            "n_repeats":    len(subset),
            "spatial": {
                "mean": round(float(np.mean(sp)), 4),
                "std":  round(float(np.std(sp)),  4),
                "min":  round(float(np.min(sp)),  4),
                "max":  round(float(np.max(sp)),  4),
            },
            "semantic": {
                "mean": round(float(np.mean(sm)), 4) if sm else "nan",
                "std":  round(float(np.std(sm)),  4) if sm else "nan",
                "min":  round(float(np.min(sm)),  4) if sm else "nan",
                "max":  round(float(np.max(sm)),  4) if sm else "nan",
            },
        }

    json_path = OUT_JSON / "robustness_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved -> {json_path}")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)

    for ax_idx, (metric_key, label, full_val, color) in enumerate([
        ("spatial_dgs_cohen",  "Spatial DGS$_\\mathrm{cohen}$",  0.7776, "#2166ac"),
        ("semantic_dgs_cohen", "Semantic DGS$_\\mathrm{cohen}$", 0.6297, "#d6604d"),
    ]):
        ax = axes[ax_idx]
        means, stds, mins_v, maxs_v = [], [], [], []
        for n in SAMPLE_SIZES:
            vals = [float(r[metric_key]) for r in records
                    if r["n_per_domain"] == n and r[metric_key] != "nan"]
            means.append(np.mean(vals))
            stds.append(np.std(vals))
            mins_v.append(np.min(vals))
            maxs_v.append(np.max(vals))

        ax.plot(SAMPLE_SIZES, means, "o-", color=color, linewidth=1.8, markersize=5, label="mean")
        ax.fill_between(SAMPLE_SIZES,
                        [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)],
                        alpha=0.20, color=color, label="±1 std")
        ax.fill_between(SAMPLE_SIZES, mins_v, maxs_v,
                        alpha=0.10, color=color, label="[min, max]")
        ax.axhline(full_val, color=color, linestyle="--", linewidth=1.0,
                   label=f"full N=20 ({full_val:.3f})")
        ax.set_xticks(SAMPLE_SIZES)
        ax.set_xlabel("Images per domain (N)", fontsize=9)
        ax.set_ylabel("DGS score", fontsize=9)
        ax.set_title(f"{label}\n(mean ± std, {N_REPEATS} random subsets per N)", fontsize=9)
        ax.legend(fontsize=8)
        ax.set_ylim(bottom=0)

    plt.suptitle(
        f"DGS robustness to sample size (N = {', '.join(map(str, SAMPLE_SIZES))} images/domain)\n"
        f"{N_REPEATS} random subsets per N, seed={RANDOM_SEED}",
        fontsize=9
    )
    plt.tight_layout()
    fig_path = OUT_FIG / "robustness_dgs.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {fig_path}")
    print("\nDone.")
