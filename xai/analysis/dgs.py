"""
Prototype Domain Gap Score (DGS) — Phase 3 Task 4.

Loads per-image spatial statistics from pattern_analysis.csv and computes
three DGS variants. This is a research prototype; the exact formulation
is not yet finalized.

Scientific motivation: Ben-David et al. (2010) bound the domain gap by the
accuracy of a binary domain classifier. We use the classifier's attribution
maps (Grad-CAM) to locate where the gap lives spatially. The DGS aggregates
those spatial differences into a single scalar and a per-feature breakdown.

Three formulations:
  DGS_raw    — mean absolute gap across metrics (not scale-normalized; use
                only for intuition since metrics have different ranges)
  DGS_cohen  — mean Cohen's d across metrics (gap / pooled std); scale-free,
                directly comparable across metrics, interpretable as effect size
  DGS_snr    — signal-to-noise weighted average: each metric's weight is its
                Cohen's d squared; discriminative metrics dominate the score

The per-feature breakdown from DGS_cohen is the most useful result —
it shows WHICH spatial features drive the domain gap most.
"""

import csv, json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# - config -
OUT_DIR    = Path("outputs/figures/09_dgs")
DATA_CSV   = Path("outputs/results/csv/pattern_analysis.csv")
OUT_JSON   = Path("outputs/results/json")
METRIC_KEYS = ["tl", "tr", "bl", "br", "cb_ratio", "h_entropy", "v_entropy", "gini", "edge_score"]

# human-readable labels for plotting
LABELS = {
    "tl":         "quadrant TL",
    "tr":         "quadrant TR",
    "bl":         "quadrant BL",
    "br":         "quadrant BR",
    "cb_ratio":   "center/border",
    "h_entropy":  "horiz. entropy",
    "v_entropy":  "vert. entropy",
    "gini":       "Gini conc.",
    "edge_score": "edge attention",
}



def load_stats(csv_path):
    # returns {domain: {metric: [values...]}}
    data = {"real": {k: [] for k in METRIC_KEYS},
            "synth": {k: [] for k in METRIC_KEYS}}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            domain = row["domain"]
            if domain not in data:
                continue
            for k in METRIC_KEYS:
                v = row.get(k, "")
                try:
                    data[domain][k].append(float(v))
                except (ValueError, TypeError):
                    pass  # nan or missing — skip
    return data


def cohen_d(real_vals, synth_vals):
    # standard Cohen's d: gap / pooled std
    # uses unbiased pooled std (n-1 denominator)
    mr = np.mean(real_vals)
    ms = np.mean(synth_vals)
    sr = np.std(real_vals, ddof=1)
    ss = np.std(synth_vals, ddof=1)
    nr, ns = len(real_vals), len(synth_vals)
    pooled = np.sqrt(((nr - 1) * sr**2 + (ns - 1) * ss**2) / (nr + ns - 2))
    return float(abs(mr - ms) / (pooled + 1e-8))


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.mkdir(parents=True, exist_ok=True)

    if not DATA_CSV.exists():
        print(f"[ERROR] {DATA_CSV} not found — run xai/pattern_analysis.py first.")
        raise SystemExit(1)

    print(f"Loading {DATA_CSV} ...")
    data = load_stats(DATA_CSV)
    n_real  = len(data["real"][METRIC_KEYS[0]])
    n_synth = len(data["synth"][METRIC_KEYS[0]])
    print(f"  {n_real} real images, {n_synth} synth images")

    #  per-metric statistics 
    per_metric = {}
    for k in METRIC_KEYS:
        rv = np.array(data["real"][k])
        sv = np.array(data["synth"][k])
        gap = abs(rv.mean() - sv.mean())
        d   = cohen_d(rv, sv)
        per_metric[k] = {
            "real_mean":  float(rv.mean()),
            "real_std":   float(rv.std(ddof=1)),
            "synth_mean": float(sv.mean()),
            "synth_std":  float(sv.std(ddof=1)),
            "gap":        gap,
            "cohen_d":    d,
        }

    #  DGS variants 
    gaps    = np.array([per_metric[k]["gap"]     for k in METRIC_KEYS])
    cohens  = np.array([per_metric[k]["cohen_d"] for k in METRIC_KEYS])

    DGS_raw   = float(gaps.mean())
    DGS_cohen = float(cohens.mean())
    # SNR-weighted: each metric weight proportional to Cohen's d squared
    weights   = cohens ** 2
    DGS_snr   = float(np.dot(weights, gaps) / (weights.sum() + 1e-8))

    #  print results 
    print("\n--- Per-feature breakdown ---")
    print(f"  {'metric':<16}  {'real':>8}  {'synth':>8}  {'gap':>7}  {'Cohen d':>9}")
    print(f"  {'-'*55}")
    for k in sorted(METRIC_KEYS, key=lambda k: per_metric[k]["cohen_d"], reverse=True):
        pm = per_metric[k]
        print(f"  {k:<16}  {pm['real_mean']:>8.4f}  {pm['synth_mean']:>8.4f}  "
              f"{pm['gap']:>7.4f}  {pm['cohen_d']:>9.4f}")

    print("\n--- Domain Gap Score variants ---")
    print(f"  DGS_raw    = {DGS_raw:.4f}  (mean absolute gap; NOT scale-normalized)")
    print(f"  DGS_cohen  = {DGS_cohen:.4f}  (mean Cohen's d; scale-free effect size)")
    print(f"  DGS_snr    = {DGS_snr:.4f}  (SNR-weighted gap; discriminative features dominate)")

    print("\n  Interpretation of DGS_cohen (effect size convention):")
    if DGS_cohen < 0.2:
        print("  < 0.2 — small effect")
    elif DGS_cohen < 0.5:
        print("  0.2–0.5 — medium effect")
    elif DGS_cohen < 0.8:
        print("  0.5–0.8 — large effect")
    else:
        print("  > 0.8 — very large effect")

    #  save JSON 
    result = {
        "n_real":    n_real,
        "n_synth":   n_synth,
        "DGS_raw":   DGS_raw,
        "DGS_cohen": DGS_cohen,
        "DGS_snr":   DGS_snr,
        "per_metric": per_metric,
    }
    out_json = OUT_JSON / "dgs_results.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved -> {out_json}")

    #  figure: Cohen's d per feature (horizontal bar chart) 
    sorted_keys = sorted(METRIC_KEYS, key=lambda k: per_metric[k]["cohen_d"])
    y = np.arange(len(sorted_keys))
    d_vals = [per_metric[k]["cohen_d"] for k in sorted_keys]
    ylabels = [LABELS[k] for k in sorted_keys]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.barh(y, d_vals, color="#3a86ff", edgecolor="white")
    # annotate value
    for bar, val in zip(bars, d_vals):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", fontsize=8)
    # reference lines (Cohen 1988 thresholds)
    for thresh, label in [(0.2, "small"), (0.5, "medium"), (0.8, "large")]:
        ax.axvline(thresh, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.text(thresh + 0.01, -0.6, label, color="gray", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlabel("Cohen's d (effect size)", fontsize=9)
    ax.set_title(
        f"Domain Gap Score — per-feature Cohen's d\n"
        f"DGS_cohen = {DGS_cohen:.3f}  (mean over {len(METRIC_KEYS)} spatial metrics)\n"
        f"multiscale Grad-CAM, {n_real} real + {n_synth} synth images",
        fontsize=9
    )
    plt.tight_layout()
    fig_path = OUT_DIR / "dgs_cohensd.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {fig_path}")

    #  figure: real vs synth mean per metric (normalized to [0,1] range for comparability) 
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(METRIC_KEYS))
    real_means  = np.array([per_metric[k]["real_mean"]  for k in METRIC_KEYS])
    synth_means = np.array([per_metric[k]["synth_mean"] for k in METRIC_KEYS])
    real_stds   = np.array([per_metric[k]["real_std"]   for k in METRIC_KEYS])
    synth_stds  = np.array([per_metric[k]["synth_std"]  for k in METRIC_KEYS])

    ax.bar(x - 0.2, real_means,  0.35, yerr=real_stds,  label="real",  color="#3a86ff", capsize=4)
    ax.bar(x + 0.2, synth_means, 0.35, yerr=synth_stds, label="synth", color="#ff4757", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[k] for k in METRIC_KEYS], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("metric value", fontsize=9)
    ax.legend(fontsize=9)
    ax.set_title(
        "Spatial attention metrics: real vs synthetic\n"
        f"(multiscale Grad-CAM, {n_real}+{n_synth} images, error bars = 1 std)",
        fontsize=9
    )
    plt.tight_layout()
    fig2_path = OUT_DIR / "dgs_metric_comparison.png"
    plt.savefig(fig2_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {fig2_path}")

    print("\nDone.")
