# Final report figure for the Phase H sanity checks.
#
# Everything is read from the CSVs produced by the runs; nothing is typed in.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/figure_sanity_v2.py

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / "outputs/v2/validation"
FIG = ROOT / "outputs/figures/v2_validation"
STEPS = ["classifier", "layer4", "layer3", "layer2", "layer1"]
XLAB = ["classifier", "+layer4", "+layer3", "+layer2", "+layer1\n(all)"]
THR = 0.30

SERIES = [("Grad-CAM (layer3)", "sanity_v2_gradcam.csv", "gradcam", "#2b6cb0"),
          ("ScoreCAM (layer4)", "sanity_v2_scorecam.csv", "scorecam", "#2f855a"),
          ("Integrated Gradients", "sanity_v2_ig.csv", "ig", "#c53030")]


def load(fname, method):
    rows = [r for r in csv.DictReader(open(V / fname)) if r["method"] == method]
    out = {}
    for dom in ["real", "synthetic"]:
        mean, sd, deg, n = [], [], [], []
        for st in STEPS:
            sel = [r for r in rows if r["domain"] == dom and r["step"] == st]
            v = np.array([float(r["rho"]) for r in sel])
            mean.append(v.mean()); sd.append(v.std(ddof=1)); n.append(len(v))
            deg.append(sum(int(r.get("degenerate", 0)) for r in sel)
                       if "degenerate" in sel[0] else int((v == 0.0).sum()))
        out[dom] = {"mean": np.array(mean), "sd": np.array(sd),
                    "deg": deg, "n": n[0]}
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data = {name: load(f, m) for name, f, m, _ in SERIES}

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8),
                             gridspec_kw={"width_ratios": [1, 1, 0.75]})
    x = np.arange(len(STEPS))

    for ax, dom, title in [(axes[0], "real", "Cityscapes (real)"),
                           (axes[1], "synthetic", "GTA5 (synthetic)")]:
        ax.axhspan(-THR, THR, color="0.92", zorder=0)
        ax.axhline(THR, color="0.45", ls="--", lw=1, zorder=1)
        ax.axhline(-THR, color="0.45", ls="--", lw=1, zorder=1)
        ax.axhline(0, color="0.2", lw=0.8, zorder=1)
        for name, _, _, c in SERIES:
            d = data[name][dom]
            ax.plot(x, d["mean"], "o-", color=c, ms=5, lw=1.8, label=name, zorder=3)
            ax.fill_between(x, d["mean"] - d["sd"], d["mean"] + d["sd"],
                            color=c, alpha=0.13, zorder=2)
        ax.set_xticks(x); ax.set_xticklabels(XLAB, fontsize=8)
        ax.set_xlabel("parameters randomized (cascading, output to input)", fontsize=9)
        ax.set_ylim(-0.62, 0.95)
        ax.set_title(title, fontsize=10)
        if dom == "real":
            ax.set_ylabel("Spearman ρ vs the trained-model map", fontsize=9)
            ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
        ax.text(0.02, THR + 0.02, "acceptance band  |ρ| < 0.30", fontsize=7.5,
                color="0.35", transform=ax.get_yaxis_transform())

    # degenerate maps: a constant map cannot be rank-correlated and is recorded as rho = 0,
    # so its frequency has to be visible next to the curves.
    ax = axes[2]
    w = 0.26
    for i, (name, _, _, c) in enumerate(SERIES):
        vals = [data[name]["real"]["deg"][j] + data[name]["synthetic"]["deg"][j]
                for j in range(len(STEPS))]
        ax.bar(x + (i - 1) * w, vals, w, color=c, label=name)
    ax.set_xticks(x); ax.set_xticklabels(XLAB, fontsize=8)
    ax.set_ylabel("constant (degenerate) maps, out of 200", fontsize=9)
    ax.set_xlabel("parameters randomized", fontsize=9)
    ax.set_title("Degenerate maps per stage", fontsize=10)
    ax.legend(fontsize=7.5)

    n = data[SERIES[0][0]]["real"]["n"]
    fig.suptitle(
        f"Cascading parameter randomization (Adebayo et al. 2018) — corrected V2 classifier, "
        f"N = {n} per domain\n"
        f"Lower |ρ| after randomization means the attribution depends more on the learned "
        f"parameters. Acceptance: mean |ρ| < 0.30 at full randomization, in both domains.",
        fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    out = FIG / "fig_sanity_method_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()

    # machine-readable companion so the figure's numbers are traceable
    summary = {}
    for name, f, m, _ in SERIES:
        summary[name] = {dom: {"mean_rho_by_step": data[name][dom]["mean"].round(6).tolist(),
                               "sd_by_step": data[name][dom]["sd"].round(6).tolist(),
                               "degenerate_by_step": data[name][dom]["deg"],
                               "n": data[name][dom]["n"],
                               "final_mean_rho": float(data[name][dom]["mean"][-1]),
                               "passes": bool(abs(data[name][dom]["mean"][-1]) < THR)}
                         for dom in ["real", "synthetic"]}
    json.dump({"threshold": THR, "steps": STEPS, "series": summary},
              open(FIG / "fig_sanity_method_comparison.json", "w"), indent=2)
    print(f"  saved -> {out}")
    print(f"  saved -> {FIG/'fig_sanity_method_comparison.json'}")
    for name in summary:
        r, s = summary[name]["real"], summary[name]["synthetic"]
        print(f"  {name:22s} final rho real {r['final_mean_rho']:+.4f} "
              f"synth {s['final_mean_rho']:+.4f}  -> "
              f"{'PASS' if r['passes'] and s['passes'] else 'FAIL'}")


if __name__ == "__main__":
    main()
