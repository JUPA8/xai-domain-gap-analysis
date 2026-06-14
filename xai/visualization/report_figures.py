"""
Academic-quality figures for the final report.
Loads existing data (CSVs, JSONs, pre-saved mean maps) and produces
clean, consistently styled figures for inclusion in the LaTeX report.
Run from project root.
"""

import sys, json, csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

OUT     = Path("outputs/figures/10_report_figures")
DGS_DIR = Path("outputs/figures/07_pattern_analysis")
CSV_DIR = Path("outputs/results/csv")
JSON_DIR = Path("outputs/results/json")
OUT.mkdir(parents=True, exist_ok=True)

# matplotlib style — small fonts for academic single-column figures
plt.rcParams.update({
    "font.size":        9,
    "axes.titlesize":   9,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  8,
    "figure.dpi":       150,
})

BLUE   = "#2196F3"
ORANGE = "#FF5722"
GREY   = "#9E9E9E"


# Fig 1: Real vs Synth mean Grad-CAM (layer3) side-by-side
def fig_mean_gradcam():
    real_path  = DGS_DIR / "pattern_real_mean.png"
    synth_path = DGS_DIR / "pattern_synth_mean.png"
    if not real_path.exists() or not synth_path.exists():
        print(f"  [skip] mean map PNGs not found — run semantic_overlap.py first")
        return

    real_img  = np.array(Image.open(real_path))
    synth_img = np.array(Image.open(synth_path))

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].imshow(real_img);  axes[0].set_title("Real (Cityscapes)\nmean Grad-CAM layer3, N=20", fontsize=9)
    axes[1].imshow(synth_img); axes[1].set_title("Synthetic (GTA5)\nmean Grad-CAM layer3, N=20", fontsize=9)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout(pad=1.0)
    p = OUT / "fig_mean_gradcam_comparison.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved -> {p}")


# Fig 2: DGS Cohen's d per metric — with effect size bands
def fig_dgs_breakdown():
    data  = json.load(open("outputs/results/json/dgs_final.json"))
    pm    = data["per_metric"]
    dgs   = data["DGS_cohen"]

    metric_labels = {
        "tl":         "top-left\nmass",
        "tr":         "top-right\nmass",
        "bl":         "bottom-left\nmass",
        "br":         "bottom-right\nmass",
        "cb_ratio":   "centre-border\nratio",
        "h_entropy":  "horiz.\nentropy",
        "v_entropy":  "vert.\nentropy",
        "gini":       "Gini\nconc.",
        "edge_score": "edge\nscore",
    }
    metrics = list(pm.keys())
    ds = [pm[m]["cohen_d"] for m in metrics]
    labels = [metric_labels[m] for m in metrics]

    colors = []
    for d in ds:
        if d < 0.2:   colors.append("#BDBDBD")   # negligible
        elif d < 0.5: colors.append("#90CAF9")   # small
        elif d < 0.8: colors.append("#42A5F5")   # medium
        else:          colors.append("#1565C0")   # large

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(metrics))
    bars = ax.bar(x, ds, color=colors, edgecolor="white", linewidth=0.5, width=0.65)

    # effect size threshold lines
    for thresh, lbl, ls in [(0.2, "small", ":"), (0.5, "medium", "--"), (0.8, "large", "-")]:
        ax.axhline(thresh, color="black", linewidth=0.8, linestyle=ls, alpha=0.5)
        ax.text(len(metrics) - 0.5, thresh + 0.02, lbl, fontsize=7.5, color="black",
                ha="right", va="bottom", alpha=0.7)

    # DGS mean line
    ax.axhline(dgs, color=ORANGE, linewidth=1.5, linestyle="-",
               label=f"DGS$_{{\\rm cohen}}$ = {dgs:.4f}")

    # bar value labels
    for bar, d_val in zip(bars, ds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{d_val:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Cohen's $d$", fontsize=9)
    ax.set_title(
        "Per-metric Cohen's $d$ between real (Cityscapes) and synthetic (GTA5)\n"
        "Grad-CAM layer3 spatial attribution metrics ($N=20$ per domain)",
        fontsize=9
    )
    ax.set_ylim(0, max(ds) * 1.18)
    ax.legend(fontsize=8)

    # legend patches for effect sizes
    patches = [
        mpatches.Patch(color="#BDBDBD", label="negligible (<0.2)"),
        mpatches.Patch(color="#90CAF9", label="small (0.2–0.5)"),
        mpatches.Patch(color="#42A5F5", label="medium (0.5–0.8)"),
        mpatches.Patch(color="#1565C0", label="large (>0.8)"),
    ]
    ax.legend(handles=patches + [
        plt.Line2D([0], [0], color=ORANGE, linewidth=1.5, label=f"DGS$_{{\\rm cohen}}$={dgs:.4f}")
    ], fontsize=7.5, loc="upper left", ncol=2)

    plt.tight_layout()
    p = OUT / "fig_dgs_cohensd.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved -> {p}")


# Fig 3: Spatial attention real vs synth — grouped bar
def fig_spatial_attention():
    cs = json.load(open("outputs/results/json/semantic_overlap_cityscapes_spatial.json"))
    gt = json.load(open("outputs/results/json/semantic_overlap_gta5_summary.json"))

    regions = ["sky_zone", "midground", "near_road", "bottom_zone"]
    region_labels = ["sky zone\n(rows 0–55)", "midground\n(56–111)",
                     "near road\n(112–167)", "bottom\n(168–223)"]

    real_mass  = [cs["regions"][r]["mean_mass"]*100  for r in regions]
    synth_mass = [gt["spatial_regions"][r]["mean_mass_frac"]*100 for r in regions]

    y = np.arange(len(regions))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # left: grouped bar
    ax = axes[0]
    br = ax.barh(y + w/2, real_mass,  height=w, color=BLUE,   alpha=0.85, label="Real (Cityscapes)")
    bs = ax.barh(y - w/2, synth_mass, height=w, color=ORANGE, alpha=0.85, label="Synthetic (GTA5)")
    ax.set_yticks(y); ax.set_yticklabels(region_labels, fontsize=8.5)
    ax.set_xlabel("mean attention mass (%)", fontsize=9)
    ax.set_title("Grad-CAM attention mass per spatial zone\n(layer3, 20 images each)", fontsize=9)
    ax.axvline(25, color=GREY, linewidth=0.8, linestyle="--", alpha=0.7)
    ax.text(25.5, 3.55, "uniform", fontsize=7, color=GREY, va="top")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 62)
    for bar in list(br) + list(bs):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():.1f}%", va="center", fontsize=7.5)

    # right: difference
    ax2 = axes[1]
    diffs = [r - s for r, s in zip(real_mass, synth_mass)]
    cols  = [BLUE if d > 0 else ORANGE for d in diffs]
    ax2.barh(y, diffs, color=cols, alpha=0.85)
    ax2.set_yticks(y); ax2.set_yticklabels(region_labels, fontsize=8.5)
    ax2.set_xlabel("real $-$ synth attention mass (%)", fontsize=9)
    ax2.set_title("Attention distribution gap\n(positive = real attends more)", fontsize=9)
    ax2.axvline(0, color="black", linewidth=0.8)
    for i, d in enumerate(diffs):
        ax2.text(d + (0.5 if d > 0 else -0.5), i, f"{d:+.1f}%",
                 va="center", ha="left" if d > 0 else "right", fontsize=8)

    real_p  = mpatches.Patch(color=BLUE,   alpha=0.85, label="Real attends more")
    synth_p = mpatches.Patch(color=ORANGE, alpha=0.85, label="Synth attends more")
    ax2.legend(handles=[real_p, synth_p], fontsize=8)

    plt.suptitle(
        "Real vs. Synthetic Grad-CAM Spatial Attention (Grad-CAM layer3)",
        fontsize=10, fontweight="bold"
    )
    plt.tight_layout()
    p = OUT / "fig_spatial_attention.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved -> {p}")


# Fig 4: Sanity check curve (real + synth for both methods)
def fig_sanity_curve():
    rows = list(csv.DictReader(open("outputs/results/csv/multiscale_sanity.csv")))
    step_order = ["classifier", "layer4", "layer3", "layer2", "layer1"]
    step_labels = ["classifier\nrand.", "layer4\nrand.", "layer3\nrand.", "layer2\nrand.", "layer1\nrand.\n(full)"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    for ax, domain, domain_label in zip(axes, ["real", "synth"], ["Real (Cityscapes)", "Synthetic (GTA5)"]):
        sub = [r for r in rows if r["domain"] == domain]
        x = np.arange(len(step_order))

        ms_means, ms_stds = [], []
        l3_means, l3_stds = [], []
        for st in step_order:
            st_rows = [r for r in sub if r["step"] == st]
            ms_vals = [float(r["multiscale_rho"]) for r in st_rows]
            l3_vals = [float(r["layer3_rho"])     for r in st_rows]
            ms_means.append(np.mean(ms_vals)); ms_stds.append(np.std(ms_vals))
            l3_means.append(np.mean(l3_vals)); l3_stds.append(np.std(l3_vals))

        ax.plot(x, l3_means,  "o-", color=BLUE,   linewidth=1.5, markersize=4, label="Grad-CAM layer3")
        ax.fill_between(x, np.array(l3_means)-np.array(l3_stds),
                           np.array(l3_means)+np.array(l3_stds),
                           color=BLUE, alpha=0.15)

        ax.plot(x, ms_means,  "s--", color=ORANGE, linewidth=1.5, markersize=4, label="Multi-scale")
        ax.fill_between(x, np.array(ms_means)-np.array(ms_stds),
                           np.array(ms_means)+np.array(ms_stds),
                           color=ORANGE, alpha=0.15)

        ax.axhline(0.3,  color="black", linewidth=1.0, linestyle=":", alpha=0.7)
        ax.axhline(0.0,  color=GREY,   linewidth=0.6, linestyle="-",  alpha=0.5)
        ax.axhline(-0.3, color="black", linewidth=1.0, linestyle=":", alpha=0.7)
        ax.text(0.01, 0.32, "pass threshold (±0.3)", transform=ax.get_yaxis_transform(),
                fontsize=7, color="black", alpha=0.7)

        ax.set_xticks(x); ax.set_xticklabels(step_labels, fontsize=7.5)
        ax.set_title(f"{domain_label}\n(N=10 images)", fontsize=9)
        ax.set_xlabel("randomization step", fontsize=9)
        ax.legend(fontsize=8, loc="lower left")

    axes[0].set_ylabel("Spearman $\\rho$ (attribution map similarity)", fontsize=9)
    plt.suptitle(
        "Adebayo et al. sanity check — cascading model randomization\n"
        "pass criterion: $|\\rho| < 0.3$ after full randomization",
        fontsize=9
    )
    plt.tight_layout()
    p = OUT / "fig_sanity_curve.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved -> {p}")


# Fig 5: Fusion layer energy fractions (real vs synth)
def fig_fusion_energy():
    rows = list(csv.DictReader(open("outputs/results/csv/fusion_contributions.csv")))
    real_rows  = [r for r in rows if r["domain"] == "real"]
    synth_rows = [r for r in rows if r["domain"] == "synth"]

    layers = ["layer2", "layer3", "layer4"]
    layer_labels = ["layer2\n(28×28)", "layer3\n(14×14)", "layer4\n(7×7)"]
    col_map = {"layer2": "e_layer2", "layer3": "e_layer3", "layer4": "e_layer4"}

    real_means  = [np.mean([float(r[col_map[l]]) for r in real_rows])*100  for l in layers]
    synth_means = [np.mean([float(r[col_map[l]]) for r in synth_rows])*100 for l in layers]
    real_stds   = [np.std( [float(r[col_map[l]]) for r in real_rows])*100  for l in layers]
    synth_stds  = [np.std( [float(r[col_map[l]]) for r in synth_rows])*100 for l in layers]

    x = np.arange(len(layers))
    w = 0.35

    fig, ax = plt.subplots(figsize=(6, 4))
    br = ax.bar(x - w/2, real_means,  width=w, yerr=real_stds,  color=BLUE,   alpha=0.85,
                capsize=4, label="Real (Cityscapes)")
    bs = ax.bar(x + w/2, synth_means, width=w, yerr=synth_stds, color=ORANGE, alpha=0.85,
                capsize=4, label="Synthetic (GTA5)")

    ax.axhline(33.3, color=GREY, linewidth=0.8, linestyle="--", alpha=0.7)
    ax.text(2.55, 34, "equal weight (33.3%)", fontsize=7, color=GREY, ha="right")

    ax.set_xticks(x); ax.set_xticklabels(layer_labels, fontsize=9)
    ax.set_ylabel("energy fraction (%)", fontsize=9)
    ax.set_title(
        "Per-layer energy fraction in fused multi-scale Grad-CAM\n"
        "(mean ± std over 20 images each)",
        fontsize=9
    )
    ax.legend(fontsize=8)
    ax.set_ylim(0, 85)

    for bar, val in zip(list(br) + list(bs), real_means + synth_means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    p = OUT / "fig_fusion_energy.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved -> {p}")


if __name__ == "__main__":
    print("Generating report figures...")
    fig_mean_gradcam()
    fig_dgs_breakdown()
    fig_spatial_attention()
    fig_sanity_curve()
    fig_fusion_energy()
    print("\nDone.")
