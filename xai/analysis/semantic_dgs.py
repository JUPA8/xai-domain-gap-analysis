"""
Semantic Domain Gap Score (SDGS).

Compares per-class Grad-CAM attention between real (Cityscapes) and synthetic
(GTA5) domains.  Loads:
  outputs/results/csv/semantic_overlap_cityscapes.csv   (20 real images)
  outputs/results/csv/semantic_overlap_gta5.csv         (20 synth images)

Two quantities are compared per class:
  mean_att  — mean Grad-CAM value over all pixels of that class in the 224x224
               crop.  NOTE: GTA5 absolute values are systematically lower than
               Cityscapes because GTA5 maps are more concentrated (Gini ~0.41 vs
               ~0.29).  This reflects the concentration effect, not a class-
               specific finding.  Reported for completeness; interpret cautiously.

  mass_frac — fraction of total Grad-CAM mass falling on that class.  Less
               sensitive to the overall concentration level; used as primary
               metric for the semantic DGS scalar.

Stability threshold: a class is marked "stable" if it appears in >= MIN_N images
in BOTH domains.  Only stable classes are included in the scalar SDGS.

Outputs:
  outputs/results/csv/semantic_dgs_per_class.csv
  outputs/results/json/semantic_dgs_summary.json
  outputs/figures/09_dgs/semantic_dgs_per_class.png

Reference for DGS framework: Ben-David et al. (2010); Cohen (1988) for d.
"""

import csv, json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ----- config -----
REAL_CSV   = Path("outputs/results/csv/semantic_overlap_cityscapes.csv")
SYNTH_CSV  = Path("outputs/results/csv/semantic_overlap_gta5.csv")
OUT_CSV    = Path("outputs/results/csv")
OUT_JSON   = Path("outputs/results/json")
OUT_FIG    = Path("outputs/figures/09_dgs")
MIN_N      = 5    # minimum images in BOTH domains for a class to be 'stable'
OUT_CSV.mkdir(parents=True, exist_ok=True)
OUT_JSON.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)
# ------------------

# Classes tracked in both CSVs (intersection of Cityscapes and GTA5 label sets)
SHARED_CLASSES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic_light", "traffic_sign", "vegetation", "terrain",
    "sky", "person", "car", "truck", "bus", "bicycle",
]


def load_class_vals(rows, cls):
    """Return (mean_att_list, mass_frac_list) for one class, skipping NaN rows."""
    atts, masses = [], []
    for r in rows:
        am = r.get(f"{cls}_mean", "nan")
        mf = r.get(f"{cls}_mass", "nan")
        if am != "nan" and mf != "nan":
            atts.append(float(am))
            masses.append(float(mf))
    return atts, masses


def pooled_std(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2))


def cohen_d(a, b):
    sp = pooled_std(a, b)
    if np.isnan(sp) or sp == 0:
        return float("nan")
    return float((np.mean(a) - np.mean(b)) / sp)


if __name__ == "__main__":
    real_rows  = list(csv.DictReader(open(REAL_CSV)))
    synth_rows = list(csv.DictReader(open(SYNTH_CSV)))
    print(f"Loaded: {len(real_rows)} real images, {len(synth_rows)} synth images")
    print(f"Stability threshold: >= {MIN_N} images in both domains\n")

    records = []

    for cls in SHARED_CLASSES:
        r_atts, r_mass = load_class_vals(real_rows,  cls)
        s_atts, s_mass = load_class_vals(synth_rows, cls)

        stable = len(r_atts) >= MIN_N and len(s_atts) >= MIN_N

        # mean_att stats
        mr_att = float(np.mean(r_atts)) if r_atts else float("nan")
        ms_att = float(np.mean(s_atts)) if s_atts else float("nan")
        att_gap_signed = (ms_att - mr_att) if not (np.isnan(mr_att) or np.isnan(ms_att)) else float("nan")

        # mass_frac stats
        mr_mass = float(np.mean(r_mass)) if r_mass else float("nan")
        ms_mass = float(np.mean(s_mass)) if s_mass else float("nan")
        mass_gap_signed = (ms_mass - mr_mass) if not (np.isnan(mr_mass) or np.isnan(ms_mass)) else float("nan")
        mass_gap_abs    = abs(mass_gap_signed) if not np.isnan(mass_gap_signed) else float("nan")

        # Cohen's d on mass fractions (signed: synth > real = positive)
        d_mass = cohen_d(s_mass, r_mass) if stable else float("nan")

        rec = {
            "class":            cls,
            "n_real":           len(r_atts),
            "n_synth":          len(s_atts),
            "stable":           stable,
            "mean_att_real":    round(mr_att,  4) if not np.isnan(mr_att)  else "nan",
            "mean_att_synth":   round(ms_att,  4) if not np.isnan(ms_att)  else "nan",
            "att_gap_signed":   round(att_gap_signed,  4) if not np.isnan(att_gap_signed)  else "nan",
            "mass_real":        round(mr_mass, 4) if not np.isnan(mr_mass) else "nan",
            "mass_synth":       round(ms_mass, 4) if not np.isnan(ms_mass) else "nan",
            "mass_gap_signed":  round(mass_gap_signed, 4) if not np.isnan(mass_gap_signed) else "nan",
            "mass_gap_abs":     round(mass_gap_abs, 4) if not np.isnan(mass_gap_abs)    else "nan",
            "cohen_d_mass":     round(d_mass, 4) if not np.isnan(d_mass) else "nan",
        }
        records.append(rec)

    # print table
    print(f"  {'class':<16}  {'n_r':>4}  {'n_s':>4}  {'stable':>6}  "
          f"{'att_r':>6}  {'att_s':>6}  {'att_gap':>8}  "
          f"{'mass_r':>7}  {'mass_s':>7}  {'mass_gap':>9}  {'d_mass':>7}")
    print(f"  {'-'*100}")
    for r in records:
        na = r["att_gap_signed"]
        nm = r["mass_gap_signed"]
        nd = r["cohen_d_mass"]
        s  = "YES" if r["stable"] else "no"
        mr_att  = f"{r['mean_att_real']:.4f}"  if r['mean_att_real']  != "nan" else "  nan"
        ms_att  = f"{r['mean_att_synth']:.4f}" if r['mean_att_synth'] != "nan" else "  nan"
        agap    = f"{na:+.4f}"    if na != "nan" else "   nan"
        mr_mass = f"{r['mass_real']:.4f}"  if r['mass_real']  != "nan" else "   nan"
        ms_mass = f"{r['mass_synth']:.4f}" if r['mass_synth'] != "nan" else "   nan"
        mgap    = f"{nm:+.4f}"    if nm != "nan" else "    nan"
        dcol    = f"{nd:+.4f}"    if nd != "nan" else "    nan"
        print(f"  {r['class']:<16}  {r['n_real']:>4}  {r['n_synth']:>4}  {s:>6}  "
              f"{mr_att:>6}  {ms_att:>6}  {agap:>8}  "
              f"{mr_mass:>7}  {ms_mass:>7}  {mgap:>9}  {dcol:>7}")

    # scalar SDGS
    stable_mass_gaps = [
        abs(r["mass_gap_signed"]) for r in records
        if r["stable"] and r["mass_gap_signed"] != "nan"
    ]
    stable_d = [
        abs(r["cohen_d_mass"]) for r in records
        if r["stable"] and r["cohen_d_mass"] != "nan"
    ]
    n_stable = sum(1 for r in records if r["stable"])
    SDGS_mass_abs = float(np.mean(stable_mass_gaps)) if stable_mass_gaps else float("nan")
    SDGS_cohen    = float(np.mean(stable_d))          if stable_d          else float("nan")

    print(f"\n--- Semantic DGS scalars ({n_stable} stable classes) ---")
    print(f"  SDGS_mass_abs = {SDGS_mass_abs:.4f}  (mean |mass_gap| over stable classes)")
    print(f"  SDGS_cohen    = {SDGS_cohen:.4f}  (mean |Cohen's d| on mass fractions, stable classes)")

    # save CSV
    fieldnames = list(records[0].keys())
    csv_path = OUT_CSV / "semantic_dgs_per_class.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)
    print(f"\nsaved -> {csv_path}")

    # save JSON
    summary = {
        "n_real_images":  len(real_rows),
        "n_synth_images": len(synth_rows),
        "min_n_stable":   MIN_N,
        "n_stable_classes": n_stable,
        "stable_classes": [r["class"] for r in records if r["stable"]],
        "SDGS_mass_abs":  SDGS_mass_abs,
        "SDGS_cohen":     SDGS_cohen,
        "primary":        "SDGS_cohen",
        "note": (
            f"Semantic DGS computed on {len(real_rows)} real and {len(synth_rows)} synth images. "
            f"{n_stable} stable classes (n>={MIN_N} in both domains). "
            "Primary metric is SDGS_cohen: mean absolute Cohen's d on attention mass fractions. "
            "mean_att values are not directly comparable across domains because GTA5 Grad-CAM maps "
            "are more concentrated (Gini ~0.41 vs ~0.29); mass fractions are preferred."
        ),
        "per_class": [
            {k: v for k, v in r.items()} for r in records
        ],
    }
    json_path = OUT_JSON / "semantic_dgs_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved -> {json_path}")

    # figure: signed mass fraction gap per class
    stable_recs   = [r for r in records if r["stable"] and r["mass_gap_signed"] != "nan"]
    unstable_recs = [r for r in records if not r["stable"] and r["mass_gap_signed"] != "nan"]

    all_plot = sorted(
        [r for r in records if r["mass_gap_signed"] != "nan"],
        key=lambda r: abs(r["mass_gap_signed"]), reverse=True
    )
    labels   = [r["class"] for r in all_plot]
    gaps     = [r["mass_gap_signed"] for r in all_plot]
    is_stable = [r["stable"] for r in all_plot]
    colors   = ["#2166ac" if s else "#aaaaaa" for s in is_stable]

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(labels))
    bars = ax.barh(y, gaps, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.8)

    # annotations
    for bar, gap, s in zip(bars, gaps, is_stable):
        txt = f"{gap:+.3f}"
        xpos = gap + (0.002 if gap >= 0 else -0.002)
        ha   = "left" if gap >= 0 else "right"
        ax.text(xpos, bar.get_y() + bar.get_height() / 2, txt,
                va="center", ha=ha, fontsize=7.5,
                color="black" if s else "#777777")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Signed attention mass fraction gap\n(positive = synth > real)", fontsize=9)
    ax.set_title(
        f"Semantic DGS — per-class attention mass fraction gap\n"
        f"(GTA5 synth − Cityscapes real, Grad-CAM layer3, 20 images each)\n"
        f"SDGS_cohen = {SDGS_cohen:.3f}  |  {n_stable} stable classes (blue)  |  "
        f"grey = n < {MIN_N} in at least one domain",
        fontsize=9
    )
    stable_patch   = mpatches.Patch(color="#2166ac", alpha=0.85, label=f"stable (n≥{MIN_N} both)")
    unstable_patch = mpatches.Patch(color="#aaaaaa", alpha=0.85, label=f"unstable (n<{MIN_N})")
    ax.legend(handles=[stable_patch, unstable_patch], fontsize=8, loc="lower right")
    ax.invert_yaxis()
    plt.tight_layout()

    fig_path = OUT_FIG / "semantic_dgs_per_class.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {fig_path}")

    print("\nDone.")
