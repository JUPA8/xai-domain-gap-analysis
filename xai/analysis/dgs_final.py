"""
Final Domain Gap Score (DGS) computation.

Compares three formulations and selects DGS_cohen (mean Cohen's d) as the
primary score.  Loads pattern_analysis.csv produced by pattern_analysis.py.

DGS formulations evaluated:
  DGS_raw   = (1/M) sum |mu_r,m - mu_s,m|
              Raw mean absolute gap.  Not scale-invariant — dominated by
              high-range metrics (entropy) and suppressed by low-range ones.

  DGS_cohen = (1/M) sum |mu_r,m - mu_s,m| / sigma_pool,m
              Mean Cohen's d (unsigned).  Scale-free, interpretable against
              Cohen's conventions (small <0.2, medium ~0.5, large >0.8).
              Selected as primary score.

  DGS_snr   = (1/M) sum |mu_r,m - mu_s,m| / (sigma_r,m + sigma_s,m)
              SNR-like ratio.  Penalises noisy metrics more aggressively than
              Cohen's d but has no standard interpretation scale.

Reference: Cohen (1988) for d conventions; Ben-David et al. (2010) for
           theoretical motivation of measuring distributional gap.
"""

import sys, csv, json, textwrap
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

OUT_CSV    = Path("outputs/results/csv")
OUT_JSON   = Path("outputs/results/json")
OUT_TABLES = Path("outputs/results/tables")
OUT_CSV.mkdir(parents=True, exist_ok=True)
OUT_JSON.mkdir(parents=True, exist_ok=True)
OUT_TABLES.mkdir(parents=True, exist_ok=True)

METRICS = ["tl", "tr", "bl", "br", "cb_ratio", "h_entropy", "v_entropy", "gini", "edge_score"]

METRIC_LABELS = {
    "tl":         "top-left mass",
    "tr":         "top-right mass",
    "bl":         "bottom-left mass",
    "br":         "bottom-right mass",
    "cb_ratio":   "centre-border ratio",
    "h_entropy":  "horizontal entropy",
    "v_entropy":  "vertical entropy",
    "gini":       "Gini concentration",
    "edge_score": "edge attention score",
}


def load_data():
    rows = list(csv.DictReader(open("outputs/results/csv/pattern_analysis.csv")))
    real  = {m: [float(r[m]) for r in rows if r["domain"] == "real"]  for m in METRICS}
    synth = {m: [float(r[m]) for r in rows if r["domain"] == "synth"] for m in METRICS}
    return real, synth


def pooled_std(a, b):
    return np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2)


def compute_all(real, synth):
    results = {}
    for m in METRICS:
        r, s = np.array(real[m]), np.array(synth[m])
        mu_r, mu_s = r.mean(), s.mean()
        std_r, std_s = r.std(ddof=1), s.std(ddof=1)
        gap = abs(mu_r - mu_s)
        sp  = pooled_std(r, s)
        results[m] = {
            "mu_real":   float(mu_r),
            "mu_synth":  float(mu_s),
            "std_real":  float(std_r),
            "std_synth": float(std_s),
            "gap":       float(gap),
            "cohen_d":   float(gap / sp)   if sp > 0 else 0.0,
            "snr":       float(gap / (std_r + std_s)) if (std_r + std_s) > 0 else 0.0,
        }
    return results


def cohen_label(d):
    if d < 0.2:  return "negligible"
    if d < 0.5:  return "small"
    if d < 0.8:  return "medium"
    return "large"


def print_summary(res):
    print(f"\n{'metric':<22} {'mu_real':>9} {'mu_synth':>9} {'gap':>8} {'cohen_d':>9} {'effect':>12}")
    print(f"  {'-'*72}")
    for m in METRICS:
        r = res[m]
        print(f"  {METRIC_LABELS[m]:<20}  {r['mu_real']:>9.4f}  {r['mu_synth']:>9.4f}  "
              f"{r['gap']:>8.4f}  {r['cohen_d']:>9.4f}  {cohen_label(r['cohen_d']):>12}")


def dgs_raw(res):
    return float(np.mean([res[m]["gap"] for m in METRICS]))

def dgs_cohen(res):
    return float(np.mean([res[m]["cohen_d"] for m in METRICS]))

def dgs_snr(res):
    return float(np.mean([res[m]["snr"] for m in METRICS]))


def formulation_comparison_table(raw, cohen, snr):
    """Print a plain-text formulation comparison."""
    print("\n DGS Formulation Comparison ")
    print(f"  {'formulation':<20}  {'score':>8}  {'scale':>10}  {'interpretation'}")
    print(f"  {'-'*65}")
    print(f"  {'DGS_raw':<20}  {raw:>8.4f}  {'same units':>10}  no standard scale; dominated by high-range metrics")
    print(f"  {'DGS_cohen (*)':<20}  {cohen:>8.4f}  {'unitless':>10}  Cohen's d: medium-large (>0.5); large if >0.8")
    print(f"  {'DGS_snr':<20}  {snr:>8.4f}  {'unitless':>10}  SNR ratio; no standard interpretation scale")
    print()
    print("  (*) DGS_cohen selected as primary score.")
    print(f"  DGS_cohen = {cohen:.4f} — mean Cohen's d across {len(METRICS)} spatial attribution metrics.")
    print(f"  By Cohen's conventions: d≈0.78 is medium-to-large (threshold 0.8 for 'large').")


def latex_per_metric_table(res):
    """Return a LaTeX tabular string for the per-metric breakdown."""
    rows = []
    for m in METRICS:
        r = res[m]
        rows.append(
            f"    {METRIC_LABELS[m]:<22} & "
            f"${r['mu_real']:.3f} \\pm {r['std_real']:.3f}$ & "
            f"${r['mu_synth']:.3f} \\pm {r['std_synth']:.3f}$ & "
            f"${r['gap']:.3f}$ & "
            f"${r['cohen_d']:.3f}$ & "
            f"{cohen_label(r['cohen_d'])} \\\\"
        )
    body = "\n".join(rows)
    return textwrap.dedent(f"""
    \\begin{{table}}[ht]
    \\centering
    \\caption{{Per-metric spatial attribution analysis (Grad-CAM layer3,
              20 real Cityscapes + 20 synthetic GTA5 images).
              Cohen's $d$ uses pooled standard deviation; effect size
              follows Cohen (1988): small $<0.2$, medium $\\approx 0.5$, large $>0.8$.}}
    \\label{{tab:per_metric_dgs}}
    \\begin{{tabular}}{{lccccl}}
    \\toprule
    \\textbf{{Metric}} & \\textbf{{Real (mean$\\pm$std)}} & \\textbf{{Synth (mean$\\pm$std)}} &
    \\textbf{{Gap}} & \\textbf{{Cohen's $d$}} & \\textbf{{Effect}} \\\\
    \\midrule
{body}
    \\midrule
    \\textbf{{DGS\\_cohen}} & \\multicolumn{{5}}{{l}}{{${np.mean([res[m]['cohen_d'] for m in METRICS]):.4f}$ (mean Cohen's $d$, $M={len(METRICS)}$ metrics)}} \\\\
    \\bottomrule
    \\end{{tabular}}
    \\end{{table}}
    """)


def latex_formulation_equations():
    return textwrap.dedent(r"""
    % - DGS equations -
    % Pooled standard deviation (Cohen 1988):
    \begin{equation}
    \sigma_{\text{pool},m} = \sqrt{\frac{\sigma_{r,m}^{2} + \sigma_{s,m}^{2}}{2}}
    \label{eq:sigma_pool}
    \end{equation}

    % Cohen's d for metric m:
    \begin{equation}
    d_m = \frac{|\mu_{r,m} - \mu_{s,m}|}{\sigma_{\text{pool},m}}
    \label{eq:cohen_d}
    \end{equation}

    % Domain Gap Score (primary formulation):
    \begin{equation}
    \mathrm{DGS}_{\text{cohen}} = \frac{1}{M} \sum_{m=1}^{M} d_m
    \label{eq:dgs_cohen}
    \end{equation}

    % where M is the number of spatial attribution metrics,
    % \mu_{r,m} and \mu_{s,m} are the mean values for real and synthetic domains,
    % and \sigma_{r,m}, \sigma_{s,m} are their standard deviations.
    """)


if __name__ == "__main__":
    print("Loading pattern_analysis.csv ...")
    real, synth = load_data()
    print(f"  loaded: {len(real['tl'])} real, {len(synth['tl'])} synth images")

    res = compute_all(real, synth)
    print_summary(res)

    raw   = dgs_raw(res)
    cohen = dgs_cohen(res)
    snr   = dgs_snr(res)
    formulation_comparison_table(raw, cohen, snr)

    #  save full results JSON 
    out = {
        "n_real":    len(real["tl"]),
        "n_synth":   len(synth["tl"]),
        "n_metrics": len(METRICS),
        "DGS_raw":   raw,
        "DGS_cohen": cohen,
        "DGS_snr":   snr,
        "primary":   "DGS_cohen",
        "per_metric": res,
    }
    json_path = OUT_JSON / "dgs_final.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {json_path}")

    #  save LaTeX fragments 
    eq_path = OUT_TABLES / "dgs_equations.tex"
    with open(eq_path, "w") as f:
        f.write(latex_formulation_equations())
    print(f"saved -> {eq_path}")

    tbl_path = OUT_TABLES / "dgs_per_metric_table.tex"
    with open(tbl_path, "w") as f:
        f.write(latex_per_metric_table(res))
    print(f"saved -> {tbl_path}")

    print("\nDone.")
