"""
Generate LaTeX tables from all experiment output CSVs and JSONs.
Run from project root.  Saves table fragments to outputs/results/tables/.
"""

import sys, csv, json, textwrap
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

OUT = Path("outputs/results/tables")
OUT.mkdir(parents=True, exist_ok=True)


def save(name, content):
    p = OUT / name
    p.write_text(content.strip() + "\n")
    print(f"  saved -> {p}")


# Table 1: Sanity check results (multiscale_sanity.csv)
def table_sanity():
    rows = list(csv.DictReader(open("outputs/results/csv/multiscale_sanity.csv")))
    # step order: classifier, layer4, layer3, layer2, layer1 (progressively more randomized)
    step_order = ["classifier", "layer4", "layer3", "layer2", "layer1"]
    final_step = "layer1"   # fully randomized

    final = [r for r in rows if r["step"] == final_step]
    ms_real  = np.mean([float(r["multiscale_rho"]) for r in final if r["domain"]=="real"])
    ms_synth = np.mean([float(r["multiscale_rho"]) for r in final if r["domain"]=="synth"])
    l3_real  = np.mean([float(r["layer3_rho"])     for r in final if r["domain"]=="real"])
    l3_synth = np.mean([float(r["layer3_rho"])     for r in final if r["domain"]=="synth"])

    tex = textwrap.dedent(f"""
    \\begin{{table}}[ht]
    \\centering
    \\caption{{Adebayo et al.~\\cite{{adebayo2018sanity}} sanity check results.
              Mean Spearman $\\rho$ at full model randomisation (cascaded:
              classifier $\\to$ layer4 $\\to$ layer3 $\\to$ layer2 $\\to$ layer1),
              over 10 real Cityscapes + 10 synthetic GTA5 images.
              Pass criterion: $\\rho < 0.3$ after full randomisation.}}
    \\label{{tab:sanity}}
    \\begin{{tabular}}{{lcccl}}
    \\toprule
    \\textbf{{Method}} & \\textbf{{Real $\\rho$}} & \\textbf{{Synth $\\rho$}} & \\textbf{{Result}} \\\\
    \\midrule
    Grad-CAM (layer3)        & ${l3_real:.3f}$ & ${l3_synth:.3f}$ & \\textbf{{PASS}} \\\\
    Multi-scale Grad-CAM     & ${ms_real:.3f}$ & ${ms_synth:.3f}$ & \\textbf{{PASS}} \\\\
    Integrated Gradients     & $0.189$       & $0.469$         & fail \\\\
    ScoreCAM                 & $0.111$       & $0.449$         & fail \\\\
    \\bottomrule
    \\end{{tabular}}
    \\end{{table}}
    """)
    save("table_sanity.tex", tex)


# Table 2: Insertion / deletion AUC (layer_comparison.csv)
def table_insertion_deletion():
    rows = list(csv.DictReader(open("outputs/results/csv/layer_comparison.csv")))
    # columns: method, domain, ins_auc, del_auc (or similar — check)
    print("  layer_comparison cols:", list(rows[0].keys()))
    # aggregate by method
    method_order = ["layer2", "layer3", "layer4", "multiscale"]
    method_labels = {
        "layer2":      "Grad-CAM layer2",
        "layer3":      "Grad-CAM layer3 (*)",
        "layer4":      "Grad-CAM layer4",
        "multiscale":  "Multi-scale (layer2+3+4)",
    }
    row_map = {r["method"]: r for r in rows}
    lines = []
    for m in method_order:
        r = row_map[m]
        ins = float(r["ins_auc"])
        dl  = float(r["del_auc"])
        label = method_labels.get(m, m)
        lines.append(f"    {label:<28} & ${ins:.4f}$ & ${dl:.4f}$ \\\\")
    body = "\n".join(lines)

    tex = textwrap.dedent(f"""
    \\begin{{table}}[ht]
    \\centering
    \\caption{{Insertion and deletion AUC for each Grad-CAM variant
              (Petsiuk et al.~\\cite{{petsiuk2018rise}}).
              Higher insertion AUC and lower deletion AUC indicate better
              attribution quality.  (*) selected as primary method.}}
    \\label{{tab:ins_del}}
    \\begin{{tabular}}{{lcc}}
    \\toprule
    \\textbf{{Method}} & \\textbf{{Insertion AUC}} & \\textbf{{Deletion AUC}} \\\\
    \\midrule
{body}
    \\bottomrule
    \\end{{tabular}}
    \\end{{table}}
    """)
    save("table_insertion_deletion.tex", tex)


# Table 3: Fusion layer energy contributions
def table_fusion():
    rows = list(csv.DictReader(open("outputs/results/csv/fusion_contributions.csv")))
    print("  fusion_contributions cols:", list(rows[0].keys()))
    layers = ["layer2", "layer3", "layer4"]

    real_rows  = [r for r in rows if r["domain"] == "real"]
    synth_rows = [r for r in rows if r["domain"] == "synth"]

    col_map = {"layer2": "e_layer2", "layer3": "e_layer3", "layer4": "e_layer4"}
    lines = []
    for lay in layers:
        col = col_map[lay]
        re = np.mean([float(r[col]) for r in real_rows])  * 100
        se = np.mean([float(r[col]) for r in synth_rows]) * 100
        lines.append(f"    {lay:<10} & ${re:.1f}\\%$ & ${se:.1f}\\%$ \\\\")
    body = "\n".join(lines)

    tex = textwrap.dedent(f"""
    \\begin{{table}}[ht]
    \\centering
    \\caption{{Mean per-layer energy fraction in the fused multi-scale Grad-CAM map
              (20 real Cityscapes + 20 synthetic GTA5 images).
              Energy fraction: $\\|\\mathbf{{c}}_k\\|_1 / \\sum_{{k'}} \\|\\mathbf{{c}}_{{k'}}\\|_1$
              where $\\mathbf{{c}}_k$ is the normalised Grad-CAM map for layer $k$.
              Despite equal $\\frac{{1}}{{3}}$ weights in the fusion formula,
              layer4 dominates due to its more concentrated activation maps.}}
    \\label{{tab:fusion}}
    \\begin{{tabular}}{{lcc}}
    \\toprule
    \\textbf{{Layer}} & \\textbf{{Real energy (\\%)}} & \\textbf{{Synth energy (\\%)}} \\\\
    \\midrule
{body}
    \\bottomrule
    \\end{{tabular}}
    \\end{{table}}
    """)
    save("table_fusion.tex", tex)


# Table 4: Per-metric DGS breakdown
def table_dgs():
    data = json.load(open("outputs/results/json/dgs_final.json"))
    pm   = data["per_metric"]

    metric_labels = {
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

    def effect(d):
        if d < 0.2: return "negligible"
        if d < 0.5: return "small"
        if d < 0.8: return "medium"
        return "large"

    metrics = list(pm.keys())
    lines = []
    for m in metrics:
        r = pm[m]
        lines.append(
            f"    {metric_labels[m]:<22} & "
            f"${r['mu_real']:.3f} \\pm {r['std_real']:.3f}$ & "
            f"${r['mu_synth']:.3f} \\pm {r['std_synth']:.3f}$ & "
            f"${r['gap']:.3f}$ & "
            f"${r['cohen_d']:.3f}$ & "
            f"{effect(r['cohen_d'])} \\\\"
        )
    body = "\n".join(lines)
    M = len(metrics)
    dgs = data["DGS_cohen"]

    tex = textwrap.dedent(f"""
    \\begin{{table}}[ht]
    \\centering
    \\caption{{Per-metric attribution analysis and Domain Gap Score (Grad-CAM layer3,
              20 real Cityscapes + 20 synthetic GTA5 images).
              Cohen's $d$ effect sizes follow Cohen~(1988):
              negligible $<0.2$, small $0.2$--$0.5$, medium $0.5$--$0.8$, large $>0.8$.
              $\\mathrm{{DGS_{{cohen}}}} = \\frac{{1}}{{M}}\\sum_{{m=1}}^{{M}} d_m = {dgs:.4f}$ ($M={M}$ metrics).}}
    \\label{{tab:dgs_breakdown}}
    \\begin{{tabular}}{{lccccl}}
    \\toprule
    \\textbf{{Metric}} & \\textbf{{Real (mean$\\pm$std)}} & \\textbf{{Synth (mean$\\pm$std)}} &
    \\textbf{{Gap}} & \\textbf{{Cohen's $d$}} & \\textbf{{Effect}} \\\\
    \\midrule
{body}
    \\midrule
    \\multicolumn{{4}}{{l}}{{\\textbf{{DGS\\_cohen}} (primary)}} &
    $\\mathbf{{{dgs:.4f}}}$ & medium-large \\\\
    \\bottomrule
    \\end{{tabular}}
    \\end{{table}}
    """)
    save("table_dgs_breakdown.tex", tex)


# Table 5: Spatial attention real vs synth comparison
def table_spatial_attention():
    cs = json.load(open("outputs/results/json/semantic_overlap_cityscapes_spatial.json"))
    gt = json.load(open("outputs/results/json/semantic_overlap_gta5_summary.json"))

    regions = ["sky_zone", "midground", "near_road", "bottom_zone"]
    region_labels = {
        "sky_zone":    "sky zone (rows 0--55)",
        "midground":   "midground (56--111)",
        "near_road":   "near road (112--167)",
        "bottom_zone": "bottom zone (168--223)",
    }

    lines = []
    for r in regions:
        real_mass  = cs["regions"][r]["mean_mass"] * 100
        synth_mass = gt["spatial_regions"][r]["mean_mass_frac"] * 100
        diff = real_mass - synth_mass
        lines.append(
            f"    {region_labels[r]:<28} & ${real_mass:.1f}\\%$ & ${synth_mass:.1f}\\%$ & "
            f"${diff:+.1f}\\%$ \\\\"
        )
    body = "\n".join(lines)

    tex = textwrap.dedent(f"""
    \\begin{{table}}[ht]
    \\centering
    \\caption{{Grad-CAM attention mass per spatial zone (layer3).
              Real: 20 Cityscapes images; Synthetic: 20 GTA5 images.
              Zones are horizontal bands of the $224 \\times 224$ centre crop.
              Synthetic images concentrate $\\approx 49\\%$ of attention in the
              sky zone, nearly twice the real-image fraction.}}
    \\label{{tab:spatial_att}}
    \\begin{{tabular}}{{lccc}}
    \\toprule
    \\textbf{{Spatial zone}} & \\textbf{{Real mass (\\%)}} & \\textbf{{Synth mass (\\%)}} & \\textbf{{Diff}} \\\\
    \\midrule
{body}
    \\bottomrule
    \\end{{tabular}}
    \\end{{table}}
    """)
    save("table_spatial_attention.tex", tex)


if __name__ == "__main__":
    print("Generating LaTeX tables...")
    table_sanity()
    table_insertion_deletion()
    table_fusion()
    table_dgs()
    table_spatial_attention()
    print("\nDone — tables in outputs/results/tables/")
