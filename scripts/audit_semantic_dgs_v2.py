# Semantic DGS - per-class results, the support-vs-density separation, and the robustness
# check on the class ranking.
#
# Reads only outputs/v2/semantic/*. Aggregates are recomputed from the per-image CSV.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/audit_semantic_dgs_v2.py

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from xai.v2.semantic_dgs_v2 import CLASSES, EGO_NAME, MIN_N, class_stats

S = ROOT / "outputs/v2/semantic"
PRIMARY = "gradcam|layer3"
BOOT_SEED = 20260815
N_BOOT = 5000


def main():
    d = json.load(open(S / "semantic_dgs_v2.json"))
    rows = list(csv.DictReader(open(S / "semantic_per_image.csv")))
    cfg = d["configurations"][PRIMARY]
    out = {"primary": PRIMARY, "note": "descriptive audit; no rule changed after the run"}

    print("=" * 116)
    print(f"SEMANTIC DGS - PRIMARY CONFIGURATION {PRIMARY}")
    print("=" * 116)

    # ------------------------------------------------------------------ reconstruction
    m, l = PRIMARY.split("|")
    worst = 0.0
    for cname, st in cfg["per_class"].items():
        if not st.get("stable"):
            continue
        for q in ["enrichment", "mass_frac", "support_frac", "mean_att"]:
            r = [float(x[q]) for x in rows if x["method"] == m and x["layer"] == l
                 and x["class"] == cname and x["domain"] == "real" and x["present"] == "1"]
            s = [float(x[q]) for x in rows if x["method"] == m and x["layer"] == l
                 and x["class"] == cname and x["domain"] == "synthetic" and x["present"] == "1"]
            rec = class_stats(r, s, BOOT_SEED, 200)
            worst = max(worst, abs(rec["gap"] - st[q]["gap"]), abs(rec["cohen_d"] - st[q]["cohen_d"]))
    print(f"\n  reconstruction from the per-image CSV: max abs difference {worst:.2e}  "
          f"[{'PASS' if worst < 1e-9 else 'FAIL'}]")
    out["reconstruction_max_abs_diff"] = worst

    # ------------------------------------------------------------------ per-class table
    print(f"\n  Classes present in >= {MIN_N} images in BOTH domains. "
          f"Direction: + = real receives more.\n")
    print(f"  {'class':14s} {'nR':>3s} {'nS':>3s} | {'area% R':>8s} {'area% S':>8s} "
          f"{'d(area)':>8s} | {'enrich R':>9s} {'enrich S':>9s} {'gap':>7s} {'d':>6s} "
          f"{'95% CI of gap':>18s} | {'mass% R':>8s} {'mass% S':>8s}")
    print("  " + "-" * 128)
    tab = {}
    order = sorted([c for c in cfg["per_class"] if cfg["per_class"][c]["stable"]],
                   key=lambda c: -cfg["per_class"][c]["enrichment"]["cohen_d"])
    for c in order:
        st = cfg["per_class"][c]
        e, a, mf = st["enrichment"], st["support_frac"], st["mass_frac"]
        tab[c] = {"n_real": st["n_real"], "n_synth": st["n_synth"],
                  "area_real_pct": a["mu_real"] * 100, "area_synth_pct": a["mu_synth"] * 100,
                  "area_cohen_d": a["cohen_d"],
                  "enrich_real": e["mu_real"], "enrich_synth": e["mu_synth"],
                  "enrich_gap": e["gap"], "enrich_d": e["cohen_d"],
                  "enrich_ci": e["ci95_gap"], "enrich_signed_d": e["signed_d"],
                  "mass_real_pct": mf["mu_real"] * 100, "mass_synth_pct": mf["mu_synth"] * 100,
                  "mass_d": mf["cohen_d"], "mass_gap": mf["gap"]}
        print(f"  {c:14s} {st['n_real']:3d} {st['n_synth']:3d} | "
              f"{a['mu_real']*100:8.2f} {a['mu_synth']*100:8.2f} {a['cohen_d']:8.2f} | "
              f"{e['mu_real']:9.3f} {e['mu_synth']:9.3f} {e['gap']:+7.3f} {e['cohen_d']:6.2f} "
              f"[{e['ci95_gap'][0]:+7.3f},{e['ci95_gap'][1]:+7.3f}] | "
              f"{mf['mu_real']*100:8.2f} {mf['mu_synth']*100:8.2f}")
    out["per_class_primary"] = tab

    unstable = [c for c in cfg["per_class"] if not cfg["per_class"][c]["stable"]]
    print(f"\n  NOT REPORTED (below the stability threshold, computed and saved but must not "
          f"be interpreted):")
    for c in sorted(unstable):
        st = cfg["per_class"][c]
        print(f"    {c:14s} present in {st.get('n_real',0):3d} real / "
              f"{st.get('n_synth',0):3d} synthetic images")
    out["unstable_classes"] = {c: {"n_real": cfg["per_class"][c].get("n_real", 0),
                                   "n_synth": cfg["per_class"][c].get("n_synth", 0)}
                               for c in unstable}

    # ------------------------------------------------------------------ support vs density
    print("\n" + "=" * 116)
    print("SUPPORT PREVALENCE vs ATTRIBUTION PREFERENCE")
    print("=" * 116)
    print("  A class can differ between domains because it occupies more pixels (area), or")
    print("  because it attracts more attribution per pixel (enrichment). These are separated:\n")
    print(f"  {'class':14s} {'area effect d':>14s} {'density effect d':>17s} "
          f"{'verdict':>34s}")
    verdicts = {}
    for c in order:
        ad = tab[c]["area_cohen_d"]
        ed = tab[c]["enrich_d"]
        if ed >= 0.5 and ad < 0.5:
            v = "attribution preference, not area"
        elif ad >= 0.5 and ed < 0.5:
            v = "area difference, not preference"
        elif ad >= 0.5 and ed >= 0.5:
            v = "both differ - confounded"
        else:
            v = "neither effect is large"
        verdicts[c] = v
        print(f"  {c:14s} {ad:14.2f} {ed:17.2f} {v:>34s}")
    out["support_vs_density"] = verdicts
    corr = np.corrcoef([tab[c]["area_cohen_d"] for c in order],
                       [tab[c]["enrich_d"] for c in order])[0, 1]
    print(f"\n  correlation between the area effect and the density effect across classes: "
          f"r = {corr:+.3f}")
    print(f"  (a high correlation would mean the semantic result is just re-measuring area)")
    out["area_density_correlation"] = float(corr)

    # ------------------------------------------------------------------ robustness
    print("\n" + "=" * 116)
    print("ROBUSTNESS OF THE CLASS RANKING (secondary configurations, ranking only)")
    print("=" * 116)
    base = [c for c in order]
    print(f"  primary ranking by enrichment effect size: {' > '.join(base[:6])} ...")
    rob = {}
    for k, v in d["configurations"].items():
        if k == PRIMARY:
            continue
        st = [c for c in v["per_class"] if v["per_class"][c]["stable"]]
        rk = sorted(st, key=lambda c: -v["per_class"][c]["enrichment"]["cohen_d"])
        common = [c for c in base if c in rk]
        a = np.array([base.index(c) for c in common])
        b = np.array([rk.index(c) for c in common])
        rho = float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
        top3 = len(set(base[:3]) & set(rk[:3]))
        rob[k] = {"spearman_vs_primary": rho, "top3_overlap": top3,
                  "SDGS_enrichment": v["SDGS_cohen"]["enrichment"], "top3": rk[:3]}
        print(f"  {k:20s} rank correlation with primary {rho:+.3f}   "
              f"top-3 overlap {top3}/3   top-3: {', '.join(rk[:3])}")
    out["ranking_robustness"] = rob

    print(f"\n  SDGS_cohen (mean |d| over the {len(order)} stable classes):")
    for k, v in d["configurations"].items():
        mark = "  <- PRIMARY" if k == PRIMARY else ""
        print(f"    {k:20s} enrichment {v['SDGS_cohen']['enrichment']:.4f}   "
              f"mass_frac {v['SDGS_cohen']['mass_frac']:.4f}   "
              f"mean_att {v['SDGS_cohen']['mean_att']:.4f}{mark}")
    out["sdgs_all_configs"] = {k: v["SDGS_cohen"] for k, v in d["configurations"].items()}

    json.dump(out, open(S / "semantic_dgs_audit.json", "w"), indent=2)
    print(f"\nsaved -> {S/'semantic_dgs_audit.json'}")


if __name__ == "__main__":
    main()
