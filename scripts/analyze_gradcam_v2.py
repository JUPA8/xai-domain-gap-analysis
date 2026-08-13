# Descriptive characterisation of the V2 Grad-CAM dataset.
#
# Purpose: decide honestly whether these maps are informative enough to build a domain gap
# score on, and to record what the WHOLE sample looks like so that later figures can use a
# documented selection rule instead of picking maps that look convincing.
#
# These are descriptive statistics, not the spatial DGS metrics. The DGS metric set is
# decided in Phase K; anything here is used only to characterise and to select examples.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/analyze_gradcam_v2.py

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
G = ROOT / "outputs/v2/attributions/gradcam"
MAPS = ("layer2", "layer3", "layer4", "fused")


def gini(a):
    x = np.sort(a.ravel().astype(np.float64))
    if x.sum() <= 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) @ x) / (n * x.sum()) - (n + 1) / n)


def entropy_bits(a):
    p = a.ravel().astype(np.float64)
    s = p.sum()
    if s <= 0:
        return 0.0
    p = p[p > 0] / s
    return float(-(p * np.log2(p)).sum())


def centre_border(a):
    h, w = a.shape
    q, r = h // 4, w // 4
    c = a[q:h - q, r:w - r].mean()
    m = np.ones_like(a, bool)
    m[q:h - q, r:w - r] = False
    b = a[m].mean()
    return float(c / (b + 1e-8))


def border_ring_ratio(a, width=22):
    """Mass in the outer frame divided by the mass a uniform map would put there.

    The raw fraction is not interpretable on its own: a frame of width 22 on a 224 image
    covers 35.4% of the pixels, so a uniform map already puts 35.4% of its mass there.
    Dividing by the area share makes 1.0 mean "proportional", >1 "border-leaning".
    """
    m = np.zeros_like(a, bool)
    m[:width] = m[-width:] = True
    m[:, :width] = m[:, -width:] = True
    t = a.sum()
    if t <= 0:
        return 1.0
    return float((a[m].sum() / t) / m.mean())


def top_mass(a, frac=0.1):
    """Share of total mass held by the strongest `frac` of pixels."""
    x = np.sort(a.ravel())[::-1]
    k = max(1, int(len(x) * frac))
    t = x.sum()
    return float(x[:k].sum() / t) if t > 0 else 0.0


def row_profile_centroid(a):
    """Vertical centre of mass, 0 = top row, 1 = bottom row. Spatial only - naming a row
    band after a semantic class would need mask evidence, which is Phase L."""
    r = a.sum(1)
    t = r.sum()
    return float((np.arange(len(r)) @ r) / t / (len(r) - 1)) if t > 0 else 0.5


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt((a.std(ddof=1) ** 2 + b.std(ddof=1) ** 2) / 2)
    return float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0


def main():
    meta = list(csv.DictReader(open(G / "gradcam_meta_v2.csv")))
    up = np.load(G / "cams_224_v2.npz")
    print(f"loaded {len(meta)} images")

    rows = []
    for r in meta:
        out = {"image_id": r["image_id"], "domain": r["domain"], "city": r["city"],
               "logit": float(r["logit"]), "abs_logit": abs(float(r["logit"]))}
        for L in MAPS:
            a = up[f"{r['image_id']}|{L}"].astype(np.float32)
            out[f"{L}_gini"] = gini(a)
            out[f"{L}_entropy"] = entropy_bits(a)
            out[f"{L}_cb_ratio"] = centre_border(a)
            out[f"{L}_border_ratio"] = border_ring_ratio(a)
            out[f"{L}_top10_mass"] = top_mass(a)
            out[f"{L}_row_centroid"] = row_profile_centroid(a)
            out[f"{L}_mean"] = float(a.mean())
        rows.append(out)

    with open(G / "gradcam_descriptive_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    real = [r for r in rows if r["domain"] == "real"]
    synth = [r for r in rows if r["domain"] == "synthetic"]

    print("\n" + "=" * 92)
    print("A. DESCRIPTIVE STATISTICS PER LAYER  (mean +/- sd; Cohen's d = real - synth)")
    print("=" * 92)
    stats = {}
    for L in MAPS:
        print(f"\n  --- {L} ---")
        print(f"  {'statistic':16s} {'real':>18s} {'synthetic':>18s} {'Cohen d':>9s}")
        stats[L] = {}
        for k in ["gini", "entropy", "cb_ratio", "border_ratio", "top10_mass",
                  "row_centroid"]:
            a = [r[f"{L}_{k}"] for r in real]
            b = [r[f"{L}_{k}"] for r in synth]
            d = cohen_d(a, b)
            stats[L][k] = {"real_mean": float(np.mean(a)), "real_sd": float(np.std(a, ddof=1)),
                           "synth_mean": float(np.mean(b)), "synth_sd": float(np.std(b, ddof=1)),
                           "cohen_d": d}
            print(f"  {k:16s} {np.mean(a):9.4f} +/-{np.std(a,ddof=1):6.4f} "
                  f"{np.mean(b):9.4f} +/-{np.std(b,ddof=1):6.4f} {d:+9.3f}")

    print("\n" + "=" * 92)
    print("B. MAP CHARACTER ACROSS THE WHOLE SAMPLE (no cherry-picking)")
    print("=" * 92)
    # thresholds are descriptive labels, chosen from the observed distribution and stated
    # explicitly so the counts can be reproduced
    L = "layer3"
    g = np.array([r[f"{L}_gini"] for r in rows])
    q1, q3 = np.percentile(g, [25, 75])
    print(f"  using {L}; Gini quartiles over all {len(rows)} images: "
          f"Q1={q1:.3f} median={np.median(g):.3f} Q3={q3:.3f}")
    cats = {}
    for name, sel in [
        ("very diffuse (Gini < Q1)", lambda r: r[f"{L}_gini"] < q1),
        ("typical (Q1..Q3)", lambda r: q1 <= r[f"{L}_gini"] <= q3),
        ("very concentrated (Gini > Q3)", lambda r: r[f"{L}_gini"] > q3),
        ("border-leaning (frame holds >1.2x its area share)",
         lambda r: r[f"{L}_border_ratio"] > 1.2),
        ("centre-leaning (frame holds <0.8x its area share)",
         lambda r: r[f"{L}_border_ratio"] < 0.8),
        ("near-uniform (top 10% of pixels hold <15% of mass)",
         lambda r: r[f"{L}_top10_mass"] < 0.15),
        ("highly peaked (top 10% of pixels hold >40% of mass)",
         lambda r: r[f"{L}_top10_mass"] > 0.40),
    ]:
        nr = sum(1 for r in real if sel(r))
        ns = sum(1 for r in synth if sel(r))
        cats[name] = {"real": nr, "synthetic": ns}
        print(f"    {name:52s} real {nr:3d}/100   synth {ns:3d}/100")

    print("\n" + "=" * 92)
    print("C. IS THE DOMAIN DIFFERENCE DRIVEN BY A FEW IMAGES?")
    print("=" * 92)
    for L in MAPS:
        a = np.array([r[f"{L}_gini"] for r in real])
        b = np.array([r[f"{L}_gini"] for r in synth])
        d_full = cohen_d(a, b)
        # leave-one-out over the union: how much can a single image move d?
        ds = []
        for i in range(len(a)):
            ds.append(cohen_d(np.delete(a, i), b))
        for i in range(len(b)):
            ds.append(cohen_d(a, np.delete(b, i)))
        # overlap of the two distributions
        ov = float(np.mean([(b > x).mean() for x in a]))
        print(f"  {L:7s} Gini d={d_full:+.3f}   leave-one-out range "
              f"[{min(ds):+.3f}, {max(ds):+.3f}]   P(synth > real) = {ov:.3f}")
        stats[L]["gini_loo"] = {"d_full": d_full, "loo_min": float(min(ds)),
                                "loo_max": float(max(ds)), "p_synth_gt_real": ov}

    print("\n" + "=" * 92)
    print("D. LOGIT DISTRIBUTION (drives the Figure B selection rule)")
    print("=" * 92)
    for name, grp in [("real", real), ("synthetic", synth)]:
        al = np.array([r["abs_logit"] for r in grp])
        print(f"  {name:10s} |logit| min={al.min():6.3f}  median={np.median(al):6.3f}  "
              f"max={al.max():6.3f}")

    summary = {"n_real": len(real), "n_synth": len(synth),
               "per_layer": stats, "map_character": cats,
               "gini_quartiles_layer3": {"q1": float(q1), "median": float(np.median(g)),
                                         "q3": float(q3)}}
    json.dump(summary, open(G / "gradcam_descriptive_v2.json", "w"), indent=2)
    print(f"\nsaved -> {G/'gradcam_descriptive_v2.csv'}")
    print(f"saved -> {G/'gradcam_descriptive_v2.json'}")


if __name__ == "__main__":
    main()
