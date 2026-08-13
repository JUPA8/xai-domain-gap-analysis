"""Spatial Domain Gap Score, V2 implementation.

The DEFINITION here is reconstructed from the existing project code and is not new:
per-image metrics from `xai/analysis/pattern_analysis.py`, aggregation from
`xai/analysis/dgs_final.py`. Nothing about the formula was changed for Phase J.

PER-IMAGE SPATIAL METRICS (9), computed on a 224x224 attribution map
    tl, tr, bl, br  mean map value in each 112x112 quadrant
    cb_ratio        mean over the central 112x112 / mean over the surrounding ring
    h_entropy       Shannon entropy (bits) of the row-sum profile, read as a distribution
    v_entropy       same for the column-sum profile
    gini            Gini coefficient of the map values (0 uniform, ->1 concentrated)
    edge_score      mean map value on Sobel edges / mean map value overall

GROUP STATISTIC, per metric m
    gap_m   = |mu_real,m - mu_synth,m|
    d_m     = gap_m / pooled_std_m,  pooled_std = sqrt(((n_r-1)s_r^2 + (n_s-1)s_s^2)
                                                       / (n_r + n_s - 2))
    At n_r = n_s = 100 this equals the sqrt((s_r^2+s_s^2)/2) form used in dgs_final.py;
    the two spellings in the project are algebraically the same here.

FINAL SCORES
    DGS_cohen  = mean_m d_m          PRIMARY, as declared in dgs_final.py
    DGS_raw    = mean_m gap_m        secondary; not scale-free
    DGS_snr_ratio    = mean_m gap_m / (s_r,m + s_s,m)          <- dgs_final.py's spelling
    DGS_snr_weighted = sum_m d_m^2 gap_m / sum_m d_m^2         <- dgs.py's spelling
    The project defines DGS_snr in two incompatible ways under one name. Rather than pick
    one silently, BOTH are computed under distinct names and the inconsistency is reported
    as a pre-existing defect (student decision, 2026-08-12).

MASKING - the bonnet / ego-vehicle condition
    A boolean keep-mask restricts the SUPPORT of every metric: means are taken over kept
    pixels only, the row/column profiles sum over kept pixels only, the Gini is over kept
    values, and the edge set is intersected with the kept set.
    The map is NOT re-normalised after masking (student decision, 2026-08-12), so the
    included and excluded conditions differ only by which pixels are counted. Five of the
    nine metrics are ratios or shape statistics and are scale-invariant regardless; only the
    four quadrant means are scale-dependent.

    The ego-vehicle region is Cityscapes labelId 1, taken PER IMAGE and in BOTH domains -
    GTA5 label PNGs use the same labelId convention (student decision, 2026-08-12; Phase F
    fixed the region definition but not its cross-domain application).

Cohen (1988) for the effect-size conventions; Ben-David et al. (2010) for the motivation of
measuring a domain gap through a domain classifier.
"""

import numpy as np
from scipy.ndimage import sobel

METRICS = ["tl", "tr", "bl", "br", "cb_ratio", "h_entropy", "v_entropy", "gini", "edge_score"]
EDGE_THRESH = 0.3          # as in pattern_analysis.py
CROP = 224


def edge_mask(rgb):
    """Sobel edge set of an image in [0,1], HxWx3. Independent of the attribution map."""
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    mag = np.hypot(sobel(gray, axis=0), sobel(gray, axis=1))
    return (mag / (mag.max() + 1e-8)) > EDGE_THRESH


def _mean(cam, sel):
    return float(cam[sel].mean()) if sel.any() else float("nan")


def _entropy(profile):
    p = profile / (profile.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _gini(v):
    x = np.sort(np.asarray(v, dtype=np.float64))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return max(0.0, float((2 * np.dot(idx, x)) / (n * x.sum()) - (n + 1) / n))


def metrics(cam, edges, keep=None):
    """The 9 per-image spatial metrics, restricted to `keep` (all pixels if None)."""
    cam = np.asarray(cam, dtype=np.float64)
    H, W = cam.shape
    if keep is None:
        keep = np.ones((H, W), dtype=bool)

    q = {}
    for name, sl in [("tl", (slice(0, H // 2), slice(0, W // 2))),
                     ("tr", (slice(0, H // 2), slice(W // 2, W))),
                     ("bl", (slice(H // 2, H), slice(0, W // 2))),
                     ("br", (slice(H // 2, H), slice(W // 2, W)))]:
        m = np.zeros((H, W), dtype=bool)
        m[sl] = True
        q[name] = _mean(cam, m & keep)

    h4, w4 = H // 4, W // 4
    centre = np.zeros((H, W), dtype=bool)
    centre[h4:H - h4, w4:W - w4] = True
    c = _mean(cam, centre & keep)
    b = _mean(cam, (~centre) & keep)
    cb = float(c / (b + 1e-8)) if np.isfinite(c) and np.isfinite(b) else float("nan")

    masked = np.where(keep, cam, 0.0)
    h_ent = _entropy(masked.sum(axis=1))     # one value per row
    v_ent = _entropy(masked.sum(axis=0))     # one value per column
    gini = _gini(cam[keep])

    e = edges & keep
    overall = _mean(cam, keep)
    edge_score = (float(cam[e].mean() / (overall + 1e-8))
                  if e.any() and np.isfinite(overall) else float("nan"))

    return {"tl": q["tl"], "tr": q["tr"], "bl": q["bl"], "br": q["br"],
            "cb_ratio": cb, "h_entropy": h_ent, "v_entropy": v_ent,
            "gini": gini, "edge_score": edge_score}


def pooled_std(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    nr, ns = a.size, b.size
    return float(np.sqrt(((nr - 1) * a.std(ddof=1) ** 2 + (ns - 1) * b.std(ddof=1) ** 2)
                         / (nr + ns - 2)))


def dgs(real_rows, synth_rows):
    """Per-metric statistics and the four DGS spellings, from per-image metric dicts."""
    per = {}
    for m in METRICS:
        r = np.array([x[m] for x in real_rows], dtype=float)
        s = np.array([x[m] for x in synth_rows], dtype=float)
        r, s = r[np.isfinite(r)], s[np.isfinite(s)]
        sp = pooled_std(r, s)
        gap = float(abs(r.mean() - s.mean()))
        per[m] = {"mu_real": float(r.mean()), "mu_synth": float(s.mean()),
                  "std_real": float(r.std(ddof=1)), "std_synth": float(s.std(ddof=1)),
                  "n_real": int(r.size), "n_synth": int(s.size),
                  "gap": gap, "pooled_std": sp,
                  "cohen_d": float(gap / sp) if sp > 0 else 0.0,
                  "snr_ratio": float(gap / (r.std(ddof=1) + s.std(ddof=1)))
                               if (r.std(ddof=1) + s.std(ddof=1)) > 0 else 0.0,
                  "signed_gap": float(r.mean() - s.mean())}
    gaps = np.array([per[m]["gap"] for m in METRICS])
    ds = np.array([per[m]["cohen_d"] for m in METRICS])
    w = ds ** 2
    return {"per_metric": per,
            "DGS_cohen": float(ds.mean()),
            "DGS_raw": float(gaps.mean()),
            "DGS_snr_ratio": float(np.mean([per[m]["snr_ratio"] for m in METRICS])),
            "DGS_snr_weighted": float(np.dot(w, gaps) / (w.sum() + 1e-8))}


def cohen_label(d):
    if d < 0.2:
        return "negligible"
    if d < 0.5:
        return "small"
    if d < 0.8:
        return "medium"
    return "large"
