"""Semantic Domain Gap Score, V2.

QUESTION
    Which semantic classes receive different amounts of model attribution in the real
    (Cityscapes) domain versus the synthetic (GTA5) domain?

CLASS DEFINITION - unchanged from the project
    Cityscapes labelIds. GTA5 label PNGs use the SAME labelId values (verified in the Phase
    0/1 audit: palette index = Cityscapes labelId, no interpolation, crop offsets match).
    The 19 standard training classes are used, exactly the set already listed in
    xai/analysis/semantic_overlap_gta5.py. The ego vehicle (labelId 1) is carried as an
    extra, separately reported class so the bonnet question is answered per class rather
    than hidden.

FOUR PER-IMAGE, PER-CLASS QUANTITIES
    support_frac  class pixels / 50176            how much of the frame the class occupies
    mass_frac     sum(A over class) / sum(A)      share of total attribution on the class
    mean_att      mean(A over class pixels)       attribution DENSITY on the class
    enrichment    mean_att / mean(A over frame)   density relative to the image as a whole

    The distinction matters and is the point of the analysis. `mass_frac` rises simply
    because a class is large: road covers much of the frame, so it collects mass whatever
    the model does. `enrichment` divides that out - it is above 1 only when the class
    receives MORE attribution than its area alone would give. It is the same construction as
    the `edge_score` metric already in the spatial DGS (mean attribution on edges / overall
    mean), so it is an existing project idiom, not a new invention.

    V1's own SDGS docstring already warned that its `mean_att` comparison is contaminated by
    the overall concentration difference between domains. `enrichment` is the quantity that
    removes that contamination, so it is the primary per-class measure here and `mass_frac`
    and `mean_att` are reported beside it.

PRESENCE AND STABILITY - both declared before the run
    present   a class counts as present in an image if it covers >= MIN_PIXELS = 50 pixels
              (0.1 % of the crop). Below that, a per-class mean is a handful of pixels.
    stable    a class is reported only if it is present in >= MIN_N = 25 images in BOTH
              domains. V1 required 5 of 20 images; 25 of 100 is the SAME 25 % proportion,
              rescaled for the larger sample. Unstable classes are computed and saved but
              are marked and must not be interpreted.

GROUP STATISTIC - the existing protocol
    per class: gap = mu_real - mu_synth (signed, so direction is visible),
               Cohen's d = |gap| / pooled std, same pooled std as the spatial DGS.
    SDGS_cohen = mean of |d| over the STABLE classes, the semantic analogue of DGS_cohen.

    Uncertainty: percentile bootstrap over images, descriptive, exactly as in the spatial
    audit. The original protocol defines no uncertainty for the DGS.

Cohen (1988) for the effect-size convention; Ben-David et al. (2010) for the framing.
"""

import numpy as np

# Cityscapes labelId -> name. The 19 standard training classes, as already used by the
# project, plus the ego vehicle carried separately.
CLASSES = {
    7: "road", 8: "sidewalk", 11: "building", 12: "wall", 13: "fence", 17: "pole",
    19: "traffic_light", 20: "traffic_sign", 21: "vegetation", 22: "terrain", 23: "sky",
    24: "person", 25: "rider", 26: "car", 27: "truck", 28: "bus", 31: "train",
    32: "motorcycle", 33: "bicycle",
}
EGO_ID = 1
EGO_NAME = "ego_vehicle"
MIN_PIXELS = 50          # 0.1 % of the 224x224 crop
MIN_N = 25               # images per domain, = V1's 5-of-20 proportion at N=100


def per_image(cam, mask):
    """Per-class quantities for one image. cam is 224x224, mask holds labelIds."""
    cam = np.asarray(cam, dtype=np.float64)
    total = cam.sum()
    frame_mean = cam.mean()
    out = {}
    for cid, name in list(CLASSES.items()) + [(EGO_ID, EGO_NAME)]:
        sel = mask == cid
        n = int(sel.sum())
        if n < MIN_PIXELS:
            out[name] = {"n_pixels": n, "present": False, "support_frac": n / cam.size,
                         "mass_frac": float("nan"), "mean_att": float("nan"),
                         "enrichment": float("nan")}
            continue
        m = float(cam[sel].mean())
        out[name] = {"n_pixels": n, "present": True, "support_frac": n / cam.size,
                     "mass_frac": float(cam[sel].sum() / total) if total > 0 else float("nan"),
                     "mean_att": m,
                     "enrichment": float(m / frame_mean) if frame_mean > 0 else float("nan")}
    return out


def pooled_std(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    nr, ns = a.size, b.size
    return float(np.sqrt(((nr - 1) * a.std(ddof=1) ** 2 + (ns - 1) * b.std(ddof=1) ** 2)
                         / (nr + ns - 2)))


def class_stats(real_vals, synth_vals, boot_seed, n_boot):
    """Signed gap, Cohen's d and a descriptive bootstrap CI of the gap, for one quantity."""
    r = np.array([v for v in real_vals if np.isfinite(v)], dtype=float)
    s = np.array([v for v in synth_vals if np.isfinite(v)], dtype=float)
    if r.size < 2 or s.size < 2:
        return {"n_real": int(r.size), "n_synth": int(s.size), "mu_real": float("nan"),
                "mu_synth": float("nan"), "gap": float("nan"), "cohen_d": float("nan"),
                "ci95_gap": [float("nan"), float("nan")]}
    sp = pooled_std(r, s)
    gap = float(r.mean() - s.mean())
    rng = np.random.default_rng(boot_seed)
    bs = (r[rng.integers(0, r.size, (n_boot, r.size))].mean(axis=1)
          - s[rng.integers(0, s.size, (n_boot, s.size))].mean(axis=1))
    return {"n_real": int(r.size), "n_synth": int(s.size),
            "mu_real": float(r.mean()), "mu_synth": float(s.mean()),
            "sd_real": float(r.std(ddof=1)), "sd_synth": float(s.std(ddof=1)),
            "gap": gap, "pooled_std": sp,
            "cohen_d": float(abs(gap) / sp) if sp > 0 else 0.0,
            "signed_d": float(gap / sp) if sp > 0 else 0.0,
            "ci95_gap": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
