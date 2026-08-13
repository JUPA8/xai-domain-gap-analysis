# Deterministic sample manifest for the V2 attribution dataset.
#
# Two decisions are made here and both are recorded in the manifest itself.
#
# 1. Images the classifier TRAINED on are excluded. Attribution on memorised images would
#    confound "what distinguishes the domains" with "what this model memorised". V1 did not
#    do this: 3 of its 20 real and 9 of its 20 synthetic images were in the training split.
#
# 2. Cityscapes is sampled from the official train+val directories only, never test.
#    Cityscapes withholds test-split gtFine annotations (they are 100% void, verified in
#    checks_preprocessing_v2.py). The RGB images would be perfectly usable for Grad-CAM
#    alone, but the same manifest must also serve the semantic analysis in Phase L, and one
#    trusted attribution dataset is worth more than two partially overlapping ones. The cost
#    is that the 6 test-only cities (berlin, bielefeld, bonn, leverkusen, mainz, munich) are
#    not represented; 21 of 27 cities remain.
#
# Cityscapes is sampled proportionally across cities so no single city dominates - V1 drew
# every real image from aachen alone in six of its scripts.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/build_sample_v2.py

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_v2 import load_splits

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/v2/attributions"
SEED = 42
N_PER_DOMAIN = 100


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    trained_on = {p.name for p, _ in splits["train"]}

    # ---- Cityscapes: official train+val, excluding classifier training images ----
    cs_pool = []
    for sp in ["train", "val"]:
        for p in sorted((ROOT / f"leftImg8bit_trainvaltest/leftImg8bit/{sp}").rglob("*.png")):
            if p.name not in trained_on:
                cs_pool.append((p, sp))
    by_city = {}
    for p, sp in cs_pool:
        by_city.setdefault(p.parent.name, []).append((p, sp))
    cities = sorted(by_city)

    # proportional allocation, largest-remainder, so the total is exactly N
    total = len(cs_pool)
    quota = {c: N_PER_DOMAIN * len(by_city[c]) / total for c in cities}
    take = {c: int(quota[c]) for c in cities}
    rem = sorted(cities, key=lambda c: quota[c] - take[c], reverse=True)
    i = 0
    while sum(take.values()) < N_PER_DOMAIN:
        take[rem[i % len(rem)]] += 1
        i += 1

    rng = random.Random(SEED)
    real = []
    for c in cities:
        items = sorted(by_city[c], key=lambda t: t[0].name)
        real += rng.sample(items, take[c])
    real.sort(key=lambda t: t[0].name)

    # ---- GTA5: all images not used for training ----
    gta_pool = sorted(p for p in (ROOT / "images").glob("*.png") if p.name not in trained_on)
    rng2 = random.Random(SEED)
    synth = sorted(rng2.sample(gta_pool, N_PER_DOMAIN), key=lambda p: p.name)

    # ---- report and save ----
    print(f"Cityscapes pool (train+val, not trained on): {len(cs_pool)} images, "
          f"{len(cities)} cities")
    print(f"GTA5 pool (not trained on)                 : {len(gta_pool)} images")
    print(f"\nCityscapes sample: {len(real)} images across {len({p.parent.name for p,_ in real})} cities")
    cnt = Counter(p.parent.name for p, _ in real)
    print("  " + "  ".join(f"{c}:{n}" for c, n in sorted(cnt.items())))
    print(f"  source split: {dict(Counter(sp for _, sp in real))}")
    ids = [int(p.stem) for p in synth]
    print(f"\nGTA5 sample: {len(synth)} images, id range {min(ids)}-{max(ids)}")
    print(f"  spread check - ids per 500-block: "
          f"{dict(sorted(Counter(i//500*500 for i in ids).items()))}")

    manifest = {
        "version": "v2",
        "seed": SEED,
        "n_per_domain": N_PER_DOMAIN,
        "selection_rules": {
            "excluded": "any image in the classifier training split",
            "cityscapes_source": "official train+val only (test gtFine is 100% void)",
            "cityscapes_allocation": "proportional to city size, largest remainder, then "
                                     "random.Random(42).sample within each city",
            "gta5_allocation": "random.Random(42).sample over all non-training images",
            "cities_not_represented": ["berlin", "bielefeld", "bonn", "leverkusen",
                                       "mainz", "munich"],
        },
        "pool_sizes": {"cityscapes": len(cs_pool), "gta5": len(gta_pool)},
        "cityscapes_per_city": dict(sorted(cnt.items())),
        "real": [{"path": str(p.relative_to(ROOT)), "image_id": p.name, "label": 0,
                  "domain": "real", "city": p.parent.name, "source_split": sp}
                 for p, sp in real],
        "synthetic": [{"path": str(p.relative_to(ROOT)), "image_id": p.name, "label": 1,
                       "domain": "synthetic", "city": None, "source_split": "gta5"}
                      for p in synth],
    }
    out = OUT / "sample_manifest_v2.json"
    json.dump(manifest, open(out, "w"), indent=2)
    print(f"\nsaved -> {out}")

    # sanity: no overlap with training, no duplicates
    names = [r["image_id"] for r in manifest["real"]] + \
            [r["image_id"] for r in manifest["synthetic"]]
    assert len(names) == len(set(names)) == 2 * N_PER_DOMAIN
    assert not (set(names) & trained_on)
    print("verified: 200 unique images, none of them in the classifier training split")


if __name__ == "__main__":
    main()
