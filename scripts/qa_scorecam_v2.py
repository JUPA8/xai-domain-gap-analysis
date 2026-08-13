# QA gate for the ScoreCAM attribution dataset, before it is allowed into Phase J.
#
# Checks that the dataset is complete, non-degenerate, provably built from the V2 checkpoint
# and the V2 manifest, and equivalent in shape and convention to the trusted Grad-CAM
# dataset. Also produces the visual QA figure.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/qa_scorecam_v2.py

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_v2 import denormalize, load_image

SC = ROOT / "outputs/v2/attributions/scorecam"
GC = ROOT / "outputs/v2/attributions/gradcam"
FIG = ROOT / "outputs/figures/v2_scorecam"
LAYERS = ["layer2", "layer3", "layer4"]
res = []


def check(name, ok, detail=""):
    res.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL':4s}] {name}" + (f"   {detail}" if detail else ""))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    s = json.load(open(SC / "scorecam_summary_v2.json"))
    g = json.load(open(GC / "gradcam_summary_v2.json"))
    meta = list(csv.DictReader(open(SC / "scorecam_meta_v2.csv")))
    gmeta = list(csv.DictReader(open(GC / "gradcam_meta_v2.csv")))
    maps = np.load(SC / "scorecam_224_v2.npz")
    wts = np.load(SC / "scorecam_weights_v2.npz")

    print("=" * 96)
    print("SCORECAM ATTRIBUTION DATASET - QA GATE")
    print("=" * 96)

    print("\n1. completeness")
    check("200 images", s["n_images"] == 200 and len(meta) == 200, f"{s['n_images']}")
    check("100 real + 100 synthetic", s["n_real"] == 100 and s["n_synthetic"] == 100)
    check("all image_ids distinct", len({r["image_id"] for r in meta}) == 200)
    check("one 224 map per image per layer, plus fused",
          len(maps.files) == 200 * 4, f"{len(maps.files)} arrays")
    check("weights and channel indices stored for every image/layer",
          len(wts.files) == 200 * 3 * 2, f"{len(wts.files)} arrays")

    print("\n2. provenance - no V1 artefact")
    check("checkpoint sha matches the V2 model",
          s["checkpoint_sha256_16"] == "6d2e77d356af4795", s["checkpoint_sha256_16"])
    check("same checkpoint as the Grad-CAM dataset",
          s["checkpoint_sha256_16"] == g["checkpoint_sha256_16"])
    check("same manifest as the Grad-CAM dataset", s["manifest"] == g["manifest"])
    check("manifest hash recorded", len(s.get("manifest_sha256_16", "")) == 16,
          s.get("manifest_sha256_16", ""))
    check("same preprocessing string as the Grad-CAM dataset",
          s["preprocessing"] == g["preprocessing"])
    check("same target convention as the Grad-CAM dataset (true label)",
          "TRUE label" in s["scorecam_definition"]["target_score"]
          and "true label" in g["gradcam_definition"]["target_score"])
    check("trained model, not a Phase H randomised model", "TRAINED" in s["role"])
    check("V2 environment", s["environment"]["torch"] == "2.8.0")

    print("\n3. identity match with the Grad-CAM dataset")
    sid = [r["image_id"] for r in meta]
    gid = [r["image_id"] for r in gmeta]
    check("identical image set, in the same order", sid == gid)
    dl = max(abs(float(a["logit"]) - float(b["logit"])) for a, b in zip(meta, gmeta))
    check("identical logits per image (same model, same input)", dl < 1e-4, f"max diff {dl:.2e}")
    check("all predictions correct", all(int(r["correct"]) == 1 for r in meta))
    check("no prediction mismatches recorded", s["prediction_mismatches"] == [])

    print("\n4. non-degeneracy of the trained-model maps")
    check("extractor recorded zero degenerate maps", s["degenerate_maps"] == [],
          f"{len(s['degenerate_maps'])}")
    bad = []
    for L in LAYERS + ["fused"]:
        st = np.array([float(maps[f"{i}|{L}"].std()) for i in sid])
        mx = np.array([float(maps[f"{i}|{L}"].max()) for i in sid])
        nz = np.array([float((maps[f"{i}|{L}"] > 0).mean()) for i in sid])
        if st.min() < 1e-6 or mx.min() <= 0:
            bad.append(L)
        print(f"    {L:8s} std min {st.min():.4f} mean {st.mean():.4f} | "
              f"max min {mx.min():.3f} | nonzero-fraction mean {nz.mean():.3f}")
    check("every map has real spatial variation and a positive maximum", not bad)

    print("\n5. value range and normalisation")
    lo = min(float(maps[f"{i}|{L}"].min()) for i in sid for L in LAYERS + ["fused"])
    hi = max(float(maps[f"{i}|{L}"].max()) for i in sid for L in LAYERS + ["fused"])
    check("maps lie in [0, 1]", lo >= -1e-3 and hi <= 1 + 1e-3, f"[{lo:.4f}, {hi:.4f}]")
    check("every map reaches its maximum of 1 (per-map normalisation)",
          min(float(maps[f"{i}|{L}"].max()) for i in sid for L in LAYERS) > 0.99)

    print("\n6. layer configuration recorded")
    cpl = s["scorecam_definition"]["channels_per_layer"]
    for L in LAYERS:
        print(f"    {L:8s} k={cpl[L]['k_used']} of {cpl[L]['total']} channels "
              f"({cpl[L]['fraction']:.0%})")
    check("layer2 uses every channel (exact method there)", cpl["layer2"]["fraction"] == 1.0)
    check("k and channel counts recorded for all three layers", len(cpl) == 3)
    check("ScoreCAM layer used in Phase I (layer4) is present", "layer4" in cpl)
    check("Grad-CAM layer used in Phase I (layer3) is present", "layer3" in cpl)

    print("\n7. scientific plausibility (descriptive, not a gate)")
    for L in LAYERS:
        r = np.array([float(maps[f"{i}|{L}"].mean()) for i in sid if
                      [m for m in meta if m["image_id"] == i][0]["domain"] == "real"])
        y = np.array([float(maps[f"{i}|{L}"].mean()) for i in sid if
                      [m for m in meta if m["image_id"] == i][0]["domain"] == "synthetic"])
        print(f"    {L:8s} mean map intensity: real {r.mean():.4f}  synthetic {y.mean():.4f}")
    # cross-method agreement on the shared layer
    gmaps = np.load(GC / "cams_224_v2.npz")
    rho = []
    for i in sid:
        a = maps[f"{i}|layer3"].astype(np.float64).ravel()
        b = gmaps[f"{i}|layer3"].astype(np.float64).ravel()
        rho.append(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
    rho = np.array(rho)
    print(f"    Spearman(ScoreCAM layer3, Grad-CAM layer3) over 200 images: "
          f"mean {rho.mean():+.4f}, median {np.median(rho):+.4f}, "
          f"range [{rho.min():+.3f}, {rho.max():+.3f}]")
    res.append({"check": "MEASURED: cross-method rank agreement at layer3", "pass": None,
                "detail": f"mean rho {rho.mean():+.4f}, median {np.median(rho):+.4f}"})

    # ------------------------------------------------------------------ figure
    print("\n8. visual QA figure")
    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    by = {e["image_id"]: e for e in man["real"] + man["synthetic"]}
    # mechanically chosen: median mean-intensity image in each domain, at layer3
    pick = []
    for dom in ["real", "synthetic"]:
        ids = [r["image_id"] for r in meta if r["domain"] == dom]
        v = np.array([float(maps[f"{i}|layer3"].mean()) for i in ids])
        pick.append((dom, ids[int(np.argsort(np.abs(v - np.median(v)))[0])]))
    fig, ax = plt.subplots(2, 6, figsize=(19, 6.8))
    for r, (dom, iid) in enumerate(pick):
        x = load_image(ROOT / by[iid]["path"])
        img = denormalize(x).permute(1, 2, 0).numpy()
        ax[r][0].imshow(img)
        ax[r][0].set_ylabel(f"{dom}\n{iid[:22]}", fontsize=7.5)
        if r == 0:
            ax[r][0].set_title("input", fontsize=9)
        for c, L in enumerate(LAYERS + ["fused"]):
            a = ax[r][1 + c]
            a.imshow(img); a.imshow(maps[f"{iid}|{L}"], cmap="jet", alpha=0.5)
            if r == 0:
                a.set_title(f"ScoreCAM {L}", fontsize=9)
        a = ax[r][5]
        a.imshow(img); a.imshow(gmaps[f"{iid}|layer3"], cmap="jet", alpha=0.5)
        if r == 0:
            a.set_title("Grad-CAM layer3\n(for comparison)", fontsize=9)
        for c in range(6):
            ax[r][c].set_xticks([]); ax[r][c].set_yticks([])
    fig.suptitle("ScoreCAM attribution dataset - visual QA. One mechanically selected image "
                 "per domain (median layer3 map intensity). V2 checkpoint, V2 preprocessing, "
                 "true-label target.", fontsize=10.5)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG / "fig_scorecam_qa.png", dpi=140, bbox_inches="tight")
    plt.close()

    # aggregate mean map per layer per domain - a shortcut check for a constant blob
    fig, ax = plt.subplots(2, 4, figsize=(13.5, 7.2))
    for r, dom in enumerate(["real", "synthetic"]):
        ids = [q["image_id"] for q in meta if q["domain"] == dom]
        for c, L in enumerate(LAYERS + ["fused"]):
            m = np.mean([maps[f"{i}|{L}"].astype(np.float32) for i in ids], axis=0)
            im = ax[r][c].imshow(m, cmap="jet", vmin=0, vmax=1)
            ax[r][c].set_title(f"{dom} - {L}\nmean {m.mean():.3f}", fontsize=9)
            ax[r][c].set_xticks([]); ax[r][c].set_yticks([])
            plt.colorbar(im, ax=ax[r][c], fraction=0.046)
    fig.suptitle("ScoreCAM aggregate maps, N = 100 per domain. A strong centre blob "
                 "identical across domains would indicate a positional artefact rather than "
                 "content-driven attribution.", fontsize=10.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(FIG / "fig_scorecam_aggregate.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  saved -> {FIG/'fig_scorecam_qa.png'}")
    print(f"  saved -> {FIG/'fig_scorecam_aggregate.png'}")

    gates = [r for r in res if r["pass"] is not None]
    n = sum(r["pass"] for r in gates)
    print("\n" + "=" * 96)
    print(f"{n}/{len(gates)} gates PASS")
    json.dump({"checks": res, "n_pass": n, "n_total": len(gates),
               "all_pass": n == len(gates),
               "cross_method_layer3_spearman": {"mean": float(rho.mean()),
                                                "median": float(np.median(rho)),
                                                "min": float(rho.min()),
                                                "max": float(rho.max())}},
              open(SC / "scorecam_qa_v2.json", "w"), indent=2)
    print(f"saved -> {SC/'scorecam_qa_v2.json'}")
    return 0 if n == len(gates) else 1


if __name__ == "__main__":
    sys.exit(main())
