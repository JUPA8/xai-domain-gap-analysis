# TRUE FID - Frechet Inception Distance, InceptionV3 pool3 (2048-d).
#
# WHY THIS EXISTS SEPARATELY FROM run_baseline_metrics_v2.py
#   That script computed a Frechet distance on ResNet18 features and said so explicitly:
#   it is NOT FID. The Gantt item "Compare with baseline metrics (FID/MMD)" names FID, and
#   FID is a specific metric - InceptionV3 pool3 activations, 2048-d. This script computes
#   that. The ResNet18 Frechet value is kept as a separate, differently-named quantity.
#
# WHAT COMPARISON WAS INTENDED, reconstructed before implementing
#   The Gantt places this under "Experiments and Evaluation", next to the DGS work. The
#   intent is contrast: a conventional distribution distance summarises the whole domain gap
#   as one scalar, and the question is what the attribution-based DGS adds beyond it. FID is
#   therefore computed on the SAME images the rest of the project uses, so the two are talking
#   about the same data.
#
# TWO INPUT PROTOCOLS, both reported
#   project_aligned  the same 224x224 crop the classifier and the attributions saw, resized
#                    to 299. Consistent with the baseline protocol already declared for MMD,
#                    so FID and the DGS describe identical pixels. PRIMARY here.
#   conventional     the full original image resized to 299x299, the standard FID pipeline.
#                    Reported so the number is comparable in kind to published FID values.
#
# SAMPLE SIZE - the known weakness of FID, handled by measurement not by hope
#   FID fits a 2048x2048 covariance per domain. With n samples the covariance has rank <= n-1,
#   so at n=100 it is severely rank deficient and FID is badly biased upward. FID is therefore
#   computed at n = 100 (the fixed manifest, comparable to the DGS), n = 1000 (the split
#   pools) and n = 2500 (everything available, balanced), and the trend is reported. This is
#   the same caveat that was declared in advance for the ResNet18 Frechet distance, and it is
#   measured rather than assumed.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/run_fid_v2.py

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import linalg
from torchvision.models import Inception_V3_Weights, inception_v3
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_v2 import MEAN, STD, load_image

OUT = ROOT / "outputs/v2/baseline"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
SELECT_SEED = 20260817
SIZES = [100, 1000, 2500]
INCEPTION_DIM = 2048


def inception_features(paths, net, protocol, device="cpu", batch=16):
    """pool3 activations, 2048-d, for one input protocol."""
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            xs = []
            for p in paths[i:i + batch]:
                if protocol == "project_aligned":
                    # exactly the tensor the classifier saw, then resized to 299
                    x = load_image(p)
                    x = F.interpolate(x.unsqueeze(0), size=(299, 299), mode="bilinear",
                                      align_corners=False)[0]
                else:
                    img = Image.open(p).convert("RGB").resize((299, 299), Image.BILINEAR)
                    x = TF.normalize(TF.to_tensor(img), list(MEAN), list(STD))
                xs.append(x)
            out.append(net(torch.stack(xs).to(device)).flatten(1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def frechet(a, b, eps=1e-6):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.load(open(MANIFEST))
    dev = "cpu"

    net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()          # -> 2048-d pool3 features
    net.aux_logits = False
    net.AuxLogits = None
    net = net.to(dev).eval()
    print("feature extractor : InceptionV3 pool3, 2048-d (the FID standard)")

    # image pools. The fixed manifest images must be the FIRST 100 of each pool so that the
    # n=100 estimate is exactly the DGS sample rather than a different random draw.
    man_real = [ROOT / e["path"] for e in man["real"]]
    man_synth = [ROOT / e["path"] for e in man["synthetic"]]
    all_real = sorted((ROOT / "leftImg8bit_trainvaltest").rglob("*_leftImg8bit.png"))
    all_synth = sorted((ROOT / "images").glob("*.png"))
    rng = np.random.default_rng(SELECT_SEED)

    def pool(manifest_paths, everything, n_max):
        rest = [p for p in everything if p not in set(manifest_paths)]
        rest = [rest[i] for i in rng.permutation(len(rest))]
        return (manifest_paths + rest)[:n_max]

    n_max = min(SIZES[-1], len(all_synth))
    real_pool = pool(man_real, all_real, n_max)
    synth_pool = pool(man_synth, all_synth, n_max)
    print(f"pools             : {len(real_pool)} real, {len(synth_pool)} synthetic "
          f"(first 100 of each = the fixed manifest)")
    assert real_pool[:100] == man_real and synth_pool[:100] == man_synth

    res = {"metric": "FID - Frechet Inception Distance",
           "definition": "||mu_r - mu_s||^2 + Tr(S_r + S_s - 2 (S_r S_s)^(1/2)) on "
                         "InceptionV3 pool3 activations (2048-d)",
           "feature_extractor": "torchvision inception_v3, IMAGENET1K_V1, fc replaced by "
                                "Identity -> 2048-d pool3",
           "declared_before_running": {
               "protocols": {
                   "project_aligned": "the same 224x224 crop the classifier and attributions "
                                      "saw, bilinearly resized to 299 - PRIMARY, keeps FID "
                                      "and the DGS on identical pixels",
                   "conventional": "full original image resized to 299 - the standard FID "
                                   "pipeline, reported for comparability in kind"},
               "sample_sizes": SIZES,
               "rank_caveat": "FID fits a 2048x2048 covariance; rank <= n-1, so n=100 and "
                              "n=1000 are rank deficient and FID is biased upward. Reported "
                              "at three sample sizes so the bias is visible rather than "
                              "hidden",
               "manifest_alignment": "the n=100 estimate uses exactly the fixed DGS manifest",
               "selection_seed": SELECT_SEED},
           "results": {}}

    for protocol in ["project_aligned", "conventional"]:
        t0 = time.time()
        fr = inception_features(real_pool, net, protocol, dev)
        fs = inception_features(synth_pool, net, protocol, dev)
        print(f"\n=== protocol: {protocol} ===  features {fr.shape} / {fs.shape}  "
              f"({time.time()-t0:.0f}s)")
        for n in SIZES:
            if n > len(fr):
                continue
            v = frechet(fr[:n], fs[:n])
            res["results"][f"{protocol}|n{n}"] = {
                "protocol": protocol, "n_per_domain": n, "FID": v,
                "covariance_rank_deficient": bool(n <= INCEPTION_DIM),
                "rank_available": int(n - 1), "feature_dim": INCEPTION_DIM,
                "is_fixed_manifest": bool(n == 100)}
            print(f"  n={n:5d} per domain   FID = {v:10.4f}"
                  f"{'   (rank deficient: rank<=' + str(n-1) + ' of 2048)' if n <= INCEPTION_DIM else ''}"
                  f"{'   <- the fixed DGS manifest' if n == 100 else ''}")
        res["results"][f"{protocol}|features_shape"] = list(fr.shape)

    res["provenance"] = {
        "manifest_sha256_16": hashlib.sha256(open(MANIFEST, "rb").read()).hexdigest()[:16],
        "n_real_available": len(all_real), "n_synth_available": len(all_synth),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__}}
    json.dump(res, open(OUT / "fid_v2.json", "w"), indent=2)
    print(f"\nsaved -> {OUT/'fid_v2.json'}")


if __name__ == "__main__":
    main()
