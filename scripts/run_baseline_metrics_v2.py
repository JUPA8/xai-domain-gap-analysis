# Conventional distribution-distance baselines, for contrast with the attribution-based DGS.
#
# QUESTION: what does the attribution-based DGS reveal that a conventional distribution
# distance does not? The baselines are here to CONTEXTUALISE the DGS, not to be put on the
# same scale as it.
#
# WHAT IS COMPARED - declared before computing anything
#   representation   FEATURE SPACE, not image space: the 512-d global-average-pooled
#                    penultimate features of a frozen ImageNet-pretrained ResNet18.
#   why not the domain classifier's own features
#                    it was trained to separate exactly these two sets, so any distance in
#                    its feature space is circular by construction.
#   why not Inception
#                    the standard FID uses InceptionV3 pool3 (2048-d). Those weights are not
#                    available offline here, and 2048 dimensions from 100 samples would be
#                    far worse conditioned than 512. The Frechet number below is therefore
#                    reported as "FD (ResNet18-ImageNet)" and is NOT comparable to any
#                    published FID value. Calling it FID would be wrong.
#   preprocessing    identical to the frozen protocol - resize short side to 224, centre crop
#                    224, ImageNet normalisation - so the baseline sees exactly the pixels
#                    the classifier and the attributions saw.
#   sample           the same fixed 100 + 100 manifest as every other experiment, plus a
#                    larger 1000 + 1000 estimate from the splits as a stability check on the
#                    ESTIMATOR (not a change of sample for any DGS result).
#
# METRIC DEFINITIONS
#   FD    ||mu_r - mu_s||^2 + Tr(S_r + S_s - 2 (S_r S_s)^(1/2))   (Frechet/Wasserstein-2
#         between Gaussians fitted to the features; the FID formula, different features).
#         CAVEAT stated in advance: with n = 100 and d = 512 the covariances are rank
#         deficient (rank <= 99), so this estimate is unreliable at the fixed sample size.
#         It is reported with that caveat, and also after PCA to 64 dimensions where the
#         covariance is estimable.
#   MMD^2 biased and unbiased estimates with an RBF kernel, bandwidth from the median
#         heuristic on the pooled sample. MMD needs no covariance estimate, so it is the
#         statistically sound choice at n = 100 and is the HEADLINE baseline here.
#         A permutation test (5000 permutations) gives a p-value - something the DGS
#         protocol does not provide.
#   H-divergence proxy: the domain classifier's own hold-out accuracy. Ben-David et al.
#         (2010) bound the domain divergence by the accuracy of a domain discriminator, and
#         that framing is already the project's motivation, so it belongs here as a baseline.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/run_baseline_metrics_v2.py

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import linalg
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data_v2 import load_splits
from preprocess_v2 import load_image

OUT = ROOT / "outputs/v2/baseline"
MANIFEST = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
PERM_SEED = 20260816
N_PERM = 5000
PCA_DIM = 64


def features(paths, model, device="cpu", batch=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            x = torch.stack([load_image(p) for p in paths[i:i + batch]]).to(device)
            out.append(model(x).flatten(1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def mmd2(a, b, gamma):
    def k(x, y):
        d = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
        return np.exp(-gamma * d)
    kaa, kbb, kab = k(a, a), k(b, b), k(a, b)
    n, m = len(a), len(b)
    biased = kaa.mean() + kbb.mean() - 2 * kab.mean()
    ua = (kaa.sum() - np.trace(kaa)) / (n * (n - 1))
    ub = (kbb.sum() - np.trace(kbb)) / (m * (m - 1))
    return float(biased), float(ua + ub - 2 * kab.mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.load(open(MANIFEST))
    dev = "cpu"

    net = resnet18(weights="IMAGENET1K_V1")
    net.fc = nn.Identity()
    net = net.to(dev).eval()
    print("feature extractor : ImageNet-pretrained ResNet18, penultimate 512-d, FROZEN")
    print("                    (NOT the domain classifier - that would be circular)")

    res = {"declared_before_running": {
        "representation": "feature space, 512-d penultimate features of a frozen "
                          "ImageNet-pretrained ResNet18",
        "why_not_domain_classifier": "trained to separate exactly these sets - circular",
        "why_not_inception": "InceptionV3 weights unavailable offline; 2048-d from n=100 "
                             "would be worse conditioned. The Frechet value is therefore "
                             "FD (ResNet18-ImageNet) and is NOT comparable to published FID",
        "preprocessing": "identical to the frozen protocol (resize short side 224, centre "
                         "crop 224, ImageNet normalisation)",
        "headline_baseline": "MMD with a permutation test - it needs no covariance estimate "
                             "and is sound at n=100",
        "fd_caveat": "with n=100 and d=512 the covariances have rank <= 99, so FD at the "
                     "fixed sample size is unreliable; PCA-64 version reported alongside",
        "n_permutations": N_PERM, "permutation_seed": PERM_SEED, "pca_dim": PCA_DIM}}

    for tag, real_paths, synth_paths in [
        ("fixed_manifest_100",
         [ROOT / e["path"] for e in man["real"]],
         [ROOT / e["path"] for e in man["synthetic"]]),
    ] + ([("large_sample", None, None)] if True else []):
        if tag == "large_sample":
            sp = load_splits(ROOT / "splits.json")
            allrows = sp["train"] + sp["val"] + sp["test"]
            # load_splits returns (path, label) tuples
            real_paths = [p_ for p_, lab in allrows if lab == 0]
            synth_paths = [p_ for p_, lab in allrows if lab == 1]
        t0 = time.time()
        print(f"\n=== {tag}: {len(real_paths)} real, {len(synth_paths)} synthetic ===")
        fr = features(real_paths, net, dev)
        fs = features(synth_paths, net, dev)
        print(f"  features {fr.shape} / {fs.shape}  ({time.time()-t0:.0f}s)")

        fd_full = frechet(fr, fs)
        # PCA on the pooled sample, then FD in the reduced space
        pooled = np.concatenate([fr, fs])
        mu = pooled.mean(0)
        U, S, Vt = np.linalg.svd(pooled - mu, full_matrices=False)
        P = Vt[:PCA_DIM].T
        fd_pca = frechet((fr - mu) @ P, (fs - mu) @ P)

        # MMD, median heuristic on the pooled sample
        idx = np.random.default_rng(0).permutation(len(pooled))[:400]
        sub = pooled[idx]
        d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
        med = np.median(d2[d2 > 0])
        gamma = 1.0 / med
        b, u = mmd2(fr, fs, gamma)

        # The permutation test is run on the FIXED MANIFEST only - that is the sample every
        # DGS result uses, and a 5000 x 2000^2 permutation on the large sample is not
        # tractable and would add nothing. The large sample is a point-estimate stability
        # check on the ESTIMATOR. Declared here, not decided from the numbers.
        if tag == "fixed_manifest_100":
            rng = np.random.default_rng(PERM_SEED)
            n = len(fr)
            null = []
            for _ in range(N_PERM):
                pp = rng.permutation(len(pooled))
                null.append(mmd2(pooled[pp[:n]], pooled[pp[n:]], gamma)[1])
            null = np.array(null)
            pval = float((null >= u).mean())
        else:
            null = np.array([np.nan])
            pval = float("nan")

        res[tag] = {"n_real": len(fr), "n_synth": len(fs), "feature_dim": int(fr.shape[1]),
                    "FD_resnet18_full512": fd_full,
                    "FD_resnet18_pca64": fd_pca,
                    "covariance_rank_deficient": bool(len(fr) <= fr.shape[1]),
                    "mmd_gamma_median_heuristic": float(gamma),
                    "MMD2_biased": b, "MMD2_unbiased": u,
                    "MMD2_permutation_p": pval,
                    "MMD2_null_mean": float(null.mean()),
                    "MMD2_null_q95": float(np.percentile(null, 95)),
                    "permutation_test_run": bool(np.isfinite(pval)),
                    "runtime_s": round(time.time() - t0, 1)}
        print(f"  FD  (512-d, rank-deficient at n=100): {fd_full:12.4f}")
        print(f"  FD  (PCA-{PCA_DIM}):                        {fd_pca:12.4f}")
        print(f"  MMD^2 unbiased                       : {u:12.6f}   "
              + (f"permutation p = {pval:.4f}  (null mean {null.mean():.2e}, "
                 f"q95 {np.percentile(null,95):.2e})" if np.isfinite(pval)
                 else "(permutation test on the fixed manifest only)"))

    # H-divergence proxy from the project's own classifier
    vr = json.load(open(ROOT / "outputs/v2/validation_report_v2.json"))
    tr = json.load(open(ROOT / "outputs/v2/test_results_v2.json"))
    res["h_divergence_proxy"] = {
        "definition": "Ben-David et al. (2010): a domain discriminator's accuracy bounds the "
                      "H-divergence. 2*(acc - 0.5) is the standard proxy.",
        "test_accuracy": tr["metrics"]["test"]["accuracy"],
        "holdout_accuracy": vr["holdout"]["accuracy"],
        "proxy_2acc_minus_1": 2 * vr["holdout"]["accuracy"] - 1,
        "n_holdout": 600,
        "note": "at accuracy 1.0000 the proxy saturates at its maximum of 1.0 and cannot "
                "resolve the size of the gap any further - which is precisely the motivation "
                "for an attribution-based score"}
    print(f"\n  H-divergence proxy (Ben-David): 2*acc-1 = "
          f"{res['h_divergence_proxy']['proxy_2acc_minus_1']:.4f} (SATURATED)")

    res["provenance"] = {
        "manifest_sha256_16": hashlib.sha256(open(MANIFEST, "rb").read()).hexdigest()[:16],
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__}}
    json.dump(res, open(OUT / "baseline_metrics_v2.json", "w"), indent=2)
    print(f"\nsaved -> {OUT/'baseline_metrics_v2.json'}")


if __name__ == "__main__":
    main()
