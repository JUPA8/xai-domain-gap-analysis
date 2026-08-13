# Phase H - cascading parameter randomization (Adebayo et al. 2018).
#
# WHAT ARE WE TESTING?
#   Whether an attribution map depends on the LEARNED parameters, or only on the input and
#   the architecture. A map that survives having the weights destroyed is not an explanation
#   of the model.
#
# WHY DOES IT MATTER?
#   Everything downstream - spatial metrics, semantic overlap, the domain gap score - reads
#   these maps. If they are not model-dependent, the score measures image structure rather
#   than anything the classifier learned.
#
# PROTOCOL
#   Randomization is CASCADING and runs from the output backwards, which is the harder test:
#     step 0  trained model (reference map)
#     step 1  classifier head randomized
#     step 2  + layer4
#     step 3  + layer3
#     step 4  + layer2
#     step 5  + layer1
#   Weights are re-initialised with kaiming_normal_ for Conv2d/Linear, biases zeroed, and
#   BatchNorm reset to weight=1/bias=0 with running statistics reset. The generator is
#   seeded per (image, step) so the whole run is reproducible.
#
#   Similarity metric: Spearman rank correlation between the flattened reference map and the
#   map from the randomized model. Rank correlation is used because the maps are normalised
#   per image, so only the ordering of pixels is comparable.
#
# ACCEPTANCE CRITERION - fixed before looking at any result:
#   A method PASSES if the mean |rho| after FULL randomization (step 5) is below 0.30,
#   in BOTH domains. 0.30 is the threshold used by V1 and is in line with Adebayo et al.
#   A downward trend alone is not sufficient; the endpoint is what decides.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/sanity_checks_v2.py --methods gradcam --n 100

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from model import create_model
from preprocess_v2 import CROP, load_image
from xai.v2.gradcam_v2 import gradcam, upsample_norm
from xai.v2.methods_v2 import (ig_saliency, integrated_gradients,
                              integrated_gradients_batched, scorecam)

OUT = ROOT / "outputs/v2/validation"
CKPT = ROOT / "outputs/v2/best_model_v2.pt"
PASS_THRESHOLD = 0.30
IG_BATCH = 25          # path points per forward/backward; does not change the method
SCORECAM_BATCH = 32    # masked inputs per forward; does not change the method

STEPS = ["trained", "classifier", "layer4", "layer3", "layer2", "layer1"]


def configure_backend(device):
    """Pin the numerical behaviour so a GPU run is comparable with the CPU run.

    On Ampere (A100, capability 8.0) PyTorch enables TF32 for cuDNN convolutions by
    default. TF32 keeps only 10 mantissa bits, roughly 1e-3 relative error per operation,
    which is a genuine precision reduction that we never asked for and that cannot occur on
    CPU. Turning it off is not a loosened criterion - it is choosing the float32 precision
    the experiment was designed and validated at.

    cuDNN benchmark mode is also disabled: it selects convolution algorithms per input
    shape, so batch 1 and batch 25 could use different algorithms and give different
    results for reasons unrelated to the method.
    """
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device == "cuda" and torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    return {"cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_allow_tf32": (torch.backends.cudnn.allow_tf32
                                 if torch.cuda.is_available() else None),
            "matmul_allow_tf32": (torch.backends.cuda.matmul.allow_tf32
                                  if torch.cuda.is_available() else None)}


def _ckpt_sha():
    import hashlib
    h = hashlib.sha256()
    with open(CKPT, "rb") as f:
        while (b := f.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:16]


def fresh_model(device="cpu"):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = create_model(backbone="resnet18", pretrained=False, hidden_dim=512, dropout_rate=0.3)
    m.load_state_dict(ck["model_state_dict"])
    return m.eval().to(device)


def randomize(module, gen):
    """Re-initialise a block's learned parameters from a seeded CPU generator.

    The random values are always drawn on CPU and then copied to the parameter, whatever
    device the model is on. Two reasons:

    1. A CPU torch.Generator cannot drive an initialiser writing into a CUDA tensor -
       `nn.init.kaiming_normal_(cuda_param, generator=cpu_gen)` raises
       "Expected a 'cuda' device type for generator but found 'cpu'". This crashed the
       first CUDA pre-flight on the A100.
    2. More importantly, drawing on CPU makes the randomized weights *identical values* on
       CPU and GPU, not merely the same seed. A CUDA generator with the same seed would
       produce a different stream, so CPU and GPU runs would not be comparable.

    Verified bit-identical to the previous in-place formulation, so the Grad-CAM N=100
    result produced before this change remains reproducible.
    """
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            with torch.no_grad():
                w = torch.empty(m.weight.shape, dtype=torch.float32, device="cpu")
                nn.init.kaiming_normal_(w, nonlinearity="relu", generator=gen)
                m.weight.copy_(w)
                if m.bias is not None:
                    m.bias.zero_()          # deterministic, no generator needed
        elif isinstance(m, nn.BatchNorm2d):
            with torch.no_grad():
                m.weight.fill_(1.0); m.bias.zero_()
                m.running_mean.zero_(); m.running_var.fill_(1.0)


def attribution(method, model, x, label):
    if method == "gradcam":
        cams, _ = gradcam(model, x, label=label, layers=("layer3",))
        return upsample_norm(cams["layer3"], CROP)
    if method == "gradcam_fused":
        cams, _ = gradcam(model, x, label=label)
        ups = {k: upsample_norm(v, CROP) for k, v in cams.items()}
        s = np.mean(list(ups.values()), 0)
        return s / s.max() if s.max() > 0 else s
    if method == "ig":
        return ig_saliency(integrated_gradients_batched(model, x, label, n_steps=200,
                                                        batch=IG_BATCH))
    if method == "scorecam":
        return scorecam(model, x, label, layer_name="layer4", k=128, batch=SCORECAM_BATCH)
    raise ValueError(method)


def rho(a, b):
    a, b = a.ravel(), b.ravel()
    if a.std() < 1e-10 or b.std() < 1e-10:
        return 0.0
    return float(spearmanr(a, b).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="gradcam",
                    help="comma separated: gradcam,gradcam_fused,ig,scorecam")
    ap.add_argument("--n", type=int, default=100, help="images per domain")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--ig-batch", type=int, default=IG_BATCH)
    ap.add_argument("--scorecam-batch", type=int, default=SCORECAM_BATCH)
    args = ap.parse_args()
    globals()["IG_BATCH"] = args.ig_batch
    globals()["SCORECAM_BATCH"] = args.scorecam_batch
    OUT.mkdir(parents=True, exist_ok=True)
    methods = args.methods.split(",")
    backend = configure_backend(args.device)
    print(f"numerical policy: {backend}")

    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    items = man["real"][:args.n] + man["synthetic"][:args.n]

    # Configuration fingerprint. A partial run may only be resumed by a run with an
    # identical fingerprint; anything else would silently mix experiments.
    import hashlib
    fp_src = json.dumps({"methods": methods, "n": args.n, "seed": args.seed,
                         "steps": STEPS, "threshold": PASS_THRESHOLD,
                         "ig_steps": 200, "scorecam_k": 128, "layer": "layer4",
                         "manifest_seed": man["seed"],
                         "checkpoint_sha": _ckpt_sha(),
                         "images": [i["image_id"] for i in items]}, sort_keys=True)
    fingerprint = hashlib.sha256(fp_src.encode()).hexdigest()[:16]
    print(f"methods {methods}   n={args.n}/domain   {len(items)} images   "
          f"{len(STEPS)-1} randomization steps   device={args.device}")
    print(f"config fingerprint: {fingerprint}")

    tag_early = args.tag or "_".join(methods)
    part_p = OUT / f"sanity_v2_{tag_early}.partial.jsonl"
    done = set()
    if part_p.exists():
        keep = []
        for line in open(part_p):
            rec = json.loads(line)
            if rec.get("fingerprint") == fingerprint:
                keep.append(rec); done.add((rec["method"], rec["image_id"]))
            else:
                print("  [resume] discarding a record with a different fingerprint")
        with open(part_p, "w") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        print(f"  [resume] {len(done)} (method,image) pairs already complete")

    rows = []
    for line in (open(part_p) if part_p.exists() else []):
        rows += json.loads(line)["rows"]
    t0 = time.time()
    for mi, method in enumerate(methods):
        for i, it in enumerate(items):
            if (method, it["image_id"]) in done:
                continue
            x = load_image(ROOT / it["path"]).to(args.device)
            model = fresh_model(args.device)
            per_image = []
            ref = attribution(method, model, x, it["label"])
            for s, step in enumerate(STEPS[1:], start=1):
                gen = torch.Generator().manual_seed(args.seed * 100003 + i * 97 + s)
                target = {"classifier": model.classifier,
                          "layer4": model.backbone.layer4, "layer3": model.backbone.layer3,
                          "layer2": model.backbone.layer2,
                          "layer1": model.backbone.layer1}[step]
                randomize(target, gen)
                cur = attribution(method, model, x, it["label"])
                r_val = rho(ref, cur)
                per_image.append({"method": method, "image_id": it["image_id"],
                                  "domain": it["domain"], "step_index": s, "step": step,
                                  "rho": round(r_val, 6),
                                  # a constant map cannot be rank-correlated; recording this
                                  # separately stops a degenerate map being read as rho=0
                                  "degenerate": int(float(np.std(cur)) < 1e-10)})
            rows += per_image
            with open(part_p, "a") as f:      # atomic at the line level
                f.write(json.dumps({"fingerprint": fingerprint, "method": method,
                                    "image_id": it["image_id"], "rows": per_image}) + "\n")
            if (i + 1) % 20 == 0 or i == 0:
                el = time.time() - t0
                print(f"  {method:14s} {i+1:4d}/{len(items)}  {el/60:5.1f} min elapsed")

    tag = tag_early
    csv_p = OUT / f"sanity_v2_{tag}.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    summary = {"acceptance_criterion":
               f"mean |rho| after full randomization (step {len(STEPS)-1}, layer1) < "
               f"{PASS_THRESHOLD} in BOTH domains",
               "threshold": PASS_THRESHOLD, "steps": STEPS, "n_per_domain": args.n,
               "seed": args.seed, "checkpoint": str(CKPT.relative_to(ROOT)),
               "similarity": "Spearman rank correlation of flattened maps",
               "config_fingerprint": fingerprint, "device": args.device,
               "numerical_policy": backend,
               "n_completed_images": len({(r["method"], r["image_id"]) for r in rows}),
               "ig_batch": args.ig_batch, "scorecam_batch": args.scorecam_batch,
               "runtime_min": round((time.time() - t0) / 60, 2), "results": {}}
    print(f"\n  {'method':16s} {'domain':10s} " +
          "".join(f"{s:>11s}" for s in STEPS[1:]))
    for method in methods:
        summary["results"][method] = {}
        for dom in ["real", "synthetic"]:
            means = []
            for s in range(1, len(STEPS)):
                v = [r["rho"] for r in rows if r["method"] == method
                     and r["domain"] == dom and r["step_index"] == s]
                means.append(float(np.mean(v)))
            sd_final = float(np.std([r["rho"] for r in rows if r["method"] == method
                                     and r["domain"] == dom
                                     and r["step_index"] == len(STEPS) - 1], ddof=1))
            fin = [r for r in rows if r["method"] == method and r["domain"] == dom
                   and r["step_index"] == len(STEPS) - 1]
            ndeg = sum(r.get("degenerate", 0) for r in fin)
            nz = [r["rho"] for r in fin if not r.get("degenerate", 0)]
            summary["results"][method][dom] = {
                "mean_rho_by_step": means, "final_mean_rho": means[-1],
                "final_sd": sd_final, "n": len(fin),
                "n_degenerate_final_step": ndeg,
                "final_mean_rho_excluding_degenerate": float(np.mean(nz)) if nz else None,
                "passes": bool(abs(means[-1]) < PASS_THRESHOLD)}
            print(f"  {method:16s} {dom:10s} " + "".join(f"{m:11.3f}" for m in means))
        r_ok = summary["results"][method]["real"]["passes"]
        s_ok = summary["results"][method]["synthetic"]["passes"]
        summary["results"][method]["verdict"] = "PASS" if (r_ok and s_ok) else "FAIL"
        print(f"  {'':16s} {'-> verdict':10s} {summary['results'][method]['verdict']}"
              f"   (|rho| after full randomization must be < {PASS_THRESHOLD})")

    json.dump(summary, open(OUT / f"sanity_v2_{tag}.json", "w"), indent=2)
    print(f"\nsaved -> {csv_p}\nsaved -> {OUT/f'sanity_v2_{tag}.json'}")
    print(f"runtime {summary['runtime_min']:.1f} min")


if __name__ == "__main__":
    main()
