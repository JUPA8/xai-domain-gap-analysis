# Why does batched Integrated Gradients agree with the reference loop on CPU but not on the
# A100?  Observed in the first CUDA pre-flight: Spearman 0.998 and raw relative difference
# 1.4e-01, against 1.0000 and 7e-04 on CPU.
#
# This script does NOT assume an answer. It measures the 2x2 design
#
#        reference loop | batched          x          CPU | CUDA
#
# on identical images, checkpoint, baseline, target and 200 integration steps, and separates
# the candidate causes:
#
#   H1  batching alone            -> compare ref vs batched WITHIN each device
#   H2  device alone              -> compare CPU vs CUDA for the SAME variant
#   H3  TF32 on Ampere            -> repeat with allow_tf32 disabled. TF32 keeps only 10
#                                    mantissa bits (~1e-3 relative per operation) and exists
#                                    only on compute capability >= 8.0, so it cannot show up
#                                    on CPU. This is the leading hypothesis.
#   H4  cuDNN algorithm selection -> repeat with deterministic=True, benchmark=False. cuDNN
#                                    may pick a different convolution algorithm for batch 1
#                                    than for batch 25, which is a real numerical change and
#                                    not mere summation reordering.
#   H5  float accumulation order  -> repeat the whole comparison in float64
#
# The decision is made on the quantity the sanity check actually reports - a Spearman rank
# correlation between the original and the randomized attribution map - not on raw tensors.
#
# Run on the A100:   python scripts/diagnose_ig_cuda.py --device cuda
# Run locally too:   python scripts/diagnose_ig_cuda.py --device cpu

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_v2 import load_image
from sanity_checks_v2 import fresh_model, randomize
from xai.v2.methods_v2 import (ig_saliency, integrated_gradients,
                               integrated_gradients_batched)

OUT = ROOT / "outputs/v2/validation"
N_IMAGES = 2
IG_STEPS = 200
IG_BATCH = 25


def compare(a, b):
    """Everything we might care about, for two attribution tensors."""
    a_np, b_np = a.detach().cpu().float().numpy(), b.detach().cpu().float().numpy()
    den = max(float(np.abs(a_np).max()), 1e-12)
    sa, sb = ig_saliency(a.detach().cpu()), ig_saliency(b.detach().cpu())
    na = sa / (sa.max() or 1)
    nb = sb / (sb.max() or 1)
    sign = float((np.sign(a_np) == np.sign(b_np)).mean())
    return {
        "raw_max_abs": float(np.abs(a_np - b_np).max()),
        "raw_relative": float(np.abs(a_np - b_np).max() / den),
        "raw_mean_abs": float(np.abs(a_np - b_np).mean()),
        "sign_agreement": sign,
        "saliency_spearman": float(spearmanr(sa.ravel(), sb.ravel()).statistic),
        "saliency_pearson": float(pearsonr(sa.ravel(), sb.ravel()).statistic),
        "normalised_max_abs": float(np.abs(na - nb).max()),
        "normalised_mean_abs": float(np.abs(na - nb).mean()),
    }


def run_variant(model, x, label, batched, dtype=torch.float32):
    if dtype == torch.float64:
        model = model.double()
        x = x.double()
    fn = integrated_gradients_batched if batched else integrated_gradients
    return fn(model, x, label, n_steps=IG_STEPS, batch=IG_BATCH) if batched \
        else fn(model, x, label, n_steps=IG_STEPS)


def backend_state():
    s = {"cudnn_enabled": torch.backends.cudnn.enabled,
         "cudnn_deterministic": torch.backends.cudnn.deterministic,
         "cudnn_benchmark": torch.backends.cudnn.benchmark}
    if torch.cuda.is_available():
        s["cudnn_allow_tf32"] = torch.backends.cudnn.allow_tf32
        s["matmul_allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
        s["gpu"] = torch.cuda.get_device_name(0)
        s["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    return s


def set_backend(tf32, deterministic):
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()
    dev = args.device
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA not available on this machine"); return 1
    OUT.mkdir(parents=True, exist_ok=True)

    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    items = man["real"][:1] + man["synthetic"][:1]
    items = items[:N_IMAGES]

    report = {"device": dev, "torch": torch.__version__, "ig_steps": IG_STEPS,
              "ig_batch": IG_BATCH, "initial_backend": backend_state(), "configs": {}}
    print(f"device {dev}   torch {torch.__version__}")
    print(f"backend at start: {json.dumps(backend_state())}")

    configs = [("default", None, None)]
    if dev == "cuda":
        configs = [("default (TF32 as PyTorch defaults it)", None, None),
                   ("TF32 OFF", False, None),
                   ("TF32 OFF + cudnn deterministic", False, True),
                   ("TF32 ON + cudnn deterministic", True, True)]

    for cfg_name, tf32, det in configs:
        if tf32 is not None or det is not None:
            set_backend(True if tf32 is None else tf32,
                        False if det is None else det)
        print(f"\n{'='*78}\nCONFIG: {cfg_name}\n{'='*78}")
        print(f"  backend: {json.dumps(backend_state())}")
        cfg = {"backend": backend_state(), "images": {}}

        for it in items:
            x_cpu = load_image(ROOT / it["path"])
            lab = it["label"]
            res = {}

            m_cpu = fresh_model("cpu")
            ref_cpu = run_variant(m_cpu, x_cpu, lab, batched=False)
            bat_cpu = run_variant(fresh_model("cpu"), x_cpu, lab, batched=True)
            res["H1_cpu_ref_vs_cpu_batched"] = compare(ref_cpu, bat_cpu)

            if dev == "cuda":
                x_d = x_cpu.to(dev)
                ref_d = run_variant(fresh_model(dev), x_d, lab, batched=False)
                bat_d = run_variant(fresh_model(dev), x_d, lab, batched=True)
                res["H1_cuda_ref_vs_cuda_batched"] = compare(ref_d, bat_d)
                res["H2_ref_cpu_vs_ref_cuda"] = compare(ref_cpu, ref_d)
                res["H2_batched_cpu_vs_batched_cuda"] = compare(bat_cpu, bat_d)

            # H5: the same comparison in float64
            ref64 = run_variant(fresh_model("cpu"), x_cpu, lab, False, torch.float64)
            bat64 = run_variant(fresh_model("cpu"), x_cpu, lab, True, torch.float64)
            res["H5_float64_cpu_ref_vs_batched"] = compare(ref64, bat64)
            if dev == "cuda":
                r64d = run_variant(fresh_model(dev), x_cpu.to(dev), lab, False, torch.float64)
                b64d = run_variant(fresh_model(dev), x_cpu.to(dev), lab, True, torch.float64)
                res["H5_float64_cuda_ref_vs_batched"] = compare(r64d, b64d)

            cfg["images"][it["image_id"]] = res
            print(f"\n  --- {it['image_id']} ({it['domain']}) ---")
            print(f"    {'comparison':38s} {'raw rel':>10s} {'sign agr':>9s} "
                  f"{'spearman':>11s} {'norm max':>10s}")
            for k, v in res.items():
                print(f"    {k:38s} {v['raw_relative']:10.3e} "
                      f"{v['sign_agreement']:9.4f} {v['saliency_spearman']:11.8f} "
                      f"{v['normalised_max_abs']:10.3e}")

        # --- the quantity the sanity test actually reports -------------------------------
        print(f"\n  DOWNSTREAM: the sanity-check rho itself (original vs fully randomized)")
        print(f"    {'image':24s} {'rho via reference':>18s} {'rho via batched':>16s} {'|diff|':>9s}")
        drift = []
        for it in items:
            x = load_image(ROOT / it["path"]).to(dev)
            vals = {}
            for batched in (False, True):
                m = fresh_model(dev)
                ref = ig_saliency(run_variant(m, x, it["label"], batched))
                g = torch.Generator().manual_seed(20260812)
                for blk in [m.classifier, m.backbone.layer4, m.backbone.layer3,
                            m.backbone.layer2, m.backbone.layer1]:
                    randomize(blk, g)
                cur = ig_saliency(run_variant(m, x, it["label"], batched))
                vals[batched] = float(spearmanr(ref.ravel(), cur.ravel()).statistic)
            d = abs(vals[False] - vals[True])
            drift.append(d)
            print(f"    {it['image_id'][:22]:24s} {vals[False]:+18.6f} {vals[True]:+16.6f} "
                  f"{d:9.2e}")
        cfg["downstream_rho_max_drift"] = float(max(drift))
        print(f"    -> largest change in the REPORTED quantity: {max(drift):.2e}")
        report["configs"][cfg_name] = cfg

    p = OUT / f"ig_diagnosis_{dev}.json"
    json.dump(report, open(p, "w"), indent=2)
    print(f"\nsaved -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
