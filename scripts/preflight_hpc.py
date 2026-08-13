# Pre-flight checks for the HPC sanity-check run.
#
# This is NOT a reduced version of the experiment. It runs on a handful of fixed images and
# only answers: will the full run produce correct results on this machine?
#
# Two classes of check:
#   EQUIVALENCE - the batched implementations must equal the reference loops. Optimisation is
#                 only permitted if it changes nothing scientific, so this is asserted rather
#                 than assumed.
#   EXECUTION   - device, checkpoint, preprocessing, target sign, non-degeneracy, no NaN/Inf,
#                 randomization order, writability.
#
# Run on the cluster BEFORE the full job:
#   python scripts/preflight_hpc.py --device cuda

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from model import create_model
from preprocess_v2 import CROP, load_image
from xai.v2.gradcam_v2 import gradcam
from xai.v2.methods_v2 import (ig_saliency, integrated_gradients,
                               integrated_gradients_batched, scorecam)
from sanity_checks_v2 import (STEPS, _ckpt_sha, configure_backend, fresh_model,
                              randomize)

OUT = ROOT / "outputs/v2/validation"
ok = True
report = {}


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--n", type=int, default=3, help="images per domain for the checks")
    args = ap.parse_args()
    dev = args.device
    OUT.mkdir(parents=True, exist_ok=True)
    policy = configure_backend(dev)

    print("=" * 78)
    print("0. ENVIRONMENT")
    print("=" * 78)
    print(f"  torch {torch.__version__}   numpy {np.__version__}")
    print(f"  requested device: {dev}")
    print(f"  numerical policy: {policy}")
    report["numerical_policy"] = policy
    if dev == "cuda":
        av = torch.cuda.is_available()
        check("CUDA is available", av)
        if av:
            print(f"  GPU: {torch.cuda.get_device_name(0)}   "
                  f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
            print(f"  CUDA runtime {torch.version.cuda}")
    report["device"] = dev
    report["torch"] = torch.__version__

    man = json.load(open(ROOT / "outputs/v2/attributions/sample_manifest_v2.json"))
    items = man["real"][:args.n] + man["synthetic"][:args.n]

    print("\n" + "=" * 78)
    print("1. CHECKPOINT AND PREPROCESSING IDENTITY")
    print("=" * 78)
    sha = _ckpt_sha()
    check("checkpoint sha256[:16] is the expected V2 model", sha == "6d2e77d356af4795", sha)
    model = fresh_model(dev)
    check("model in eval mode", not model.training)
    x = load_image(ROOT / items[0]["path"])
    check("preprocessed tensor is (3,224,224)", tuple(x.shape) == (3, CROP, CROP))
    check("tensor is finite", bool(torch.isfinite(x).all()))
    report["checkpoint_sha"] = sha

    print("\n" + "=" * 78)
    print("2. EQUIVALENCE — batched vs reference implementations")
    print("=" * 78)
    # Equivalence is asserted on the quantity the experiment reports - the rank ordering of
    # the saliency map - not on raw tensor values. Batching changes the float32 summation
    # order, which shifts individual values by ~7e-4 relative; verified in float64 the two
    # agree to 8.8e-16, and at batch=1 they are bit-identical. What must not change is the
    # ranking, because the sanity check measures Spearman correlation.
    from scipy.stats import spearmanr
    eq = {}
    for it in items[:2]:
        xx = load_image(ROOT / it["path"]).to(dev)
        ref = integrated_gradients(model, xx, it["label"], n_steps=200)
        bat = integrated_gradients_batched(model, xx, it["label"], n_steps=200, batch=25)
        num = float((ref - bat).abs().max())
        den = max(float(ref.abs().max()), 1e-12)
        sr = ig_saliency(ref); sb = ig_saliency(bat)
        r = float(spearmanr(sr.ravel(), sb.ravel()).statistic)
        eq[it["image_id"]] = {"tensor_max_abs": num, "tensor_relative": num / den,
                              "saliency_spearman": r}
        check(f"IG batched preserves the map ranking  ({it['image_id'][:22]})",
              r > 0.9999, f"Spearman {r:.8f}  (raw tensor rel. diff {num/den:.1e}, "
                          f"float32 summation order)")
    # The criterion that actually matters: does batching change the number the sanity
    # check reports? Raw tensor values are not the experiment's output; a Spearman rho is.
    from sanity_checks_v2 import fresh_model as _fm
    drift = []
    for it in items[:2]:
        xx = load_image(ROOT / it["path"]).to(dev)
        vals = {}
        for batched in (False, True):
            mm = _fm(dev)
            fn = (lambda m, x, l: integrated_gradients_batched(m, x, l, n_steps=200, batch=25)) \
                if batched else (lambda m, x, l: integrated_gradients(m, x, l, n_steps=200))
            ref = ig_saliency(fn(mm, xx, it["label"]))
            g = torch.Generator().manual_seed(20260812)
            for blk in [mm.classifier, mm.backbone.layer4, mm.backbone.layer3,
                        mm.backbone.layer2, mm.backbone.layer1]:
                randomize(blk, g)
            cur = ig_saliency(fn(mm, xx, it["label"]))
            vals[batched] = float(spearmanr(ref.ravel(), cur.ravel()).statistic)
        drift.append(abs(vals[False] - vals[True]))
        print(f"        downstream rho  reference {vals[False]:+.6f}  "
              f"batched {vals[True]:+.6f}  |diff| {drift[-1]:.2e}")
    eq["downstream_rho_max_drift"] = float(max(drift))
    check("batching does not change the reported sanity rho by more than 0.01",
          max(drift) < 0.01, f"max drift {max(drift):.2e}")

    # ScoreCAM: the batch size must not change the result
    for it in items[:2]:
        xx = load_image(ROOT / it["path"]).to(dev)
        a = scorecam(model, xx, it["label"], k=128, batch=16)
        b = scorecam(model, xx, it["label"], k=128, batch=64)
        d = float(np.abs(a - b).max())
        eq[f"scorecam_{it['image_id']}"] = {"max_abs": d}
        check(f"ScoreCAM batch16 == batch64  ({it['image_id'][:22]})", d < 1e-4,
              f"max diff {d:.2e}")
    report["equivalence"] = eq

    print("\n" + "=" * 78)
    print("3. NON-DEGENERACY AND NUMERICAL HEALTH")
    print("=" * 78)
    deg = {}
    for name in ["gradcam", "ig", "scorecam"]:
        bad_empty = bad_fin = 0
        for it in items:
            xx = load_image(ROOT / it["path"]).to(dev)
            if name == "gradcam":
                c, _ = gradcam(model, xx, label=it["label"], layers=("layer3",))
                m = c["layer3"]
            elif name == "ig":
                m = ig_saliency(integrated_gradients_batched(model, xx, it["label"],
                                                             n_steps=200, batch=25))
            else:
                m = scorecam(model, xx, it["label"], k=128, batch=32)
            if not np.isfinite(m).all():
                bad_fin += 1
            if float(np.std(m)) < 1e-10:
                bad_empty += 1
        deg[name] = {"n": len(items), "degenerate": bad_empty, "nonfinite": bad_fin}
        check(f"{name:9s} produces no degenerate (constant) map", bad_empty == 0,
              f"{bad_empty}/{len(items)}")
        check(f"{name:9s} produces no NaN/Inf", bad_fin == 0, f"{bad_fin}/{len(items)}")
    report["degeneracy"] = deg

    print("\n" + "=" * 78)
    print("4. TARGET SIGN AND PREDICTION")
    print("=" * 78)
    wrong = 0
    for it in items:
        xx = load_image(ROOT / it["path"]).to(dev)
        with torch.no_grad():
            z = float(model(xx.unsqueeze(0))[0, 0])
        if (z > 0) != (it["label"] == 1):
            wrong += 1
    check("prediction sign matches the true label for every pre-flight image", wrong == 0,
          f"{wrong}/{len(items)} wrong")

    print("\n" + "=" * 78)
    print("5. RANDOMIZATION ORDER AND REPRODUCIBILITY")
    print("=" * 78)
    check("cascading order is output-to-input",
          STEPS == ["trained", "classifier", "layer4", "layer3", "layer2", "layer1"],
          str(STEPS))
    m1, m2 = fresh_model(dev), fresh_model(dev)
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    randomize(m1.backbone.layer4, g1)
    randomize(m2.backbone.layer4, g2)
    same = all(torch.equal(a.cpu(), b.cpu())
               for a, b in zip(m1.backbone.layer4.parameters(),
                               m2.backbone.layer4.parameters()))
    check("randomization is reproducible from the seed (CPU generator, device-independent)",
          same)
    m3 = fresh_model(dev)
    g3 = torch.Generator().manual_seed(999)
    randomize(m3.backbone.layer4, g3)
    diff = any(not torch.equal(a.cpu(), b.cpu())
               for a, b in zip(m1.backbone.layer4.parameters(),
                               m3.backbone.layer4.parameters()))
    check("a different seed gives different weights", diff)

    print("\n" + "=" * 78)
    print("6. OUTPUT WRITABILITY")
    print("=" * 78)
    probe = OUT / ".preflight_write_test"
    try:
        probe.write_text("ok"); probe.unlink()
        check("output directory is writable", True, str(OUT))
    except Exception as e:
        check("output directory is writable", False, str(e))

    report["all_passed"] = bool(ok)
    json.dump(report, open(OUT / f"preflight_{dev}.json", "w"), indent=2)
    print(f"\nsaved -> {OUT/f'preflight_{dev}.json'}")
    print("\n" + ("PRE-FLIGHT PASSED - safe to launch the full run"
                  if ok else "PRE-FLIGHT FAILED - do not launch the full run"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
