# Mathematical and numerical audit of the V2 Grad-CAM implementation.
#
# Nothing here is taken on trust from V1. Four independent things are established:
#   1. tensor shapes at every step of the computation
#   2. the project implementation agrees with a reference implementation that obtains the
#      gradients by a different mechanism (autograd.grad on the activation, not a module
#      backward hook)
#   3. alpha_k is verified against FINITE DIFFERENCES - perturbing channel k of the
#      activation by eps must change the logit by eps * Z * alpha_k
#   4. the target-score question is settled by measurement, not by inheriting V1's choice
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/audit_gradcam_v2.py

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data_v2 import load_splits
from model import create_model
from preprocess_v2 import load_image
from xai.v2.gradcam_v2 import LAYERS, gradcam, get_layers

OUT = ROOT / "outputs/v2"
ok = True
report = {}


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def load_model():
    ck = torch.load(OUT / "best_model_v2.pt", map_location="cpu", weights_only=False)
    m = create_model(backbone="resnet18", pretrained=False, hidden_dim=512, dropout_rate=0.3)
    m.load_state_dict(ck["model_state_dict"])
    return m.eval(), ck


def reference_cam(model, x, label, layer_name):
    """Independent reference: capture the activation, then use autograd.grad on it.

    Different mechanism from the project code, which uses register_full_backward_hook on
    the module. If both agree, the hook wiring is correct.
    """
    store = {}
    layer = get_layers(model)[layer_name]
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("A", o))
    z = model(x.unsqueeze(0))[0, 0]
    h.remove()
    A = store["A"]
    y = z if label == 1 else -z
    (g,) = torch.autograd.grad(y, A)
    alpha = g[0].mean(dim=(1, 2))
    cam = F.relu((alpha[:, None, None] * A[0].detach()).sum(0))
    return cam.numpy(), alpha.detach().numpy(), float(z.detach())


model, ck = load_model()
splits = load_splits()
real_p = next(p for p, l in splits["test"] if l == 0)
synth_p = next(p for p, l in splits["test"] if l == 1)
cases = [("real (Cityscapes)", real_p, 0), ("synthetic (GTA5)", synth_p, 1)]

# ------------------------------------------------------------------ 1
print("=" * 78)
print("1. TENSOR SHAPES AT EVERY STEP")
print("=" * 78)
expected = {"layer2": (128, 28, 28), "layer3": (256, 14, 14), "layer4": (512, 7, 7)}
x = load_image(real_p)
cams, info = gradcam(model, x, label=0)
check("input tensor is (3,224,224)", tuple(x.shape) == (3, 224, 224), str(tuple(x.shape)))
for n in LAYERS:
    fs = tuple(info["layers"][n]["feature_shape"])
    check(f"{n}: activation A_k has shape {expected[n]}", fs == expected[n], str(fs))
    check(f"{n}: CAM has the layer's spatial shape {expected[n][1:]}",
          cams[n].shape == expected[n][1:], str(cams[n].shape))
    check(f"{n}: CAM is non-negative after ReLU", cams[n].min() >= 0,
          f"min={cams[n].min():.4f}")
    check(f"{n}: CAM is finite", np.isfinite(cams[n]).all())
    check(f"{n}: CAM is not identically zero", cams[n].max() > 0,
          f"max={cams[n].max():.4f}, nonzero={info['layers'][n]['cam_nonzero_frac']:.1%}")
report["shapes"] = {n: info["layers"][n]["feature_shape"] for n in LAYERS}

# ------------------------------------------------------------------ 2
print("\n" + "=" * 78)
print("2. PROJECT IMPLEMENTATION vs INDEPENDENT REFERENCE IMPLEMENTATION")
print("=" * 78)
agree = {}
for tag, p, lab in cases:
    xx = load_image(p)
    cams, info = gradcam(model, xx, label=lab)
    for n in LAYERS:
        ref, alpha_ref, z_ref = reference_cam(model, xx, lab, n)
        num = np.abs(cams[n] - ref).max()
        den = max(float(np.abs(ref).max()), 1e-12)
        rel = num / den
        agree[f"{tag}|{n}"] = {"max_abs_diff": float(num), "relative": float(rel)}
        check(f"{tag:18s} {n}: matches reference (rel. max diff)", rel < 1e-5,
              f"{rel:.2e}   logit {info['logit']:+.4f} vs {z_ref:+.4f}")
report["reference_agreement"] = agree

# ------------------------------------------------------------------ 3
print("\n" + "=" * 78)
print("3. alpha_k VERIFIED BY FINITE DIFFERENCES")
print("=" * 78)
print("  alpha_k = (1/Z) sum_ij dz/dA_kij, so adding eps to every spatial position of")
print("  channel k must change the target score by  eps * Z * alpha_k.")
fd = {}
for tag, p, lab in cases:
    xx = load_image(p)
    layer_name = "layer4"
    layer = get_layers(model)[layer_name]

    store = {}
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("A", o))
    z0 = model(xx.unsqueeze(0))[0, 0]
    h.remove()
    A = store["A"]
    y = z0 if lab == 1 else -z0
    (g,) = torch.autograd.grad(y, A)
    alpha = g[0].mean(dim=(1, 2))
    Z = A.shape[2] * A.shape[3]

    # channels with the largest |alpha| give the cleanest signal-to-noise
    idx = torch.argsort(alpha.abs(), descending=True)[:5].tolist()
    eps = 1e-2
    errs = []
    for k in idx:
        hh = layer.register_forward_hook(
            lambda m, i, o, kk=k: o.index_copy(1, torch.tensor([kk]),
                                               o[:, kk:kk + 1] + eps))
        with torch.no_grad():
            z1 = model(xx.unsqueeze(0))[0, 0]
        hh.remove()
        y1 = z1 if lab == 1 else -z1
        measured = float(y1 - y.detach())
        predicted = eps * Z * float(alpha[k])
        errs.append(abs(measured - predicted) / max(abs(predicted), 1e-9))
        print(f"    {tag:18s} k={k:3d}  measured dy={measured:+.5f}  "
              f"predicted eps*Z*alpha={predicted:+.5f}  rel.err={errs[-1]:.3%}")
    fd[tag] = {"max_rel_err": float(max(errs)), "eps": eps, "Z": int(Z), "channels": idx}
    check(f"{tag:18s} finite-difference agreement (5 strongest channels)",
          max(errs) < 0.05, f"max rel. err {max(errs):.2%}")
report["finite_difference"] = fd

# ------------------------------------------------------------------ 4
print("\n" + "=" * 78)
print("4. TARGET SCORE: is  -logit  the right target for real images?")
print("=" * 78)
print("  Comparing, on the SAME real image, the CAM obtained from -z (evidence for real)")
print("  against the CAM obtained from +z (evidence for synthetic).")
xx = load_image(real_p)
tgt = {}
for name, lab in [("-logit (evidence FOR real)", 0), ("+logit (evidence FOR synthetic)", 1)]:
    c, i2 = gradcam(model, xx, label=lab)
    row = {n: {"nonzero_frac": float((c[n] > 0).mean()), "max": float(c[n].max())}
           for n in LAYERS}
    tgt[name] = row
    print(f"    {name:34s} " + "  ".join(
        f"{n}: {row[n]['nonzero_frac']*100:5.1f}% nonzero" for n in LAYERS))
# the two targets differ only in the sign of alpha, so their CAMs are complementary
c_neg, _ = gradcam(model, xx, label=0)
c_pos, _ = gradcam(model, xx, label=1)
for n in LAYERS:
    overlap = float(((c_neg[n] > 0) & (c_pos[n] > 0)).mean())
    check(f"{n}: the two targets give near-disjoint support (ReLU keeps opposite halves)",
          overlap < 0.05, f"overlap {overlap:.1%}")
kill = np.mean([1 - (c_pos[n] > 0).mean() for n in LAYERS])
print(f"\n  On a real image, using +logit would zero {kill*100:.0f}% of the map on average.")
print("  Using -logit for real images is therefore not a convenience: it is the two-class")
print("  Grad-CAM target for the class the image belongs to. CONFIRMED.")
report["target_score"] = tgt

# ------------------------------------------------------------------ 5
print("\n" + "=" * 78)
print("5. LOGIT vs PROBABILITY AS THE DIFFERENTIATED SCALAR")
print("=" * 78)
xx = load_image(synth_p)
layer = get_layers(model)["layer4"]
store = {}
h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("A", o))
z = model(xx.unsqueeze(0))[0, 0]
h.remove()
A = store["A"]
(g_logit,) = torch.autograd.grad(z, A, retain_graph=True)
(g_prob,) = torch.autograd.grad(torch.sigmoid(z), A)
a_l = g_logit[0].mean(dim=(1, 2))
a_p = g_prob[0].mean(dim=(1, 2))
sig_prime = float(torch.sigmoid(z) * (1 - torch.sigmoid(z)))
cam_l = F.relu((a_l[:, None, None] * A[0].detach()).sum(0)).numpy()
cam_p = F.relu((a_p[:, None, None] * A[0].detach()).sum(0)).numpy()
nl = cam_l / cam_l.max() if cam_l.max() > 0 else cam_l
npb = cam_p / cam_p.max() if cam_p.max() > 0 else cam_p
print(f"  logit z = {float(z):+.4f}   sigmoid'(z) = {sig_prime:.3e}")
print(f"  mean |alpha| from logit       : {float(a_l.abs().mean()):.3e}")
print(f"  mean |alpha| from probability : {float(a_p.abs().mean()):.3e}")
check("normalised CAMs are identical whichever scalar is differentiated",
      float(np.abs(nl - npb).max()) < 1e-4, f"max diff {float(np.abs(nl-npb).max()):.2e}")
check("probability gradients are ~sigmoid'(z) times smaller (underflow risk)",
      float(a_p.abs().mean()) < float(a_l.abs().mean()) * 1e-3,
      f"ratio {float(a_p.abs().mean())/float(a_l.abs().mean()):.2e}")
report["logit_vs_probability"] = {
    "sigmoid_prime": sig_prime,
    "alpha_abs_mean_logit": float(a_l.abs().mean()),
    "alpha_abs_mean_prob": float(a_p.abs().mean()),
    "normalised_cam_max_diff": float(np.abs(nl - npb).max()),
}

# ------------------------------------------------------------------ 6
print("\n" + "=" * 78)
print("6. DETERMINISM AND CHECKPOINT IDENTITY")
print("=" * 78)
c1, i1 = gradcam(model, load_image(real_p), label=0)
c2, i2 = gradcam(model, load_image(real_p), label=0)
check("Grad-CAM is deterministic across repeated calls",
      all(np.array_equal(c1[n], c2[n]) for n in LAYERS))
check("logit reproduces between calls", i1["logit"] == i2["logit"], f"{i1['logit']:+.6f}")
check("checkpoint is the V2 one (epoch 29)", ck["epoch"] + 1 == 29)
check("model is in eval mode (dropout inactive)", not model.training)

report["all_passed"] = bool(ok)
json.dump(report, open(OUT / "gradcam_audit_v2.json", "w"), indent=2)
print(f"\nsaved -> {OUT/'gradcam_audit_v2.json'}")
print("\n" + ("GRAD-CAM AUDIT PASSED" if ok else "GRAD-CAM AUDIT FAILED"))
sys.exit(0 if ok else 1)
