"""Grad-CAM for the V2 domain classifier.

Selvaraju et al. (2017), https://arxiv.org/abs/1610.02391, equations 1-2:

    alpha_k = (1/Z) * sum_ij  d y / d A^k_ij          (spatially averaged gradients)
    L       = ReLU( sum_k alpha_k A^k )

Two implementation choices need justification, because both were inherited from V1 and
neither is forced by the paper.

TARGET SCORE
------------
The model has ONE logit z, with P(synthetic) = sigmoid(z) and P(real) = sigmoid(-z).
Writing it as a two-class model with logits (z_real, z_synth) = (0, z), the class score
that Grad-CAM differentiates is z for synthetic and -z for real, since only differences
between class logits are defined. So:

    synthetic image ->  y = +z
    real image      ->  y = -z

Each map then shows evidence *for the domain the image actually belongs to*, which is what
makes the two domains comparable. The alternative - always differentiating +z - would show,
for real images, evidence *against* their own class, and the ReLU would remove most of it.

V1 selected the target from the *prediction*. Here it is selected from the *true label*,
which is deterministic and does not silently change meaning when a prediction is wrong.
Predictions are checked against labels and any mismatch is recorded.

WHY THE LOGIT AND NOT THE PROBABILITY
-------------------------------------
d sigmoid(z) / dA = sigmoid'(z) * dz/dA, and sigmoid'(z) is a positive scalar, so it only
rescales every alpha_k by the same factor and the normalised CAM is unchanged. It is also
numerically much safer: this classifier reaches |z| ~ 13, where sigmoid'(z) ~ 2e-6 and the
gradients would be near-denormal. Differentiating the logit avoids that entirely.
"""

import numpy as np
import torch
import torch.nn.functional as F

LAYERS = ("layer2", "layer3", "layer4")


def get_layers(model):
    return {n: getattr(model.backbone, n)[-1] for n in LAYERS}


def gradcam(model, x, label, layers=LAYERS, out_size=224):
    """CAMs for one image at several layers, from a single forward/backward pass.

    x     : (3,H,W) preprocessed tensor
    label : 1 = synthetic (GTA5), 0 = real (Cityscapes) - selects the target score
    Returns (cams, info). cams[name] is the raw post-ReLU CAM at the layer's own
    resolution; info carries the logit and per-layer diagnostics.
    """
    acts, grads, handles = {}, {}, []
    targets = get_layers(model)

    for name in layers:
        layer = targets[name]
        handles.append(layer.register_forward_hook(
            lambda m, i, o, n=name: acts.__setitem__(n, o)))
        handles.append(layer.register_full_backward_hook(
            lambda m, gi, go, n=name: grads.__setitem__(n, go[0].detach())))

    x = x.unsqueeze(0)
    logit = model(x)                       # (1,1)
    z = logit[0, 0]
    score = z if label == 1 else -z        # see module docstring
    model.zero_grad(set_to_none=True)
    score.backward()

    for h in handles:
        h.remove()

    cams, diag = {}, {}
    for name in layers:
        A = acts[name][0].detach()         # (C,h,w)
        G = grads[name][0]                 # (C,h,w)
        alpha = G.mean(dim=(1, 2))         # (C,)  == eq. 1
        cam = F.relu((alpha[:, None, None] * A).sum(0))   # (h,w) == eq. 2
        cams[name] = cam.cpu().numpy()
        diag[name] = {
            "feature_shape": list(A.shape),
            "grad_abs_mean": float(G.abs().mean()),
            "alpha_abs_mean": float(alpha.abs().mean()),
            "cam_max_raw": float(cam.max()),
            "cam_nonzero_frac": float((cam > 0).float().mean()),
        }

    return cams, {"logit": float(z.detach()),
                  "target": "+logit" if label == 1 else "-logit",
                  "layers": diag}


def upsample_norm(cam, out_size=224):
    """Bilinear to out_size, then scale so the maximum is 1.

    Normalisation is per map. It removes the arbitrary scale of alpha_k, which is what
    makes maps comparable between images and between domains, but it also destroys any
    information about absolute attribution magnitude - so magnitude must never be compared
    across normalised maps.
    """
    t = torch.tensor(cam)[None, None]
    up = F.interpolate(t, size=(out_size, out_size), mode="bilinear",
                       align_corners=False)[0, 0].numpy()
    m = up.max()
    return up / m if m > 0 else up


def fuse(cams_up):
    """Equal-weight mean of the already max-normalised per-layer maps, renormalised.

    Note that equal weights in the formula do not mean equal influence: layer4 maps are
    more concentrated, so they dominate the mean. Measured in Phase J.
    """
    stack = np.stack([cams_up[n] for n in LAYERS], 0)
    f = stack.mean(0)
    m = f.max()
    return f / m if m > 0 else f


def cam_stats(cam):
    return {"min": float(cam.min()), "max": float(cam.max()),
            "mean": float(cam.mean()), "std": float(cam.std()),
            "sum": float(cam.sum()),
            "frac_zero": float((cam <= 0).mean())}
