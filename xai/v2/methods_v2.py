"""Integrated Gradients and ScoreCAM for the V2 classifier.

Both are needed for the Phase G keep/remove decision. V1 excluded them after sanity checks
run against the V1 model, whose mean |logit| was 0.538; that verdict cannot be carried over
to a model with mean |logit| 13.39, so both are re-implemented against V2 geometry and
re-tested on the same footing as Grad-CAM.

Target score follows the same rule as Grad-CAM: +logit for synthetic, -logit for real, so
that every method explains the class the image actually belongs to.
"""

import numpy as np
import torch
import torch.nn.functional as F

from .gradcam_v2 import get_layers


def _score(model, x, label):
    z = model(x)[:, 0]
    return z if label == 1 else -z


def integrated_gradients(model, x, label, n_steps=200, baseline=None):
    """Sundararajan et al. (2017). Riemann trapezoid over a straight path.

    Baseline is the all-zero tensor, i.e. the ImageNet mean colour after normalisation,
    which is the natural "no information" input for this preprocessing.
    """
    if baseline is None:
        baseline = torch.zeros_like(x)
    alphas = torch.linspace(0, 1, n_steps, device=x.device)
    total = torch.zeros_like(x)
    for a in alphas:
        xi = (baseline + a * (x - baseline)).unsqueeze(0).requires_grad_(True)
        s = _score(model, xi, label).sum()
        (g,) = torch.autograd.grad(s, xi)
        total += g[0]
    attr = (x - baseline) * total / n_steps
    return attr.detach()


def integrated_gradients_batched(model, x, label, n_steps=200, baseline=None, batch=25):
    """Same computation as integrated_gradients, with the path points evaluated in batches.

    The method is unchanged: identical n_steps, identical alphas, identical baseline,
    identical Riemann sum. Only the number of forward/backward calls differs. Equivalence
    against the reference loop is asserted in scripts/preflight_hpc.py, not assumed.
    """
    if baseline is None:
        baseline = torch.zeros_like(x)
    alphas = torch.linspace(0, 1, n_steps, device=x.device)
    total = torch.zeros_like(x)
    diff = x - baseline
    for i in range(0, n_steps, batch):
        a = alphas[i:i + batch].view(-1, 1, 1, 1)
        xb = (baseline.unsqueeze(0) + a * diff.unsqueeze(0)).requires_grad_(True)
        s = _score(model, xb, label).sum()
        (g,) = torch.autograd.grad(s, xb)
        total += g.sum(0)
    return (diff * total / n_steps).detach()


def ig_saliency(attr):
    """Collapse a signed 3-channel attribution to a non-negative 2-D map, so it is
    comparable with a CAM. Absolute value summed over channels is the usual choice."""
    m = attr.abs().sum(0).cpu().numpy()
    return m / m.max() if m.max() > 0 else m


def scorecam(model, x, label, layer_name="layer4", k=128, batch=32, return_parts=False):
    """Wang et al. (2020). Forward-only: each activation channel is turned into a mask,
    and its weight is the score it produces on its own.

    k selects the strongest channels by activation magnitude, which keeps the cost bounded;
    with k = C it is the full method.
    """
    store = {}
    layer = get_layers(model)[layer_name]
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("A", o))
    with torch.no_grad():
        model(x.unsqueeze(0))
    h.remove()
    A = store["A"][0]                                    # (C,h,w)

    # Channel weight = increase in score over a BASELINE input, not over the full image.
    # Subtracting the full image was a bug: this classifier scores the full image at
    # |z| ~ 13, so every masked version scored lower, ReLU zeroed every weight, and the CAM
    # came out empty for most images. Wang et al. (2020) measure the increase of confidence
    # relative to a reference input; the zero tensor is the ImageNet mean colour here.
    with torch.no_grad():
        base = _score(model, torch.zeros_like(x).unsqueeze(0), label)[0]

    A_all_c = A.shape[0]
    order = torch.argsort(A.amax(dim=(1, 2)), descending=True)[:k]
    A = A[order]
    masks = F.interpolate(A.unsqueeze(0), size=x.shape[1:], mode="bilinear",
                          align_corners=False)[0]
    lo = masks.amin(dim=(1, 2), keepdim=True)
    hi = masks.amax(dim=(1, 2), keepdim=True)
    masks = (masks - lo) / (hi - lo + 1e-8)

    scores = []
    with torch.no_grad():
        for i in range(0, len(masks), batch):
            mb = masks[i:i + batch]
            xb = x.unsqueeze(0) * mb.unsqueeze(1)
            scores.append(_score(model, xb, label))
    w = torch.cat(scores) - base                          # increase over the empty input
    w = F.relu(w)
    cam = F.relu((w[:, None, None] * masks).sum(0)).cpu().numpy()
    cam = cam / cam.max() if cam.max() > 0 else cam
    if return_parts:
        # Additive only: used by the attribution-dataset extractor to store the channel
        # weights, which are the ScoreCAM analogue of Grad-CAM's alpha_k. The returned CAM
        # is the same object the default path returns, so no existing result changes.
        return cam, {"channel_index": order.cpu().numpy(), "weight": w.cpu().numpy(),
                     "baseline_score": float(base), "n_channels_total": int(A_all_c),
                     "k_used": int(len(order))}
    return cam
