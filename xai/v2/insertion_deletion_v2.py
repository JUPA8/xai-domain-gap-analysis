"""Insertion and deletion curves (Petsiuk et al. 2018, RISE) for the V2 classifier.

PROTOCOL - fixed here, before any comparative result is produced.

TARGET SCORE
    The model emits one logit z with P(synthetic) = sigmoid(z). The class score is
    sign-corrected by the TRUE label, exactly as in the Grad-CAM target (Phase E):

        s(x) = +z(x)  for synthetic images
        s(x) = -z(x)  for real images

    so every curve measures evidence for the domain the image actually belongs to.
    Two quantities are recorded at every step and both are stored:

      probability  sigmoid(s)  - the standard RISE quantity, comparable with the
                                 literature. PRIMARY.
      class score  s            - the raw sign-corrected logit. PRE-DECLARED SECONDARY,
                                 recorded because this classifier is saturated
                                 (mean |z| = 13.39, so sigmoid(s) sits at ~1.0 until the
                                 evidence is nearly destroyed). Storing it now means the
                                 saturation can be diagnosed without any post-hoc change
                                 of metric.

    Both are reported whatever the outcome. Neither is selected after seeing results.

BASELINE
    The all-zero tensor in NORMALISED space. Because the preprocessing subtracts the
    ImageNet mean and divides by the ImageNet std, zero in normalised space is exactly the
    ImageNet mean colour in image space: RGB (123.7, 116.3, 103.5) - a flat mid-grey.
    It is NOT black; black would be (-2.118, -2.036, -1.804) in normalised space and would
    inject a strong artificial edge and an out-of-distribution intensity.

    This is the same baseline already used by Integrated Gradients and by the ego-vehicle
    occlusion probe, so the project uses one reference input throughout.

    V1 used a Gaussian blur (sigma=10) instead. A blurred baseline is not a null input for
    this model: the Phase A ablations measured 99.5% accuracy at sigma=8 and only fell to
    59% at sigma=16, so mild blur leaves the domain evidence largely intact.

RANKING
    Most important pixel first, for BOTH curves.
      deletion  starts from the original image, progressively replaced by the baseline
      insertion starts from the baseline,      progressively replaced by the original
    Ties are broken by a seeded random permutation applied before a stable sort, so tied
    saliency values do not resolve into raster order (which would bias towards the top-left
    of the image). Deterministic given the seed.

STEPS
    224 steps of exactly 224 pixels = 50176 = 224*224, so every pixel is perturbed exactly
    once and no remainder is left. V1 used 100 steps of 501 pixels and left 76 pixels
    (0.15%) never perturbed.

AUC
    numpy.trapezoid over the stored curve against the perturbed fraction in [0, 1].
    Computed from the saved numerical curve, never from a figure.

DIRECTION - fixed before the comparison
    insertion AUC: HIGHER is better  (revealing important pixels should restore the score)
    deletion  AUC: LOWER  is better  (removing important pixels should destroy the score)
    The two are reported SEPARATELY. No combined score is defined, because there is no
    principled weighting between them; inventing one after seeing the numbers would be
    post-hoc. A method is only clearly better if it wins on both, and that will be stated
    as such.
"""

import numpy as np
import torch

N_STEPS = 224
PIXELS = 224 * 224
assert PIXELS % N_STEPS == 0, "steps must divide the pixel count exactly"
PER_STEP = PIXELS // N_STEPS


def baseline_like(x):
    """The reference input: zeros in normalised space = ImageNet mean colour."""
    return torch.zeros_like(x)


def rank_pixels(saliency, seed):
    """Indices of pixels, most important first, with reproducible random tie-breaking."""
    flat = np.asarray(saliency, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(flat.size)
    order = shuffled[np.argsort(-flat[shuffled], kind="stable")]
    return order


def random_ranking(seed):
    return np.random.default_rng(seed).permutation(PIXELS)


@torch.no_grad()
def curves(model, x, label, order, batch=64):
    """Insertion and deletion curves for one image and one pixel ordering.

    Returns fraction, and for each curve the probability and the raw class score.
    Length is N_STEPS + 1: fraction 0 (untouched start) through fraction 1 (fully
    perturbed), so the endpoints can be checked against the declared start/end states.
    """
    dev = x.device
    base = baseline_like(x)
    H, W = x.shape[1], x.shape[2]
    rows = torch.as_tensor(order // W, device=dev)
    cols = torch.as_tensor(order % W, device=dev)

    x_ins = base.clone()      # insertion starts at the baseline
    x_del = x.clone()         # deletion starts at the original image
    ins_states, del_states = [x_ins.clone()], [x_del.clone()]
    for i in range(N_STEPS):
        sl = slice(i * PER_STEP, (i + 1) * PER_STEP)
        r, c = rows[sl], cols[sl]
        x_ins[:, r, c] = x[:, r, c]
        x_del[:, r, c] = base[:, r, c]
        ins_states.append(x_ins.clone())
        del_states.append(x_del.clone())

    def score(states):
        probs, raws = [], []
        for i in range(0, len(states), batch):
            z = model(torch.stack(states[i:i + batch]))[:, 0]
            s = z if label == 1 else -z
            raws.append(s.cpu().numpy())
            probs.append(torch.sigmoid(s).cpu().numpy())
        return np.concatenate(probs), np.concatenate(raws)

    ins_p, ins_s = score(ins_states)
    del_p, del_s = score(del_states)
    frac = np.arange(N_STEPS + 1) / N_STEPS
    return {"fraction": frac,
            "insertion_prob": ins_p, "insertion_score": ins_s,
            "deletion_prob": del_p, "deletion_score": del_s}


def auc(y, frac):
    return float(np.trapezoid(np.asarray(y, dtype=np.float64), np.asarray(frac)))
