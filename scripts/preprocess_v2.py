# Preprocessing for the corrected (v2) pipeline.
#
# Single source of truth: training, evaluation, xAI inference and semantic label
# masks all go through this file, so the geometry can never drift apart again.
# In the v1 run it did drift — train used a 224 random crop, val/test a 512 centre
# crop — and that is the defect this module exists to prevent (see CLASSIFIER_AUDIT.md, DEF-1).
#
# Geometry (option B): resize the short side to 224 keeping the aspect ratio, then
# take a 224x224 crop. This keeps the full vertical extent of the scene (sky to hood)
# instead of a texture patch from the middle of the image, which is what the semantic
# part of the analysis needs.
#   Cityscapes 2048x1024 -> 448x224, crop covers the central 50% of the width
#   GTA5       1914x1052 -> 407x224, crop covers the central 55% of the width

import random

import torch
import torchvision.transforms.functional as TF
from PIL import Image

CROP = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def resized_size(w, h, short=CROP):
    # Same rule as torchvision's resize with a single int: scale the short side.
    if w <= h:
        return short, int(short * h / w)
    return int(short * w / h), short


def crop_left(new_w, train=False, rng=None):
    # Deterministic centre crop everywhere except training, where the horizontal
    # offset is random. Vertical extent is always the full resized height.
    if train and new_w > CROP:
        return (rng or random).randint(0, new_w - CROP)
    return int(round((new_w - CROP) / 2.0))


def load_image(path, train=False, rng=None):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    nw, nh = resized_size(w, h)
    img = TF.resize(img, [nh, nw])
    left = crop_left(nw, train, rng)
    img = img.crop((left, 0, left + CROP, CROP))

    if train:
        r = rng or random
        if r.random() < 0.5:
            img = TF.hflip(img)
        # Mild colour jitter so the model cannot separate the domains on a global
        # colour statistic alone. Measured on 100 images per domain: the raw crops
        # already differ by +1.49 pp in saturated-white area (real 1.62%, synth 0.13%),
        # which is a shortcut the classifier could take. This jitter shrinks that gap
        # to +0.39 pp. Range is +/-10% rather than +/-20% because at +/-20% the
        # contrast adjustment clipped darks to pure black on GTA5 only (worst 1.05%);
        # at +/-10% that is 0% in both domains.
        if r.random() < 0.5:
            img = TF.adjust_brightness(img, r.uniform(0.9, 1.1))
        if r.random() < 0.5:
            img = TF.adjust_contrast(img, r.uniform(0.9, 1.1))
        if r.random() < 0.5:
            img = TF.adjust_saturation(img, r.uniform(0.9, 1.1))
        # Light blur discourages leaning on residual high-frequency render noise.
        if r.random() < 0.3:
            img = TF.gaussian_blur(img, 3)

    return TF.normalize(TF.to_tensor(img), list(MEAN), list(STD))


def load_mask(path):
    # Label IDs must survive resizing unchanged, so nearest neighbour only.
    # Geometry is identical to load_image(train=False) so masks stay pixel-aligned
    # with the attribution maps.
    m = Image.open(path)
    w, h = m.size
    nw, nh = resized_size(w, h)
    m = m.resize((nw, nh), Image.NEAREST)
    left = crop_left(nw)
    return m.crop((left, 0, left + CROP, CROP))


def denormalize(t):
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1)
