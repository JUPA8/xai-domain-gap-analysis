"""Spatially contiguous random pixel ordering - the control baseline for the Phase I
synthetic-deletion anomaly.

WHY THIS EXISTS
    Phase I found that on synthetic images, scattered-pixel random deletion beat BOTH
    Grad-CAM and ScoreCAM on 100/100 images. One possible explanation is a confound rather
    than a faithfulness failure: the random ranking removes pixels spread over the whole
    frame, while a CAM removes one concentrated blob. If the classifier's evidence is
    spatially redundant (Phase A: grayscale / high-pass / 32x32 inputs all keep 100%
    accuracy), a scattered attack degrades every part of the image at once and a localised
    attack does not. That would make the comparison unfair to the CAMs regardless of how
    faithful they are.

    This module supplies a random ordering with the SAME "no knowledge of the model"
    property as the Phase I random baseline, but with the spatial-concentration property of
    a CAM. It is a control, not a new attribution method.

DEFINITION CHOSEN - Eden growth (Eden 1961), i.e. randomised region growing
    1. pick a uniformly random start pixel;
    2. maintain the frontier = unvisited 4-neighbours of the current cluster;
    3. repeatedly pick a UNIFORMLY RANDOM frontier pixel, append it to the order, and push
       its unvisited 4-neighbours onto the frontier;
    4. stop when all H*W pixels have been ordered.

    The k-th prefix of that order is a single 4-connected region for every k. So at every
    step of the deletion curve the removed set is one contiguous blob, exactly the spatial
    property a CAM deletion has and the Phase I random baseline lacks.

WHY THIS DEFINITION AND NOT ANOTHER
    Two other definitions were considered and rejected BEFORE running anything:

    (a) random tile permutation - cut the image into 224 tiles of 224 px and delete whole
        tiles in random order. Each individual STEP is contiguous, but the ACCUMULATED
        removed set is a scattered mosaic of blocks spread over the frame. That controls
        step-level contiguity, which is not what the hypothesis is about; the hypothesis is
        about the accumulated removed set. Rejected as not testing the claim.

    (b) breadth-first growth from a random seed - the frontier is consumed in FIFO order,
        which produces an expanding L1 diamond. The shape is then fixed by construction and
        only its centre is random, so it is a "random centre, deterministic shape" control
        rather than a random one. Rejected as under-randomised.

    Only definition (3) above is run. No variant is tried and then selected on the basis of
    which one produces a convenient answer.

WHAT IS DELIBERATELY UNCHANGED
    Nothing else about the protocol moves. The target, preprocessing, baseline image,
    deletion direction, step count, AUC rule, checkpoint and numerical policy are taken
    unmodified from xai/v2/insertion_deletion_v2.py. This file only produces an ordering,
    which is fed into the same curves() function Phase I used.

Eden, M. (1961). A two-dimensional growth process. Proc. 4th Berkeley Symposium.
"""

import numpy as np

H = W = 224


def contiguous_random_ranking(seed, h=H, w=W):
    """Pixel order whose every prefix is one 4-connected region. Flat row-major indices."""
    n = h * w
    rng = np.random.default_rng(seed)

    order = np.empty(n, dtype=np.int64)
    seen = np.zeros(n, dtype=bool)      # already ordered OR already on the frontier
    frontier = []                       # swap-and-pop list, so removal is O(1)

    start = int(rng.integers(n))
    frontier.append(start)
    seen[start] = True

    for k in range(n):
        j = int(rng.integers(len(frontier)))
        p = frontier[j]
        frontier[j] = frontier[-1]      # swap-and-pop keeps the draw uniform
        frontier.pop()
        order[k] = p

        r, c = divmod(p, w)
        if r > 0:
            q = p - w
            if not seen[q]:
                seen[q] = True; frontier.append(q)
        if r < h - 1:
            q = p + w
            if not seen[q]:
                seen[q] = True; frontier.append(q)
        if c > 0:
            q = p - 1
            if not seen[q]:
                seen[q] = True; frontier.append(q)
        if c < w - 1:
            q = p + 1
            if not seen[q]:
                seen[q] = True; frontier.append(q)

    return order
