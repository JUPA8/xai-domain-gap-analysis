# Frozen XAI Configuration — Decision Record

**Date:** 2026-08-12. **Status: FROZEN.** All main remaining experiments use this
configuration. Changing it requires a new decision recorded here, not a code edit.

---

## 1. Identity of the frozen pipeline

| Item | Value |
|---|---|
| Checkpoint | `outputs/v2/best_model_v2.pt`, sha256[:16] **`6d2e77d356af4795`**, epoch 29 of 30 |
| Manifest | `outputs/v2/attributions/sample_manifest_v2.json`, sha256[:16] **`4d4da5a71c4c0083`**, seed 42 |
| Sample | 100 Cityscapes + 100 GTA5, fixed, identical in every experiment |
| Preprocessing | `scripts/preprocess_v2.py` — resize short side to 224 (aspect preserved), 224×224 crop (centre for eval), ImageNet normalisation |
| Splits | `splits.json`, 800/100/100 per domain, seed 42 |
| Target convention | +logit for synthetic, −logit for real, from the **true label** (not the prediction) |
| Reference input | zero tensor in normalised space = ImageNet mean colour RGB (123.7, 116.3, 103.5) |
| Environment | Python 3.9.22, torch 2.8.0, torchvision 0.23.0, CPU |

Classifier performance (all recomputed from per-sample CSVs): test accuracy **1.0000**
(200 images), fresh hold-out accuracy **1.0000** (600 images, zero overlap with any split),
generalisation gap **+0.0000**, mean |logit| 13.39.

---

## 2. PRIMARY XAI method — **Grad-CAM**

### The rule was declared before the evidence

Phase G recorded, before any Phase I or Phase J result existed:

> "The PRIMARY choice is deferred to Phase I. The sanity check is necessary but not
> sufficient… **Insertion/deletion is the discriminating evidence.**"

So the criterion is pre-existing. It is applied here, not invented.

### What the sanity check gave (necessary, not sufficient — both passed)

Predeclared criterion: mean |ρ| after full parameter randomization < 0.3 in both domains.

| method | real ρ | synthetic ρ | degenerate maps | verdict |
|---|---|---|---|---|
| **Grad-CAM (layer3)** | **−0.0768** | **−0.0743** | **0** | PASS, large margin, monotone decay |
| ScoreCAM (layer4) | +0.1581 | +0.0324 | **34/100** | PASS, but +0.2395 excluding degenerates — just inside 0.3 — and non-monotone across steps |
| Integrated Gradients | +0.4239 | +0.4337 | 0 | **FAIL → EXCLUDED** |

**IG exclusion reason:** IG retains ρ ≈ +0.42 after every learned parameter is randomized,
so its map is still substantially determined by the input and architecture rather than by
what the model learned. The threshold was **not** moved after the result was seen. This does
not mean IG is a poor method in general, that the implementation is broken (completeness
holds, zero degenerate maps), or that IG visualisations are meaningless — only that IG is
not supported as evidence about *this model's learned behaviour*. It may appear in the
appendix as a documented negative result.

### The discriminating evidence — insertion/deletion

Phase I paired head-to-head, pre-declared class-score metric, N=100 per domain:

| comparison | winner | win rate |
|---|---|---|
| real insertion | Grad-CAM | 95 % |
| real deletion | Grad-CAM | 63 % |
| synthetic deletion | Grad-CAM | 90 % |
| synthetic insertion | ScoreCAM | 97 % |

**Grad-CAM wins 3 of 4.** Phase I stopped at "verdict C, neither dominates" because the
comparison against the random baseline was contradictory — both methods lost to scattered
random on synthetic deletion on 100/100 images.

The contiguous-random control (N=50 synthetic) showed that comparison was **confounded by
spatial dispersion**, not a faithfulness failure: moving the random baseline from scattered
pixels to a spatially matched contiguous region moves its deletion AUC by **+9.05** on 50/50
images, larger than the entire Grad-CAM–ScoreCAM difference (1.63). Against the spatially
matched baseline:

| method | beats matched random (score / probability) |
|---|---|
| **Grad-CAM** | **100 % / 98 %** |
| ScoreCAM | 90 % / 80 % |

With the confound removed, the pre-declared discriminating evidence **does** discriminate,
and it favours Grad-CAM in every one of these comparisons.

### Supporting, result-independent facts (not the reason, but consistent)

- **Grad-CAM as run is the exact method**; ScoreCAM as run uses the top-128 channels —
  100 % at layer2 but **50 % at layer3 and 25 % at layer4**. The secondary method is an
  approximation whose approximation ratio itself differs between layers.
- ScoreCAM produced **34/100 degenerate maps** on randomized models; Grad-CAM produced none.
- Cost: Grad-CAM is one forward+backward pass; ScoreCAM is 128 forward passes per layer per
  image (~5.8 s/image versus ~0.3 s).

### What did **not** decide this

Not the original project plan, not preference, not the DGS magnitude. Grad-CAM layer3 in
fact produces the **smallest** Spatial DGS of the four configurations (0.502 versus up to
1.858) — the frozen configuration is the least impressive number, not the most.

**DECISION: Grad-CAM is PRIMARY.**

---

## 3. PRIMARY layer — **layer3**, with layer4 as the declared sensitivity analysis

Justified on representation grounds and on which configuration actually carries evidence —
**not** on the DGS it produces.

1. **It is the only configuration with both sanity-check and faithfulness evidence.**
   The Adebayo checks were run on Grad-CAM layer3; the Phase I insertion/deletion evaluation
   was run on Grad-CAM layer3. Promoting layer4 would make the primary configuration one
   with no direct faithfulness evidence at all.
2. **Resolution matches the scientific question.** The remaining core task is the semantic
   DGS — which *classes* receive different attribution. layer3 is natively 14×14 (16×16 px
   per cell of the 224 crop); layer4 is 7×7 (32×32 px per cell). Classes such as pole
   (1.1 % of the frame) and traffic light (0.3–0.5 %) cannot be resolved on a 32-px grid.
   Phase G already recorded resolution as a relevant property of the candidates.
3. **layer4's large DGS is partly an artefact of the metric set.** Measured in the Phase J
   audit: the nine spatial metrics are correlated (mean |r| 0.35–0.47; **0.44–0.70** within
   the tl/tr/bl/br/gini block), and at layer4 the mean map level is 0.598 real vs 0.392
   synthetic. Much of the layer4 score is one underlying difference — real-domain layer4
   maps are more diffuse — re-expressed through five correlated metrics and then averaged
   unweighted. Choosing layer4 would mean choosing the configuration where the inherited
   metric set double-counts most.

**Sensitivity, retained and reported:** layer3 vs layer4 is the **largest** sensitivity in
the project (mean |Δ DGS_cohen| **1.068**, ratio up to 3.70×), larger than method (0.228)
and bonnet (0.071). It is reported as a result, not resolved away.

**DECISION: layer3 is PRIMARY; layer4 is the sensitivity analysis.**

---

## 4. Role of ScoreCAM after the decision

ScoreCAM is **retained as a validation / robustness method**, not deleted and not
downgraded in the record. Specifically:

- Its existing Phase G sanity, Phase I insertion/deletion, and Phase J Spatial DGS results
  **remain reported in full**, including where it beats Grad-CAM (synthetic insertion, 97 %).
- It is used for robustness checks on rankings and directions where that is informative.
- It is **not** run as a mandatory duplicate of every remaining computation.
- The moderate per-image agreement between the two methods (Spearman **+0.355** at layer3,
  range −0.361 to +0.732) is itself a reported result: the two methods do not measure the
  same thing per image, yet reach the same qualitative aggregate conclusion.

---

## 5. Evidence frozen into this decision

| Component | Status | Key number |
|---|---|---|
| Classifier | rebuilt, 2 defects fixed and reproduced | test 1.0000, hold-out 1.0000 (600) |
| Preprocessing | option B, 44 regression tests | Cityscapes central 50 % width, GTA5 55 % |
| Sanity checks (Adebayo) | complete, N=100/domain | GC −0.077 / SC +0.158 / IG +0.424 FAIL |
| Insertion/deletion | complete, N=100/domain, 224 steps | GC wins 3 of 4 paired metrics |
| Contiguous-random control | complete, N=50 synthetic | spatial layout worth +9.05 AUC |
| Spatial DGS (Phase J) | complete, 8 conditions | 0.502 (frozen config) … 1.858 |
| Semantic DGS | complete, 12 stable classes | SDGS_cohen 1.023 (enrichment) |
| Bonnet sensitivity | complete | ±1.8 % at layer4, +17 %/−15 % at layer3 |
| Layer sensitivity | complete | mean |Δ| 1.068 — dominant axis |

---

## 6. Known limitations carried forward

1. **Redundant evidence.** Phase A: grayscale, channel-standardised, high-pass and 32×32
   inputs all keep 100 % accuracy; only untruncated blur σ=16 collapses it to 0.5900.
   Attribution shows where the model *did* look, not where it *had* to look.
2. **Deletion AUC is dominated by spatial dispersion**, not attribution quality, on this
   classifier — and all perturbation orderings inject a cue (every ordering drives the score
   below the grey baseline's own score).
3. **The nine spatial metrics are correlated**; the unweighted mean over-counts one
   underlying difference. This is inherited from V1 and is reported, not corrected.
4. **The grey baseline is classified REAL** at exactly ±2.734, so real-domain deletion has
   almost no dynamic range.
5. **Single checkpoint, single seed, single sample** — addressed, as far as it is addressed,
   by the seed robustness experiment.
6. **Maps are per-image max-normalised**: they show where attention falls, not how strong it is.
7. **Cityscapes test-split annotations are withheld**, so 6 cities are absent from the
   semantic analysis.

---

## 7. What is frozen

```
method   = Grad-CAM        (exact, all channels)
layer    = layer3          (14x14 native, upsampled to 224, max-normalised)
target   = +logit synthetic / -logit real, true label
maps     = outputs/v2/attributions/gradcam/cams_224_v2.npz
model    = 6d2e77d356af4795
sample   = 4d4da5a71c4c0083, 100 + 100
```

Secondary, retained for robustness: ScoreCAM layer4 (Phase I/J), Grad-CAM layer4 (Phase J),
ScoreCAM layer3 (Phase J).
