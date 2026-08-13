# Measuring the Real–Synthetic Domain Gap with Explainable AI

Student research project, MSc Computer Science, University of Applied Sciences Osnabrück.
Supervisor: Paul Wachter.

**Research question.** Can explainable AI be used to compute a semantically meaningful
domain gap score between real and synthetic image datasets?

## Context

Models trained on synthetic driving data usually perform worse on real footage. This is the
*domain gap*. It is normally quantified with a distribution distance such as FID, or with the
accuracy of a classifier trained to tell the two datasets apart, which Ben-David et al. (2010)
relate to the H-divergence. Both approaches answer *how far apart* the datasets are and
neither answers *what differs*. A high FID may come from colour grading, from texture, or from
a rendering artefact, and the number itself cannot distinguish these.

This project takes the domain classifier as a starting point and applies attribution methods
to it. If the classifier can separate the two datasets perfectly, then the image evidence it
uses is a description of the gap. Projecting that evidence onto semantic classes turns an
opaque scalar into a statement about which parts of a scene the two datasets differ in.

## Data

- **Cityscapes** — 5000 annotated real driving images, 2048×1024, with `gtFine` label masks.
- **GTA5** — 2500 game-rendered frames with pixel-level labels. The GTA5 label PNGs use the
  same label IDs as Cityscapes, which makes a direct per-class comparison possible.

Both are cropped identically: the short side is resized to 224 with the aspect ratio kept,
then a 224×224 crop is taken (centred at evaluation time). The classifier is trained on
800/100/100 balanced images per domain; all attribution work uses a fixed sample of 100 real
and 100 synthetic images, recorded in a manifest with a hash.

## Domain classifier

A ResNet18 pretrained on ImageNet with a two-layer head producing a single logit, positive
for synthetic. It reaches 1.0000 accuracy on the test split and on a fresh hold-out of 600
images that appears in no split. The separation is not subtle: six global colour statistics
alone already give 97.5 % accuracy.

Perfect accuracy is convenient for attribution — the model is confident everywhere — but it
also means the H-divergence proxy is saturated and uninformative, which is part of the
motivation for this work.

## Attribution methodology

Three methods were implemented and put through the cascading parameter-randomisation test of
Adebayo et al. (2018), with the acceptance criterion (|ρ| < 0.3 after full randomisation)
fixed in code before the results were seen.

| method | ρ real | ρ synthetic | outcome |
|---|---|---|---|
| Grad-CAM (layer3) | −0.077 | −0.074 | passes with a large margin, no degenerate maps |
| ScoreCAM (layer4) | +0.158 | +0.032 | passes, but 34/100 maps degenerate at the final stage |
| Integrated Gradients | +0.424 | +0.434 | **fails — excluded from all downstream analysis** |

Passing this test shows a map depends on what the model learned; it does not show the map is
faithful to the decision. Faithfulness was measured with insertion/deletion curves
(Petsiuk et al. 2018) over 100 images per domain. That comparison initially produced a
contradictory result — both CAM methods lost to a random pixel ordering on synthetic
deletion — which turned out to be a confound: a scattered random ordering removes pixels
across the whole frame while a CAM removes one region. Against a spatially matched random
baseline (a growing connected region), Grad-CAM wins on 100 % of images and ScoreCAM on 90 %.

**Primary configuration: Grad-CAM at layer3.** The choice follows a rule fixed before the
results existed (insertion/deletion is the deciding evidence) and is the only configuration
with both sanity-check and faithfulness evidence. Its 14×14 native resolution also matters:
layer4 is 7×7, i.e. 32 pixels per cell, which cannot resolve classes such as poles. Notably
this configuration produces the *smallest* spatial score of the four that were computed.
ScoreCAM is kept as a validation method and its results are reported in full.

## Domain gap scores

Two scores are computed from the attribution maps, both following the definitions already
used in the project rather than new ones.

**Spatial DGS.** Nine per-image statistics of the attribution map (four quadrant means, a
centre/border ratio, row and column entropies, a Gini concentration and an edge-attention
ratio). For each statistic, Cohen's *d* between the real and synthetic groups; the score is
the mean of the nine effect sizes.

**Semantic DGS.** For each semantic class, four quantities per image: the class pixel share,
the share of total attribution mass on the class, the mean attribution over class pixels, and
the *enrichment* — the class's mean attribution divided by the whole-image mean. Enrichment is
the primary quantity because it removes both the class-area confound and the overall
concentration difference between domains. A class is reported only if it appears in at least
25 of the 100 images in both domains.

The Cityscapes ego vehicle (the car bonnet visible in every frame) is treated explicitly:
the spatial score is computed with and without it, and it appears as its own class in the
semantic analysis.

## Main finding

The semantic decomposition works and is reproducible; the scalar is not.

Real images receive more attribution per pixel on traffic lights (*d* = 2.73), vegetation
(1.66) and poles (1.52); synthetic images receive more on road and sky. The clearest single
result is `pole`: it occupies effectively the same fraction of the frame in both datasets
(area effect *d* = 0.07) yet differs strongly in attention density (*d* = 1.52), so the
difference cannot be an artefact of class size. Across classes the area and density effects
are essentially uncorrelated (r = −0.18).

The ego vehicle behaves the other way round — a large area difference (*d* = 2.30) with
almost no density difference (*d* = 0.39) — which is evidence that the measured gap is not an
artefact of the camera rig.

Four independently trained models agree on the semantic picture: 11 of 12 class directions
are identical and all four give the same top three classes. The scalar spatial score, by
contrast, ranges from 0.284 to 0.770 across those same four models, and by a factor of up to
3.7 between attribution layers. The defensible claim is therefore about the decomposition,
not about a universal number.

FID (90.9 at n = 2500) and MMD (p < 0.001) confirm the datasets differ but localise nothing,
and the H-divergence proxy is saturated at its maximum of 1.0.

## Limitations

- Attribution is not causal evidence. Ablations show the classifier's evidence is redundant —
  grayscale, high-pass and 32×32 inputs all keep 100 % accuracy — so the maps show where the
  model looked, not what it needed.
- The scalar spatial score depends on the training seed (CV 38 %) and on the attribution layer
  (up to 3.7×). It must not be quoted as a dataset distance.
- Only the Cityscapes–GTA5 pair was studied. No second synthetic dataset was evaluated.
- The train/val/test split is image-level rather than by scene or sequence, as had been
  planned. 44 of 100 test real images share a recording sequence with training. The effect was
  measured and is immaterial (accuracy 1.0000 on both the affected and unaffected subsets),
  but the design limitation stands.
- Eight semantic classes had too little support in one domain to be interpreted.
- Grad-CAM and ScoreCAM agree only moderately per image (Spearman ≈ 0.36), and the class
  ranking is only partly stable across attribution configurations.

## Repository structure

```
scripts/            active pipeline: training, attribution, DGS, baselines, audits, figures
xai/v2/             attribution and scoring modules used by the final analysis
outputs/v2/         all final numerical results, organised by experiment
outputs/figures/    final figures, one directory per experiment (v2_*)
docs/               project documentation (FINAL_RESULTS_INDEX.md - every claim traced
                    to its artefact)
doc/                the LaTeX report and its bibliography
                    (a local archive/ directory holds the superseded first
                    implementation; it is retained by the author, not published)
splits.json         train/val/test split used by the classifier
images/ labels/     GTA5 frames and label masks
leftImg8bit_trainvaltest/ gtFine_trainvaltest/   Cityscapes images and label masks
```

The two similar directory names are deliberate and distinct: **`doc/`** holds the LaTeX report
(`main_context.tex`, `bibba.bib` and the compiled PDF), while **`docs/`** holds project
documentation about the results rather than the report itself.

`utils/preprocessing.py` and `scripts/historical_v1_reproduction.py` are first-implementation
code kept on purpose: the first is the reference used by a test that proves no current module
inherits the old crop geometry, the second reproduces the original defects and is the evidence
behind `CLASSIFIER_AUDIT.md`.

## Reproducing the main results

The environment is Python 3.9 with PyTorch 2.8 and torchvision 0.23. `KMP_DUPLICATE_LIB_OK=TRUE`
is needed on macOS because two OpenMP runtimes are linked.

```bash
KMP_DUPLICATE_LIB_OK=TRUE python scripts/train_v2.py
```

```bash
KMP_DUPLICATE_LIB_OK=TRUE python scripts/extract_gradcam_v2.py
```

```bash
KMP_DUPLICATE_LIB_OK=TRUE python scripts/run_spatial_dgs_v2.py
```

```bash
KMP_DUPLICATE_LIB_OK=TRUE python scripts/run_semantic_dgs_v2.py
```

```bash
KMP_DUPLICATE_LIB_OK=TRUE python scripts/final_project_audit.py
```

The last command checks that every result artefact is present, that every figure has its
numbers saved alongside it, and that the checkpoint and manifest hashes agree across all
experiments. The insertion/deletion run (`run_insertion_deletion_v2.py`) takes about an hour
on CPU; everything else is minutes.

## Where to look

- `docs/FINAL_RESULTS_INDEX.md` — each scientific claim with its script, artefact and figure.
- `XAI_CONFIGURATION_DECISION.md` — why Grad-CAM layer3 is the primary configuration.
- `outputs/results/RESULT_PROVENANCE.md` — one row per reported number, with its source file.
- `CLASSIFIER_AUDIT.md` — the defects found in the first implementation and how they were
  corrected. A fuller development and audit log is kept with the author and is available on
  request; it records process rather than results, and every result it refers to is published
  here.
- `AI_DOCUMENTATION.md` — documentation of generative AI use, in the format required by the
  faculty guide.
- The first implementation and its results were superseded by the rebuild described in
  `CLASSIFIER_AUDIT.md`. They are retained by the author in a local archive together with a
  manifest recording what each file was replaced by, and are available on request. Nothing in
  that archive is used for any result reported here.
