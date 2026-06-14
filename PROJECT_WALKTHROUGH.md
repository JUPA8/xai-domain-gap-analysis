# Project Walkthrough

This document explains the project step by step so I can walk my supervisor through it clearly.

---

## 1. Research Question

The core question is: **can xAI attribution maps tell us where and how much two image domains differ?**

The motivation is domain adaptation for autonomous driving. Models trained on synthetic driving footage (GTA5 game footage) often perform worse on real roads (Cityscapes). The domain gap causes this. Standard metrics for measuring the gap (FID, KID) tell you *how much* the domains differ globally, but not *where* the model finds them different or *which scene regions are most discriminative*.

The idea here is: train a binary classifier to tell real from synthetic, then apply Grad-CAM to ask "what did the model look at to make that decision?" The attribution maps then become a spatially grounded view of the domain gap — instead of a single scalar, you get a heatmap showing which regions drive the real/synthetic distinction.

The **Domain Gap Score (DGS)** is the prototype result: a single scalar built from the spatial statistics of these attribution maps, meant to summarise the magnitude of the gap in a way that's grounded in model decisions.

---

## 2. Data

**Cityscapes** (label 0 = real): dashcam footage from 27 German cities, 1024×2048 resolution. Used the leftImg8bit split. Local path: `leftImg8bit_trainvaltest/leftImg8bit/`.

**GTA5 / Playing for Data** (label 1 = synthetic): ~25,000 frames from the GTA5 video game rendered to look like driving footage. Local path: `images/` (flat folder).

**Splits:** 800 train / 100 val / 100 test per class, random shuffle. Training happened on an HPC cluster; `best_model.pt` is the saved checkpoint.

**Preprocessing (inference):** center crop to 224×224, then ImageNet normalisation (mean/std from `utils/preprocessing.py`). This matches exactly what the model saw during training (`config.json`).

**Important caveat:** the random shuffle means the train/val/test split is not city-based for Cityscapes. This is documented in `experiment_log.md` Step A.

---

## 3. Domain Classifier

Why train a binary classifier? Ben-David et al. (2010) show that a domain gap exists if and only if a classifier can distinguish the domains. If the accuracy is high, the domains are different. At 100% test accuracy here, the model is very confident — the domains are clearly distinguishable.

**Architecture:** ResNet18 pretrained on ImageNet. The original fully connected layer is replaced with:
- Dropout(0.3) → Linear(512, 512) → ReLU → Dropout(0.18) → Linear(512, 1)

The output is a single logit: positive = synthetic, negative = real. Sigmoid converts it to a probability.

**The logit magnitude matters.** A logit of +2 means the model is very confident this is synthetic. A logit of +0.1 means it is barely confident. The xAI analysis treats these differently: high-confidence predictions have sharper Grad-CAM maps.

**Note:** 100% accuracy is the goal for xAI — if the model is wrong, the attribution map shows what it used to make the *wrong* decision, which is noise. Perfect accuracy means the maps always reflect genuine discriminative features.

---

## 4. xAI Methods

### Grad-CAM (Selvaraju et al. 2017)

The primary method. Backpropagates through the *predicted class score* (not always the "synthetic" logit — see Step B in experiment_log.md for the bug fix). The gradient at the target layer tells us which feature channels contributed most to the prediction; weighted by those gradients, the feature maps sum to a single spatial heatmap.

- **Why we tried it:** standard, interpretable, spatial
- **Output:** low-resolution heatmap (7×7 at layer4, 14×14 at layer3) upsampled to 224×224
- **Layer choice:** layer3[-1] (14×14, 256 channels) passes sanity checks with ρ = −0.20 (real) / −0.14 (synth), and achieves the best insertion AUC (0.629)

### Integrated Gradients (Sundararajan et al. 2017)

Accumulates pixel-level gradients along a path from a black baseline to the input image, using 200 trapezoidal integration steps.

- **Why we tried it:** pixel-level resolution, completeness guarantee
- **Output:** native 224×224 attribution map
- **Problem:** fails the Adebayo sanity check on GTA5 images (ρ = 0.47 after full randomisation). GTA5's computer-rendered regular textures (road grids, flat-shaded geometry) produce gradient patterns that reflect the *input structure*, not the model's decisions. Even after randomising all model weights, the attribution maps remain correlated with the original because the texture transitions are so consistent. The method is excluded from DGS computation.

### ScoreCAM (Wang et al. 2020)

Gradient-free: runs 512 forward passes with masked inputs (one mask per channel), uses the model's confidence change as a channel importance weight.

- **Why we tried it:** no gradient required, cross-check for Grad-CAM
- **Output:** 7×7 upsampled to 224×224 (uses layer4 feature maps, 512 channels)
- **Problem:** same failure as IG on GTA5. Spatially consistent channel masks from regular GTA5 textures stay correlated with the input after model randomisation. Top-k selection (k=64, 128) reduced ρ from 0.62 to 0.45 but did not reach the 0.3 threshold. Excluded from DGS.

### Multi-scale Grad-CAM

Single forward/backward pass collects activations and gradients at layer2, layer3, and layer4 simultaneously. Each layer's CAM is upsampled to 224×224 and normalised; the fused map is the average of all three.

- **Why we tried it:** supervisor recommendation — earlier layers add fine-grained spatial detail that deep layers lose
- **Output:** 224×224 fused map
- **Problem (limitation):** the fusion is not balanced. Layer4 contributes 52.9% of the energy for real images and 70.0% for synthetic. Layer3 is very concentrated on GTA5 images (Gini 0.84) so after normalisation its sum is small — it contributes less. The fused map is effectively a layer4 map with a mild contribution from layer2 and layer3 on synthetic images.
- **Status:** passes the Adebayo sanity check (mean ρ = −0.149 real / +0.009 synth over 10+10 images). Used for the spatial DGS prototype (pattern_analysis.py).

---

## 5. Validation

Two validation protocols were used to confirm that the attribution maps are genuinely model-dependent and not just reflecting input texture.

### Adebayo et al. (2018) Sanity Check

Progressively randomise model weights from the output layer inward (classifier → layer4 → layer3 → layer2 → layer1). After each step, compute Spearman ρ between the original attribution map and the current one. If ρ stays high after full randomisation, the map is not model-dependent.

**Pass criterion:** ρ < 0.3 after full randomisation.

| Method | Real ρ (full rand.) | Synth ρ (full rand.) | Result |
|--------|--------------------|-----------------------|--------|
| Grad-CAM layer3 | −0.204 (mean, 10 imgs) | −0.145 (mean, 10 imgs) | **PASS** |
| Multi-scale Grad-CAM | −0.149 (mean, 10 imgs) | +0.009 (mean, 10 imgs) | **PASS** |
| Integrated Gradients | 0.189 | 0.469 | FAIL |
| ScoreCAM top-128 | 0.111 | 0.449 | FAIL |

Negative ρ values (Grad-CAM layer3 on both domains) are strong evidence of model dependence — the map *inverts* after randomisation. The passes are confirmed over 10 images per domain, not just a single image.

### Insertion / Deletion Curves (Petsiuk et al. 2018)

Reveals the most-important pixels one by one from a blurred baseline (insertion) or removes them (deletion). The model's confidence should rise fast during insertion and drop fast during deletion if the saliency map is correct.

Grad-CAM layer3: insertion AUC = 0.629 vs random 0.562 (+0.067). Curves are flat overall, which is expected — this model uses distributed texture statistics, not a single object location. The flat shape is a property of the task, not a method deficiency.

**Why IG and ScoreCAM were excluded:** failing the sanity check means the attribution maps partially reflect the input's spatial structure rather than model decisions. Using them for DGS would contaminate the score with input regularities specific to GTA5 rendering.

---

## 6. Layer Analysis

### Layer2 vs Layer3 vs Layer4

- **Layer2** (28×28, 128ch): captures edges and low-level texture. Insertion AUC 0.588 — the weakest single-layer result. Features here are not domain-discriminative.
- **Layer3** (14×14, 256ch): highest insertion AUC (0.629). Largest ins–del gap (0.059). Passes sanity with ρ = −0.43/−0.11. **Selected as primary method.**
- **Layer4** (7×7, 512ch): lower insertion AUC despite passing sanity. Spatial resolution is too coarse for meaningful region analysis.

Layer3 shows an extreme sharpness difference between domains: Gini coefficient = 0.38 for real images but 0.84 for synthetic images. GTA5 images consistently activate the same narrow spatial region in layer3 — likely a rendering-specific artifact at a consistent location. Real images show much higher variability.

### Multi-scale Fusion and Layer4 Dominance

Layer4 contributes 52.9% of the fused map energy for real images and 70.0% for synthetic images. This is not caused by formula weights (all three layers get 1/3 weight). It is caused by normalisation: layer3 generates very concentrated (small sum) maps for GTA5 images, so after normalisation its energy contribution is small.

Practically: the "multi-scale" fusion is only partially multi-scale for synthetic images. Layer4 dominates. This is a documented limitation in Phase 3.8 of experiment_log.md.

---

## 7. Pattern Analysis

**Script:** `xai/analysis/pattern_analysis.py`  
**Method:** multiscale Grad-CAM, 20 real (5 each from aachen, bochum, cologne, darmstadt) + 20 synthetic (GTA5)  
**9 spatial metrics:** top-left / top-right / bottom-left / bottom-right quadrant attention, centre/border ratio, horizontal entropy, vertical entropy, Gini coefficient, edge attention score

Key findings:
- **Gini coefficient** is the most discriminative metric (Cohen's d = 1.42): synthetic Grad-CAM maps are significantly more *concentrated* than real ones (0.41 vs 0.29)
- **Bottom-half quadrants** (BR, BL) have Cohen d > 0.9: real images receive much more attention in the lower frame (road, near objects), synthetic less so
- **Top-left quadrant** shows almost no domain difference (d = 0.028) in the multiscale map — this contradicts the single-layer layer3 result, which showed strong TL concentration for synthetic. The discrepancy is because layer2's edge-detection response spreads activation across the full image, diluting the TL corner bias seen in layer3 alone
- **Horizontal entropy** (d = 0.796): real attribution maps are more uniformly spread across columns, synthetic maps are more concentrated

One important interpretation: the strong corner-region activation in layer3 for synthetic images is likely GTA5-specific rendering artifacts (vignetting, lighting gradients at corners), not a semantic domain gap. The xAI pipeline detects this but it is not semantically meaningful.

---

## 8. Semantic and Spatial Analysis

### Cityscapes Semantic Overlap (real domain)

**Script:** `xai/analysis/semantic_overlap.py`  
Uses ground-truth Cityscapes gtFine labelId masks, 20 real images from 4 cities.

Per-class attention findings:
- **Road** occupies 53.9% of the attention mass (large area), but its per-pixel attention (0.246) is *below* average — the model does not preferentially attend to road surface
- **Pole** has the highest per-pixel attention (0.416), despite very small area (2.0% mass) — vertical structure and object boundaries are more discriminative than uniform surfaces
- **Building and car** also above average per-pixel attention

This suggests the model uses texture boundaries and structured vertical objects more than large flat regions.

### GTA5 Spatial Proxy (synthetic domain)

**Script:** `xai/analysis/semantic_overlap_gta5.py`  
GTA5 ground-truth label files are now available (`labels/`, 2500 PNGs, 1914×1052). The full per-class analysis has been run for 20 GTA5 images. The 4-zone spatial proxy is kept as a summary visualization.

**Spatial proxy results (used for overview figure):**

| Zone | Real attention mass | Synth attention mass |
|------|-------------------|---------------------|
| sky zone | 29.5% | 49.0% |
| midground | 22.4% | 21.4% |
| near road | 19.6% | 11.8% |
| bottom | 28.5% | 17.9% |

**Semantic DGS results (per-class, 20+20 images, 8 stable classes):**

See `outputs/results/csv/semantic_dgs_per_class.csv` and `outputs/figures/09_dgs/semantic_dgs_per_class.png`.
SDGS_cohen = 0.630. Terrain (d = 1.50) and vegetation (d = 0.89) show the largest class-level gaps.

**Note on center crop and sky:** sky appears in only 5 of 20 GTA5 center crops despite the spatial proxy showing 49% attention in the "sky zone". The 224×224 center crop of a 1914×1052 image (rows 414–638) misses the actual sky at the top of the full image. The spatial proxy's "sky zone" refers to the top rows of the center crop, not the semantic sky class.

---

## 9. DGS Prototype

**DGS = Domain Gap Score**

The DGS is a scalar that summarises how different the attribution map distributions are between the real and synthetic domains.

**Why Cohen's d?** Cohen's d measures the gap between two distributions in units of their pooled standard deviation — it is scale-free (not affected by the different ranges of each spatial metric) and has standard conventions for interpreting size (small = 0.2–0.5, medium = 0.5–0.8, large > 0.8).

**DGS_cohen = 0.7776** (from `xai/analysis/dgs_final.py`):

This is the mean Cohen's d across all 9 spatial metrics from the multiscale Grad-CAM analysis. The 9 per-feature values range from 0.028 (top-left quadrant, negligible) to 1.424 (Gini coefficient, very large). The mean across all metrics lands at 0.78, which is medium-to-large by Cohen's conventions — just below the large threshold of 0.8.

Three DGS formulations were compared:
- **DGS_raw** = 0.1017 — mean absolute gap (not scale-normalised; units differ per metric)
- **DGS_cohen** = 0.7776 — **selected as primary** (scale-free, interpretable)
- **DGS_snr** = 0.4023 — signal-to-noise weighted (corrected from the dgs.py prototype value)

**Why this is still a prototype:**
1. Uses only spatial statistics (9 metrics). The semantic DGS (SDGS_cohen = 0.630) is now also computed — see `xai/analysis/semantic_dgs.py`.
2. 20 images per domain is a small sample. Robustness analysis shows spatial DGS std ≈ 0.15 at N=10.
3. Neither DGS score has been validated against an external reference (FID, KID, or domain adaptation benchmarks).
4. The multiscale fusion has the layer4-dominance limitation described above.

---

## 10. Current Project Status

### Completed

- ResNet18 binary classifier trained on HPC (100% test accuracy)
- Grad-CAM (layer3) confirmed as primary xAI method via sanity check and insertion/deletion
- Multi-scale Grad-CAM implemented and validated (sanity check: PASS, both domains)
- IG and ScoreCAM tested and excluded (documented with root cause)
- Pattern analysis: 9 spatial metrics over 20+20 images, Cohen's d per metric
- Semantic overlap: per-class attention for real Cityscapes (20 images, 4 cities)
- GTA5 semantic labels obtained and validated (2500 files); full per-class GTA5 analysis run
- Spatial DGS prototype: DGS_cohen = 0.7776 (9 spatial metrics, 20+20 images)
- Semantic DGS prototype: SDGS_cohen = 0.630 (8 stable classes, 20+20 images)
- Robustness analysis: DGS stability tested at N = 5, 10, 15, 20 images per domain
- LaTeX report corrected: DGS_snr fixed (0.121 → 0.402), conclusion updated, Table 2 caption clarified

### Remaining limitations

- 20 images per domain is a prototype sample; 50–100 images would give stable per-class estimates
- Robustness analysis shows spatial DGS has std ≈ 0.15 at N=10 and std ≈ 0.26 at N=5
- Neither DGS score validated against FID/KID or domain adaptation benchmarks (future work)
- Cross-dataset generalization (SYNTHIA) not yet tested (future work)

### What to tell the supervisor

The project now has a complete end-to-end pipeline: classifier → attribution → validation → spatial and semantic analysis → two prototype DGS scores. The primary attribution method — Grad-CAM at layer3 — is validated via the Adebayo sanity check (PASS on both domains, 10+10 images) and insertion/deletion AUC (0.629, best among tested methods).

Two domain gap scores are now available:
- **Spatial DGS_cohen = 0.778** — based on 9 spatial statistics of multiscale Grad-CAM maps. The biggest spatial driver is Gini concentration (d = 1.42): GTA5 attribution maps are significantly more concentrated than real.
- **Semantic SDGS_cohen = 0.630** — based on per-class Grad-CAM attention mass fractions. Terrain (d = 1.50) and vegetation (d = 0.89) show the largest differences; real images attend more to building/vegetation/terrain/car, while GTA5 images send more attention mass to road.

Both scores are clearly labelled as prototypes based on 20 images per domain. The robustness analysis shows the spatial DGS stabilises at N ≈ 10–15; expanding the sample is the recommended next step.

---

## 11. Folder Guide

```
xai/
  methods/          gradcam.py, multiscale_gradcam.py, integrated_gradients.py, scorecam.py
  evaluation/       sanity_checks.py, multiscale_sanity.py, insertion_deletion.py,
                    layer_comparison.py, layer_agreement.py
  analysis/         pattern_analysis.py, semantic_overlap.py, semantic_overlap_gta5.py,
                    fusion_contributions.py, dgs.py, dgs_final.py,
                    semantic_dgs.py, robustness_analysis.py
  visualization/    gradcam_qualitative.py, report_figures.py, generate_tables.py

outputs/
  figures/
    01_gradcam_smoke_test/  first overlays confirming gradient flow
    02_method_comparison/   IG and ScoreCAM (excluded)
    03_sanity_checks/       Adebayo sanity check curves
    04_insertion_deletion/  Petsiuk insertion/deletion curves
    05_layer_comparison/    layer2/3/4/multiscale comparison
    06_multiscale_gradcam/  multiscale 4-panel figures
    07_pattern_analysis/    spatial metrics and mean maps
    08_semantic_overlap/    semantic class attention and GTA5 proxy
    09_dgs/                 DGS prototype figures
    10_report_figures/      final figures for LaTeX (fig_*.png)
  results/
    csv/    per-image data tables (pattern_analysis.csv, layer_comparison.csv, ...)
    json/   summary statistics (dgs_final.json, sanity verdicts, spatial overlap)
    tables/ LaTeX table fragments for the report

doc/
  main_context.tex  LaTeX report (compiled to main_context.pdf)
  bibba.bib         bibliography

utils/
  preprocessing.py  load_image(), normalization constants — used by every xAI script

scripts/     training pipeline (HPC); model.py, train.py, trainer.py, etc.
best_model.pt  trained checkpoint (not in git — too large)
config.json    training configuration (HPC run)
experiment_log.md  full research log — all decisions and results recorded
```

All xAI scripts are run from the project root with:
```bash
KMP_DUPLICATE_LIB_OK=TRUE /opt/anaconda3/envs/ki/bin/python xai/...
```
The `KMP_DUPLICATE_LIB_OK=TRUE` prefix is needed on macOS to avoid an OpenMP conflict between PyTorch and the system library.
