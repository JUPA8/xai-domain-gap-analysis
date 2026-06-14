# outputs/figures — Figure Index

Figures are organized by experiment order, matching the phases in experiment_log.md.

---

## 01_gradcam_smoke_test/

**Experiment:** Step B — first Grad-CAM smoke test  
**Script:** `xai/methods/gradcam.py`  
**What it shows:** Single-image Grad-CAM overlays confirming gradient flow. First run used layer4, then layer3 was adopted.

| File | Notes |
|------|-------|
| gradcam_real.png | layer4 overlay, real image (aachen_000000) |
| gradcam_synthetic.png | layer4 overlay, synthetic image (00001.png) |
| gradcam_real_layer3.png | layer3 overlay — final configuration |
| gradcam_synthetic_layer3.png | layer3 overlay — final configuration |

**Important for supervisor:** gradcam_real_layer3.png and gradcam_synthetic_layer3.png show the final layer and confirm the two domains have clearly different spatial patterns even on a single image.

---

## 02_method_comparison/

**Experiment:** Steps C, D, E.1, E.2 — Integrated Gradients and ScoreCAM  
**Scripts:** `xai/methods/integrated_gradients.py`, `xai/methods/scorecam.py`  
**What it shows:** IG and ScoreCAM attribution maps at various configurations. All excluded from DGS — see sanity check results in experiment_log.md.

| File | Notes |
|------|-------|
| ig_real.png | IG (black baseline, N=200) — real image |
| ig_synthetic.png | IG (black baseline, N=200) — synthetic image |
| ig_blur_real.png | IG with blurred baseline — real (result was worse) |
| ig_blur_synthetic.png | IG with blurred baseline — synthetic |
| scorecam_real.png | ScoreCAM (all 512 channels) — real |
| scorecam_synthetic.png | ScoreCAM (all 512 channels) — synthetic |
| scorecam_topk_real.png | ScoreCAM top-128 channels — real |
| scorecam_topk_synthetic.png | ScoreCAM top-128 channels — synthetic |
| scorecam_l3_real.png | ScoreCAM at layer3 — real |
| scorecam_l3_synth.png | ScoreCAM at layer3 — synthetic |

**Important for supervisor:** IG and ScoreCAM fail the Adebayo sanity check on GTA5 images. The .npy files are intermediate numpy arrays saved during method development.

---

## 03_sanity_checks/

**Experiment:** Phase 3.7 — multi-image Adebayo sanity check  
**Script:** `xai/evaluation/multiscale_sanity.py`  
**What it shows:** Spearman ρ vs randomization step, 10 real + 10 synthetic images. Both methods pass (ρ < 0.3 after full randomization).

| File | Notes |
|------|-------|
| sanity_multiscale_curve.png | raw sanity curves with std bands (multiscale vs layer3) |

**Note:** The clean academic version is `10_report_figures/fig_sanity_curve.png`.

---

## 04_insertion_deletion/

**Experiment:** Steps E.3 + re-evaluation — insertion/deletion AUC  
**Script:** `xai/evaluation/insertion_deletion.py`  
**What it shows:** Petsiuk et al. insertion/deletion curves for all tested methods. Grad-CAM layer3 achieves the best insertion AUC (0.629 vs 0.562 random).

| File | Notes |
|------|-------|
| insertion_deletion.png | insertion (left) and deletion (right) curves for all methods |

---

## 05_layer_comparison/

**Experiments:** Meeting Prep + Phase 3.3 + Phase 3.8  
**Scripts:** `xai/evaluation/layer_comparison.py`, `xai/evaluation/layer_agreement.py`, `xai/analysis/fusion_contributions.py`  
**What it shows:** Comparison of layer2/3/4/multiscale Grad-CAM on insertion/deletion, sharpness, and inter-layer agreement. Also shows the layer4 dominance in the fused map.

| File | Notes |
|------|-------|
| layer_comparison_grid.png | 4-layer visual grid (real/synth overlays + raw CAMs) |
| layer_sharpness.png | entropy and Gini per layer, real vs synth |
| fusion_similarity.png | cosine similarity of each layer vs the fused map |

**Important for supervisor:** layer_sharpness.png shows layer3's extreme Gini asymmetry (0.38 real vs 0.84 synth). fusion_similarity.png confirms layer4 dominance (cos ≈ 0.94).

---

## 06_multiscale_gradcam/

**Experiment:** Re-evaluation Phase 1 — multi-scale Grad-CAM implementation  
**Script:** `xai/methods/multiscale_gradcam.py`  
**What it shows:** 4-panel figure (layer2 / layer3 / layer4 / fused) for one real and one synthetic image.

| File | Notes |
|------|-------|
| multiscale_gradcam_real.png | 4-panel: real image |
| multiscale_gradcam_synthetic.png | 4-panel: synthetic image |

---

## 07_pattern_analysis/

**Experiments:** Step E.3 qualitative grid + Phase 3.1 spatial metrics  
**Scripts:** `xai/visualization/gradcam_qualitative.py`, `xai/analysis/pattern_analysis.py`  
**What it shows:** Qualitative heatmap grid, mean Grad-CAM maps (layer3 and multiscale), and bar chart of 9 spatial metrics across 20+20 images.

| File | Notes |
|------|-------|
| gradcam_layer3_grid.png | 4×5 qualitative grid (10 real + 10 synthetic, layer3) |
| mean_gradcam_real.png | mean layer3 Grad-CAM over 20 real images |
| mean_gradcam_synthetic.png | mean layer3 Grad-CAM over 20 synthetic images |
| pattern_real_mean.png | mean layer3 map (used by report_figures.py for fig_mean_gradcam) |
| pattern_synth_mean.png | mean layer3 map — synthetic domain |
| pattern_ms_real_mean.png | mean multiscale Grad-CAM — real (4 cities) |
| pattern_ms_synth_mean.png | mean multiscale Grad-CAM — synthetic |
| pattern_analysis_bars.png | bar chart: 9 spatial metrics, real vs synth, ±1 std |

**Important for supervisor:** gradcam_layer3_grid.png is useful for qualitative discussion. pattern_analysis_bars.png and the mean maps show the main spatial gap finding (Gini concentration difference, quadrant asymmetry for synthetic).

---

## 08_semantic_overlap/

**Experiments:** Phase 3.2 + Phase 3.9 + Phase 4 — semantic mask overlap  
**Scripts:** `xai/analysis/semantic_overlap.py`, `xai/analysis/semantic_overlap_gta5.py`  
**What it shows:** Grad-CAM attention overlaid on Cityscapes and GTA5 semantic masks.

| File | Notes |
|------|-------|
| semantic_overlap_bars.png | per-class attention mass for real Cityscapes (20 images) |
| semantic_overlap_example_1/2/3.png | Cityscapes overlays: Grad-CAM + class mask |
| semantic_overlap_gta5_spatial.png | GTA5 spatial proxy: 4-zone attention distribution |
| semantic_overlap_synth_example_1/2/3/4.png | GTA5 Grad-CAM overlays with zone boundaries |

**Phase 4 update:** GTA5 semantic labels are now available. Full per-class analysis results are in `outputs/results/csv/semantic_overlap_gta5.csv`. The spatial proxy figures remain valid as a summary visualization.

**Note:** The clean academic version of the spatial proxy comparison is `10_report_figures/fig_spatial_attention.png`.

---

## 09_dgs/

**Experiments:** Phase 3.4 + Phase 4 — spatial and semantic DGS  
**Scripts:** `xai/analysis/dgs.py`, `xai/analysis/semantic_dgs.py`, `xai/analysis/robustness_analysis.py`  
**What it shows:** Per-feature Cohen's d bar charts, semantic per-class gap, and robustness curves.

| File | Notes |
|------|-------|
| dgs_cohensd.png | spatial DGS: Cohen's d per metric (prototype) |
| dgs_metric_comparison.png | spatial DGS: grouped bars real vs synth |
| semantic_dgs_per_class.png | semantic DGS: signed attention mass gap per class (Phase 4) |
| robustness_dgs.png | DGS stability at N = 5/10/15/20 images per domain (Phase 4) |

**Note:** The clean academic version of the spatial Cohen's d chart is `10_report_figures/fig_dgs_cohensd.png`.

---

## 10_report_figures/

**Experiment:** Phase 3.9 — final academic figures for LaTeX report  
**Script:** `xai/visualization/report_figures.py`  
**What it shows:** Publication-quality versions of the key results, consistently styled for the LaTeX report.

| File | LaTeX include | Notes |
|------|--------------|-------|
| fig_mean_gradcam_comparison.png | Appendix | real vs synth mean layer3 maps side-by-side |
| fig_sanity_curve.png | Section 4.4 | sanity check curves with ±1 std bands |
| fig_fusion_energy.png | Section 4.5 | per-layer energy fraction in fused map |
| fig_spatial_attention.png | Section 4.6 | spatial zone attention real vs synth |
| fig_dgs_cohensd.png | Section 4.7 | Cohen's d per metric with effect-size shading |

**Important for supervisor:** all five of these go directly into the LaTeX report. Use these for any visual discussion.
