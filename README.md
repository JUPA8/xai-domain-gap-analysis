# xAI Domain Gap Score — Cityscapes vs GTA5

Student Research Project 1, Summer Semester 2026  
University of Applied Sciences Osnabrück  
Supervisor: Paul Wachter

---

## Research question

Can explainable AI attribution maps be used to compute a semantically meaningful domain gap score between real and synthetic image datasets?

## Project idea

A binary ResNet18 classifier is trained to distinguish Cityscapes (real) from GTA5 (synthetic) driving images. The classifier reaches 100% test accuracy, confirming the domains are clearly separable. Grad-CAM is then applied to ask: which image regions made the model confident? The attribution maps become a spatial view of the domain gap. Two prototype scores are computed:

- **Spatial DGS** — how differently are the attribution maps distributed spatially?
- **Semantic DGS** — which semantic classes receive different amounts of model attention between domains?

---

## Current status

Phase 4 complete. Two prototype DGS scores computed on 20 images per domain.

| Score | Value | Notes |
|---|---|---|
| Spatial DGS\_cohen | 0.7776 | mean Cohen's d, 9 spatial metrics, multiscale Grad-CAM |
| Spatial DGS\_snr | 0.4023 | SNR-weighted formulation |
| Semantic SDGS\_cohen | 0.630 | mean \|Cohen's d\| on attention mass fractions, 8 stable classes |

Key finding: Grad-CAM layer3 is the only tested method that passes the Adebayo et al. (2018) sanity check on GTA5 images. Integrated Gradients and ScoreCAM fail because GTA5's regular computer-rendered textures produce attribution maps that reflect input structure rather than model decisions.

The largest semantic gap classes: terrain (d = 1.50), vegetation (d = 0.89), building (d = 0.74). Road receives more attention mass in GTA5 (+13 pp). Both scores are prototypes — see limitations below.

---

## Folder structure

```
scripts/               training pipeline (HPC)
  config.py            dataclass config
  dataset.py           dataset loading and splits
  model.py             DomainDiscriminator (ResNet/ConvNeXt) and ViTDiscriminator
  train.py             main training entry point
  trainer.py           training loop with early stopping
  evaluate.py          test set evaluation

xai/
  methods/
    gradcam.py                 Grad-CAM — primary method (layer3)
    multiscale_gradcam.py      fused Grad-CAM from layer2 + layer3 + layer4
    integrated_gradients.py    IG (excluded after sanity check failure on GTA5)
    scorecam.py                ScoreCAM (excluded after sanity check failure on GTA5)
  evaluation/
    sanity_checks.py           Adebayo et al. cascading randomization test
    multiscale_sanity.py       sanity check over 10+10 images for multiscale
    insertion_deletion.py      Petsiuk et al. insertion/deletion curves
    layer_comparison.py        layer2/3/4/multiscale insertion-deletion comparison
    layer_agreement.py         pairwise cosine/Spearman agreement, sharpness, stability
  analysis/
    pattern_analysis.py        9 spatial metrics on multiscale Grad-CAM, 20+20 images
    semantic_overlap.py        Grad-CAM vs Cityscapes gtFine label masks (20 real images)
    semantic_overlap_gta5.py   Grad-CAM vs GTA5 label masks (20 synthetic images)
    fusion_contributions.py    per-layer energy contribution to fused map
    dgs.py                     spatial DGS prototype (from pattern_analysis.csv)
    dgs_final.py               final spatial DGS formulation comparison
    semantic_dgs.py            per-class semantic DGS (real vs synthetic attention mass)
    robustness_analysis.py     DGS stability at N = 5/10/15/20 images per domain
  visualization/
    gradcam_qualitative.py     qualitative grid and mean attribution maps
    report_figures.py          academic-quality figures for the LaTeX report
    generate_tables.py         LaTeX table fragments from CSVs/JSONs

utils/
  preprocessing.py    load_image(), normalization constants

outputs/
  figures/
    01_gradcam_smoke_test/   first Grad-CAM overlays confirming gradient flow
    02_method_comparison/    IG and ScoreCAM figures (excluded from DGS)
    03_sanity_checks/        Adebayo sanity check curves
    04_insertion_deletion/   Petsiuk insertion/deletion curves
    05_layer_comparison/     layer comparison figures and sharpness
    06_multiscale_gradcam/   multiscale 4-panel figures
    07_pattern_analysis/     spatial metrics and mean Grad-CAM maps
    08_semantic_overlap/     per-class attention overlays and spatial proxy
    09_dgs/                  DGS figures: Cohen's d, semantic gap, robustness
    10_report_figures/       final figures used in the LaTeX report (fig_*.png)
  results/
    csv/                     per-experiment data tables
    json/                    summary statistics
    tables/                  LaTeX table fragments

archive_unused/        files from earlier pipeline stages, kept for traceability

config.json            training configuration from the HPC run
test_results.json      test set evaluation results (100% accuracy, 200 images)
experiment_log.md      full research log, Steps A through Phase 4
```

---

## How to run

All scripts run from the project root. On macOS, the KMP prefix is needed:

```bash
KMP_DUPLICATE_LIB_OK=TRUE /opt/anaconda3/envs/ki/bin/python xai/<subdir>/<script>.py
```

On Linux (HPC), just:

```bash
python xai/<subdir>/<script>.py
```

Main scripts:

```bash
# Grad-CAM smoke test (single real + single synthetic image)
python xai/methods/gradcam.py

# Sanity checks (Adebayo et al. 2018)
python xai/evaluation/sanity_checks.py

# Insertion / deletion curves (Petsiuk et al. 2018)
python xai/evaluation/insertion_deletion.py

# Full spatial pattern analysis (20+20 images)
python xai/analysis/pattern_analysis.py

# Semantic overlap — Cityscapes (requires gtFine masks)
python xai/analysis/semantic_overlap.py

# Semantic overlap — GTA5 (requires labels/ directory)
python xai/analysis/semantic_overlap_gta5.py

# Semantic DGS computation
python xai/analysis/semantic_dgs.py

# Robustness analysis (no model inference needed)
python xai/analysis/robustness_analysis.py
```

The training scripts are in `scripts/` and were run on the HPC cluster. The checkpoint (`best_model.pt`) is not included in this repository due to file size.

---

## Key results

**xAI method selection:**  
Grad-CAM at `model.backbone.layer3[-1]` is the selected method. It passes the Adebayo et al. (2018) sanity check on both real and synthetic images (mean ρ = −0.204 real, −0.145 synthetic, over 10+10 images). IG and ScoreCAM fail specifically on GTA5 images because the model's attribution maps remain correlated with the input after full model randomization — a sign that they reflect GTA5's regular computer-rendered texture structure rather than model decisions.

**Spatial DGS\_cohen = 0.7776** — mean Cohen's d across 9 spatial attention statistics. The largest individual effect is the Gini concentration coefficient (d = 1.42): GTA5 attribution maps are significantly more concentrated than Cityscapes maps. This suggests the model finds a consistent, spatially compact cue in GTA5 images.

**Semantic SDGS\_cohen = 0.630** — mean absolute Cohen's d on Grad-CAM attention mass fractions, 8 stable classes. Terrain (d = 1.50) and vegetation (d = 0.89) show the largest differences: real images attract far more attention on these classes than GTA5 images.

**Robustness:** The spatial DGS has standard deviation ≈ 0.15 at N=10 images per domain, stabilizing toward N=20. The 20-image sample is a prototype — 50–100 images per domain would give more stable estimates.

---

## What is not in this repository

| Item | Reason |
|---|---|
| `images/` (5.7 GB) | GTA5 RGB images — too large |
| `leftImg8bit_trainvaltest/` (11 GB) | Cityscapes images — too large |
| `gtFine_trainvaltest/` (808 MB) | Cityscapes segmentation masks — too large |
| `labels/` (78 MB) | GTA5 semantic labels — too large; download from Richter et al. (2016) |
| `best_model.pt` (131 MB) | Trained checkpoint — too large; store on HPC or use Git LFS |
| `doc/` | LaTeX report is still a draft |

---

## Next steps

1. **Larger sample:** Re-run semantic DGS with 50–100 images per domain for stable per-class estimates. Scripts are ready; only requires more compute time.
2. **FID/KID baseline:** Compute Fréchet Inception Distance between the two datasets and compare to DGS\_cohen. Requires GPU and larger samples (500+ images). Planned for HPC.
3. **Cross-dataset generalization:** Run the full pipeline on Cityscapes vs SYNTHIA (Ros et al. 2016) if the SYNTHIA dataset becomes available, to check whether the DGS scores correctly rank domain pairs by adaptation difficulty.
