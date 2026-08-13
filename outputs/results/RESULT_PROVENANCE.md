# Result Provenance Registry

One row per reported number. For every entry: what produced it, from what input, with which
checkpoint and preprocessing, and where the machine-readable source lives.

Rule for this file: **no number appears in the report unless it appears here first, with a
file behind it.** Numbers are quoted at the precision stored in the source file, not at the
precision the console printed.

Legend for **Status**:

- **CURRENT** — produced by the approved v2 classifier, verified, usable in the report.
- **OLD / INVALIDATED** — produced by the v1 classifier. Preserved for historical comparison
  only. Must not be reused.
- **NEEDS VALIDATION** — not yet checked in the rebuild.

Last updated: 2026-08-13. **EXPERIMENTAL PHASE CLOSED.** XAI configuration FROZEN (Grad-CAM layer3). Spatial DGS, Semantic DGS, true FID, MMD, 4-seed robustness and the baseline-vs-DGS comparison all complete. Final project audit: no problems. Remaining work is writing only.

---

## 1. CURRENT — corrected classifier (v2)

Common to every row in this section:

| | |
|---|---|
| Checkpoint | `outputs/v2/best_model_v2.pt`, sha256[:16] `6d2e77d356af4795`, epoch 29 of 30 |
| Configuration | `outputs/v2/run_config.json` |
| Preprocessing | resize short side → 224 (aspect preserved), then 224×224 crop; centre for eval, random horizontal offset for training; ImageNet normalization |
| Splits | `splits.json` (unchanged from v1), 800/100/100 per domain, seed 42 |
| Environment | Python 3.11 / torch 2.8.0 / torchvision 0.23.0, Apple MPS |
| Generating scripts | `scripts/train_v2.py`, `validate_v2.py`, `shortcut_probe_v2.py` |

### 1.1 Classifier performance

| Result | Value | N | Source file | Formula / definition | Status |
|---|---|---|---|---|---|
| Test accuracy | 1.0000 | 200 | `outputs/v2/test_results_v2.json` → `metrics.test.accuracy` | correct / total | CURRENT |
| Test loss | 5.701530e-06 | 200 | same, `metrics.test.loss` | mean `BCEWithLogitsLoss` | CURRENT |
| Test confusion matrix | [[100, 0], [0, 100]] | 200 | same, `metrics.test.confusion_matrix` | [[tn, fp], [fn, tp]], positive = synthetic | CURRENT |
| Test real accuracy | 1.0000 | 100 | same, `metrics.test.real_accuracy` | tn / (tn + fp) | CURRENT |
| Test synthetic accuracy | 1.0000 | 100 | same, `metrics.test.synthetic_accuracy` | tp / (tp + fn) | CURRENT |
| Misclassified test images | 0 | 200 | `outputs/v2/validation_report_v2.json` → `test_errors` (empty) | — | CURRENT |
| Validation accuracy | 1.0000 | 200 | `test_results_v2.json` → `metrics.val.accuracy` | — | CURRENT |
| Validation loss | 9.023983e-06 | 200 | same, `metrics.val.loss` | — | CURRENT |
| **Fresh hold-out accuracy** | **1.0000** | **600** | `validation_report_v2.json` → `holdout.accuracy` | 300 real + 300 synth, in no split; overlap verified = 0 | CURRENT |
| Fresh hold-out loss | 2.980329e-05 | 600 | recomputed from `outputs/v2/per_sample_holdout.csv` | — | CURRENT |
| Generalisation gap (test − hold-out) | +0.0000 | — | derived from the two rows above | — | CURRENT |
| Train−val accuracy gap at best epoch | +0.0000 | — | `validation_report_v2.json` → `train_val_gap_at_best` | — | CURRENT |

Per-image evidence for every row above: `outputs/v2/per_sample_{val,test,holdout}.csv`
(columns `path, label, logit, probability, prediction, correct`). All metrics in this table
were independently recomputed from those CSVs and matched.

### 1.2 Training run

| Result | Value | Source file | Status |
|---|---|---|---|
| Epochs configured | 30 | `run_config.json` → `train.epochs` | CURRENT |
| Epochs completed | 30 (early stopping never triggered) | `training_history_v2.json`, 30 entries | CURRENT |
| Best epoch | 29 | checkpoint `epoch`=28 (0-based); `argmin(val_loss)`; `test_results_v2.json` — all three agree | CURRENT |
| Best validation loss | 8.994810305011924e-06 | checkpoint `val_loss` = `training_history_v2.json.val_loss[28]` | CURRENT |
| Optimizer steps | 1500 | `lr_schedule_realised.json`, = 30 epochs × 50 batches | CURRENT |
| Head LR, step 1 | 1.000000e-04 (= configured) | `lr_schedule_realised.json` | CURRENT |
| Head LR, final step | 1.271166e-06 | same | CURRENT |
| Backbone LR, step 1 | 1.000000e-05 | same | CURRENT |
| LR ever exactly zero | no | same | CURRENT |
| Wall time | 36.3 min (~72–74 s/epoch) | sum of `training_history_v2.json.epoch_seconds` | CURRENT |
| Epoch-1 train accuracy | 0.896875 | `training_history_v2.json.train_acc[0]` | CURRENT |

### 1.3 Decision confidence

| Result | Value | N | Source | Status |
|---|---|---|---|---|
| Mean \|logit\|, test | 13.3922 | 200 | `validation_report_v2.json` → `splits.test.mean_abs_logit` | CURRENT |
| Logit range, test | −16.213 … +17.312 | 200 | same, `min_logit` / `max_logit` | CURRENT |
| Mean predicted-class probability | 0.9999942779541016 | 200 | same, `confidence.mean_predicted_class_prob` | CURRENT |
| Fraction with P > 0.9 | 1.0 | 200 | same, `confidence.frac_above_0.9` | CURRENT |
| Mean P(synth) on real images | 0.0000 | 100 | same, `splits.test.mean_prob_real` | CURRENT |
| Mean P(synth) on synth images | 1.0000 | 100 | same, `splits.test.mean_prob_synth` | CURRENT |

### 1.4 Shortcut analysis

Source for all rows: `outputs/v2/shortcut_probe_v2.json`, script `scripts/shortcut_probe_v2.py`,
computed on the 200-image test split.

| Result | Value | Definition | Status |
|---|---|---|---|
| AUC of `b_mean` alone | 0.9585 | rank AUC of one scalar feature vs domain label | CURRENT |
| AUC of `r_mean` alone | 0.9500 | — | CURRENT |
| AUC of `luminance` alone | 0.9439 | — | CURRENT |
| AUC of `g_mean` alone | 0.9246 | — | CURRENT |
| AUC of `contrast_std` alone | 0.8370 | — | CURRENT |
| AUC of `sat_white_frac` alone | 0.2089 | — | CURRENT |
| Colour-only logistic regression, test acc | 0.9750 | 6 features, gradient descent, fitted on the 1600 train images | CURRENT |
| Colour-only logistic regression, train acc | 0.99125 | — | CURRENT |
| **Largest within-domain \|r\| (logit vs any feature)** | **0.1492** (`b_mean`, within real) | Pearson r computed inside each domain, removing the label-induced component | CURRENT |
| Ablation: grayscale | acc 1.0000, mean \|logit\| 9.625 | removes all colour | CURRENT |
| Ablation: channel standardised | acc 1.0000, mean \|logit\| 10.072 | removes per-image per-channel mean/std | CURRENT |
| Ablation: high-pass | acc 1.0000, mean \|logit\| 9.889 | image − blur(σ=16); keeps texture | CURRENT |
| Ablation: downsample 32×32 | acc 1.0000, mean \|logit\| 9.008 | bilinear down then up | CURRENT |
| Ablation: blur σ=8 (kernel 21) | acc 0.9950, mean \|logit\| 6.094 | **kernel truncates the Gaussian — superseded by the row below** | CURRENT (kept for transparency) |
| **Ablation: blur σ=16 (kernel 65)** | **acc 0.5900**, mean \|logit\| 2.952 | untruncated low-pass | CURRENT |

### 1.5 Preprocessing geometry (option B)

Source: `scripts/preprocess_v2.py`; verified numerically by `scripts/checks_v2.py` §1.

| Result | Value | Status |
|---|---|---|
| Cityscapes 2048×1024 → resized | 448×224 | CURRENT |
| Cityscapes centre-crop window | x ∈ [112, 336), full height | CURRENT |
| Cityscapes coverage | central 50 % width, 100 % height; 4.57× downsample | CURRENT |
| GTA5 1914×1052 → resized | 407×224 | CURRENT |
| GTA5 centre-crop window | x ∈ [92, 316), full height | CURRENT |
| GTA5 coverage | central 55 % width, 100 % height; 4.70× downsample | CURRENT |
| Mean semantic classes per image (Cityscapes, 20-image sample) | 10.8, range 7–13 | CURRENT |
| Images containing sky (20-image sample) | 17 / 20 | CURRENT |

### 1.6 Figure

| Figure | File | Generating script | Source data | N | Status |
|---|---|---|---|---|---|
| Classifier v2 validation (4 panels: loss, accuracy, realised LR, test logits) | `outputs/figures/v2_classifier/classifier_v2_validation.png` | `scripts/validate_v2.py` | `training_history_v2.json`, `lr_schedule_realised.json`, `per_sample_test.csv` | 200 test / 600 hold-out | CURRENT — visually inspected |


### 1.7 Preprocessing regression tests (Phase C)

Script `scripts/checks_preprocessing_v2.py`; data `outputs/v2/preprocessing_checks_v2.json`;
figure `outputs/figures/v2_preprocessing/preprocessing_alignment.png`. 44 tests, all pass.

| Result | Value | Status |
|---|---|---|
| Cityscapes crop box (x0,y0,x1,y1) | (112, 0, 336, 224) from 448x224 | CURRENT |
| GTA5 crop box | (92, 0, 316, 224) from 407x224 | CURRENT |
| Cityscapes width coverage / downsample | 50.0% / 4.571x | CURRENT |
| GTA5 width coverage / downsample | 55.0% / 4.696x | CURRENT |
| Mask/image alignment | edge agreement peaks at shift 0 for 6 images per domain, both axes | CURRENT |
| Tensor reaching `backbone.conv1` | (N,3,224,224), identical to `load_image` output | CURRENT |
| V2 preprocessing reproduces stored logits | max abs diff 2.96e-06 | CURRENT |
| **Cityscapes annotation availability** | train 100%, val 100%, **test 0%** | CURRENT |

**Dataset constraint discovered in Phase C:** Cityscapes withholds test-split gtFine
annotations (masks are 100% void). 314 of the classifier's 1000 Cityscapes images (31%) have
no usable semantic labels. The Phase L semantic sample must be drawn from the official train
and val splits only. Enforced by `checks_preprocessing_v2.py` s4b.

### 1.8 Logit traceability (Phase D)

Script `scripts/logit_trace_v2.py`; data `outputs/v2/logit_trace_v2.json`;
explanation `outputs/v2/LOGIT_TRACE_EXPLANATION.md` (generated, no hard-coded values).

| Result | Value | Status |
|---|---|---|
| Number of model outputs | 1 (`Linear(512,1)`) | CURRENT |
| Positive class | synthetic (GTA5), label 1 | CURRENT |
| P(synthetic) | `sigmoid(logit)` | CURRENT |
| Decision rule | `logit > 0` | CURRENT |
| Example: `dusseldorf_000001_000019` logit | -14.122817 -> P(real) 0.9999992646 | CURRENT |
| Example: `00581.png` logit | +14.148661 -> P(synth) 0.9999992847 | CURRENT |
| Sign convention across the test split | holds for 200/200; real [-16.213,-10.566], synth [+8.023,+17.312] | CURRENT |
| `aachen_000000_000019` V1+V1 logit | -0.5053 (reproduces the old figure annotation exactly) | OLD, verified |
| `aachen_000000_000019` V2+V2 logit | -12.6244 | CURRENT |
| `aachen_000000_000019` V2+V1 logit | -11.5274 (what a skipped migration would produce) | diagnostic |


### 1.9 Grad-CAM attribution dataset (Phases E-F)

Checkpoint `outputs/v2/best_model_v2.pt` (sha256[:16] `6d2e77d356af4795`, epoch 29);
preprocessing `scripts/preprocess_v2.py`; manifest
`outputs/v2/attributions/sample_manifest_v2.json` (seed 42);
data `outputs/v2/attributions/gradcam/`.

| Result | Value | N | Source | Status |
|---|---|---|---|---|
| Sample | 100 real (21 cities) + 100 synthetic | 200 | `sample_manifest_v2.json` | CURRENT |
| Predictions correct | 200/200 | 200 | `gradcam_meta_v2.csv` | CURRENT |
| Extraction runtime | 18.6 s CPU (0.09 s/image) | 200 | `gradcam_summary_v2.json` | CURRENT |
| Reference-implementation agreement | max rel. diff 0.00e+00 | 2 imgs x 3 layers | `gradcam_audit_v2.json` | CURRENT |
| Finite-difference check on alpha_k | max rel. err 0.23% real / 0.49% synth | 5 channels x 2 imgs | same | CURRENT |
| Target score: +logit on a real image | zeroes 78% of the map (100% at layer4) | 1 img | same | CURRENT |
| Gini Cohen's d, layer2 | **+0.988** | 100+100 | `gradcam_descriptive_v2.json` | CURRENT |
| Gini Cohen's d, layer3 | -0.625 | 100+100 | same | CURRENT |
| Gini Cohen's d, layer4 | **-3.501** | 100+100 | same | CURRENT |
| Gini Cohen's d, fused | -1.983 | 100+100 | same | CURRENT |
| Gini leave-one-out range, layer4 | [-3.574, -3.487] | 200 LOO fits | same | CURRENT |
| P(synthetic Gini > real Gini), layer4 | 0.998 | 100+100 | same | CURRENT |
| Mean SD / mean attention | 0.31 real, 0.40 synthetic | 100+100 | `figure_selection_rules.json` | CURRENT |
| Ego-vehicle area share of crop | 6.8% (rows 174-224) | 100 | `egovehicle_probe_v2.json` | CURRENT |
| Ego-vehicle attention / area, layer3 | **1.94x** (median 1.85) | 100 | same | CURRENT |
| **Accuracy with the bonnet fully occluded** | **1.0000** (mean \|logit\| 13.39 -> 9.38) | 200 test | same | CURRENT |
| Accuracy, bottom 112 rows occluded | 0.9400 | 200 test | same | CURRENT |

Figures (all visually inspected): `outputs/figures/v2_gradcam/figA_representative.png`,
`figB_confidence_range.png`, `figC_aggregate.png`, `figD_variability.png`. Selection rules
in `figure_selection_rules.json`.


---

## 1A. VALIDATION TEST REGISTRY

One row per validation experiment. No test result may live only in prose.

| Test | Research question | Method | N real | N synth | Checkpoint | Preprocessing | Metric | Result | Source file | Figure | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Grad-CAM reference agreement | Is the implementation correct? | autograd.grad vs module backward hook | 1 | 1 | v2 ep29 | v2 | max relative difference | **0.00e+00** (3 layers, both domains) | `gradcam_audit_v2.json` | — | PASS |
| alpha_k finite difference | Is the gradient itself right? | perturb channel k by eps, compare with eps*Z*alpha_k | 1 | 1 | v2 ep29 | v2 | relative error | **0.23% / 0.49%** (5 strongest channels) | same | — | PASS |
| Target-score choice | Is `-logit` correct for real images? | compare +z and -z on a real image | 1 | — | v2 ep29 | v2 | fraction of map zeroed by ReLU | +z zeroes **78%** on average, **100%** at layer4 | same | — | RESOLVED |
| Logit vs probability | Does the differentiated scalar matter? | alpha from z vs from sigmoid(z) | — | 1 | v2 ep29 | v2 | max difference of normalised CAMs | 1.79e-07 (identical); gradients 7.15e-07x smaller | same | — | RESOLVED |
| Prediction consistency | Do explanations describe correct predictions? | compare prediction with true label | 100 | 100 | v2 ep29 | v2 | mismatches | **0/200** | `gradcam_meta_v2.csv` | — | PASS |
| Shortcut probe (colour) | Is the classifier a colour detector? | within-domain correlation + ablations | 100 | 100 | v2 ep29 | v2 | within-domain \|r\|; accuracy under ablation | max \|r\| **0.149**; grayscale **1.0000** | `shortcut_probe_v2.json` | — | PASS |
| Frequency ablation | Which spatial frequencies carry the evidence? | low-pass / high-pass / downsample | 100 | 100 | v2 ep29 | v2 | test accuracy | high-pass 1.0000, 32x32 1.0000, sigma=16 **0.5900** | same | — | INFORMATIVE |
| **Bonnet attention** | Is a dataset artefact attended disproportionately? | attention mass on labelId 1 vs its area | 100 | — | v2 ep29 | v2 | ratio to area share | **1.94x** at layer3 (median 1.85) | `egovehicle_probe_v2.json` | F10 | CONFIRMED |
| **Bonnet necessity** | Is that artefact necessary for the decision? | occlusion of bottom rows | 100 | 100 | v2 ep29 | v2 | test accuracy | **1.0000** with the bonnet fully removed (mean \|logit\| 13.39 -> 9.38) | same | F10 | NOT NECESSARY |
| Sanity check — Grad-CAM layer3 | Do maps depend on learned parameters? | cascading randomization, Spearman rho | 100 | 100 | v2 ep29 | v2 | mean rho after full randomization | real **-0.077**, synth **-0.074** | `validation/sanity_v2_gradcam.json` | F11 | **PASS** (<0.30) |
| Sanity check — Grad-CAM fused | same | same | 100 | 100 | v2 ep29 | v2 | same | real **-0.086**, synth **-0.073** | same | F11 | **PASS** |
| Sanity check — ScoreCAM (run 1) | same | same | 100 | 100 | v2 ep29 | v2 | same | real -0.005, synth +0.013 — **771/1000 rho values exactly 0.0** | `validation/INVALID_sanity_v2_scorecam_buggy.json` | — | **INVALID — IMPLEMENTATION BUG** (weight referenced the full image instead of a baseline; maps collapsed to zero) |
| Sanity check — ScoreCAM (run 2, corrected, local) | same | same | 100 | 100 | v2 ep29 | v2 | same | 0 samples completed | none written | — | **INCOMPLETE — USER-STOPPED FOR HPC MIGRATION** (superseded by the HPC run below) |
| **Sanity check — ScoreCAM (HPC, job 102526)** | Do maps depend on learned parameters? | cascading randomization, Spearman rho | 100 | 100 | v2 ep29 | v2 | mean rho at full randomization | real **+0.1581**, synth **+0.0324**; excl. degenerate +0.2395 / +0.0491; 34/100 degenerate each domain | `validation/sanity_v2_scorecam.json` | F11 | **PASS** (<0.30, both accountings) |
| **Sanity check — Integrated Gradients (HPC, job 102527)** | same | same | 100 | 100 | v2 ep29 | v2 | same | real **+0.4239**, synth **+0.4337**; 0 degenerate | `validation/sanity_v2_ig.json` | F11 | **FAIL** (>0.30 in both domains) |
| **Phase I insertion/deletion (CPU, N=100+100)** | Are the attributions faithful to the decision? | 224 steps x 224 px, grey baseline, per-image AUC | 100 | 100 | v2 ep29 | v2 | insertion AUC higher better, deletion lower better, reported separately | Grad-CAM real ins 9.3630 / del 6.5781; synth ins 6.9767 / del 2.2523. ScoreCAM real 7.7004 / 6.9705; synth 10.0035 / 3.8847. random real 8.0108 / 8.0228; synth -1.2554 / -1.2128 | `validation/insdel_auc_n100.csv`, `insdel_summary_n100.json` | F12, F13 | **COMPLETE — verdict C, neither dominates** |
| Phase I reconstruction check | Do the aggregates follow from the stored curves? | recompute every AUC by trapezoid | 100 | 100 | v2 ep29 | v2 | max abs difference | **2.9e-06** per image; 4.2e-05 vs console; 5.5e-07 vs summary JSON | `validation/insdel_curves_n100.csv` | — | PASS |
| **Baseline classification asymmetry** | Where do the curves start and end? | model score on the flat grey baseline | 100 | 100 | v2 ep29 | v2 | baseline target score | **+2.734 for every real image, -2.734 for every synthetic image, zero variance** — the grey baseline is classified REAL | `validation/insdel_audit_n100.json` | F12 | STRUCTURAL FINDING |
| Synthetic deletion vs random | Do the methods beat random at deletion? | paired per image | — | 100 | v2 ep29 | v2 | advantage (random - method) | Grad-CAM **-3.47** [-3.75,-3.19] wins **0%**; ScoreCAM **-5.10** [-5.33,-4.87] wins **0%** | same | F13 | **BOTH WORSE THAN RANDOM** |
| Synthetic insertion vs random | Do the methods beat random at insertion? | paired per image | — | 100 | v2 ep29 | v2 | advantage (method - random) | Grad-CAM **+8.23** wins 100%; ScoreCAM **+11.26** wins 100% | same | F13 | BOTH BEAT RANDOM |
| Grad-CAM vs ScoreCAM domain reversal | Does the winner depend on domain? | paired per image, per domain | 100 | 100 | v2 ep29 | v2 | sign of the advantage | **sign flips in 3 of 4 metrics**; real insertion 95% Grad-CAM, synthetic insertion 3% Grad-CAM | same | F13 | NEITHER DOMINATES |
| Probability saturation, full run | Is the primary metric informative? | share of curve points above 0.99 | 100 | 100 | v2 ep29 | v2 | fraction > 0.99 | real 76-95%, synthetic 31-82% | same | — | PRIMARY METRIC RETAINED, saturation documented |
| **TRUE FID (InceptionV3 pool3, 2048-d)** | Conventional calibrated distribution distance | Frechet distance on Inception pool3 features; two input protocols declared in advance | 100/1000/2500 | 100/1000/2500 | InceptionV3 IMAGENET1K_V1 | v2 crop + full frame | rank caveat declared before running | project-aligned **186.20 / 126.60 / 114.13**; conventional **172.98 / 103.92 / 90.91** at n=100/1000/2500 | `outputs/v2/baseline/fid_v2.json` | F23 | **COMPLETE**; n=100 uses exactly the frozen manifest |
| FID sample-size dependence | Is FID trustworthy at the DGS sample size? | same metric at three sample sizes | — | — | — | — | measured, not assumed | FID falls **39%** from n=100 to n=2500 (2048-d covariance, rank <= n-1); MMD moves **4%** | same | F23 | **FID AT n=100 IS BADLY BIASED - do not quote it alone** |
| Baseline vs DGS capability comparison | What does XAI add over distribution distances? | synthesis over existing artefacts, nothing recomputed | 100 | 100 | v2 ep29 | v2 | — | shared: domains differ decisively. XAI-only: where, which classes, area-vs-preference, rig ruled out, seed-stability. Conventional-only: calibrated magnitude, p-value | `outputs/v2/baseline/baseline_vs_dgs_comparison.json` | F23 | **COMPLETE** |
| **SEMANTIC DGS (frozen config, Grad-CAM layer3)** | Which semantic classes receive different attribution? | enrichment = class attribution density / whole-image density; Cohen's d; 12 classes stable at >=25/100 per domain | 100 | 100 | v2 ep29 | v2 | presence >=50 px and stability >=25 images declared before the run | **SDGS_cohen 1.0229**; traffic_light d **2.73**, vegetation 1.66, pole 1.52; road and sky reversed (synthetic higher) | `outputs/v2/semantic/semantic_dgs_v2.json`, `semantic_per_image.csv` | F20, F21 | **COMPLETE**, reconstruction 0.00e+00 |
| Support prevalence vs attribution preference | Is the semantic result just re-measuring area? | area effect d vs density effect d, per class | 100 | 100 | v2 ep29 | v2 | descriptive | **pole: area d 0.07, density d 1.52** (pure preference); **ego_vehicle: area d 2.30, density d 0.39** (pure area); across classes r = **-0.179** | `semantic_dgs_audit.json` | F20 | **NOT AN AREA ARTEFACT** |
| **SEED ROBUSTNESS (4 independently trained models)** | Are the conclusions stable to training randomness? | seeds 42/101/202/303, identical splits, manifest, config and frozen XAI setup | 100 | 100 | 4 checkpoints | v2 | descriptive | test accuracy 1.0000 for all four; **Spatial DGS 0.2840-0.7697, CV 38.3%**; Semantic DGS 0.6086-1.0229, CV 27.6% | `outputs/v2/seeds/seed_robustness_v2.json` | F22 | **SCALAR DGS IS SEED-DEPENDENT** |
| Seed stability of the qualitative conclusion | What survives training randomness? | direction and ranking across the 4 seeds | 100 | 100 | 4 checkpoints | v2 | sign agreement, rank correlation | **7/9 spatial metric directions consistent**; **all 4 seeds give the same semantic top-3 (traffic_light, vegetation, pole)**; 11/12 class directions consistent | same | F22 | **QUALITATIVE CONCLUSION IS STABLE** |
| Baseline: MMD (headline) | Do the distributions differ by a conventional metric? | RBF-kernel MMD^2, median-heuristic bandwidth, ImageNet-ResNet18 512-d features | 100 | 100 | frozen ImageNet ResNet18 | v2 | permutation test, 5000 permutations | **MMD^2 = 0.1528, p = 0.0000** (0/5000); large-sample 0.1583 | `outputs/v2/baseline/baseline_metrics_v2.json` | — | COMPLETE |
| Baseline: Frechet distance | same, covariance-based | FD on the same features | 100 | 100 | frozen ImageNet ResNet18 | v2 | rank-deficiency caveat declared in advance | 174.70 (512-d) / 128.36 (PCA-64); large sample 103.59 / 85.44 | same | — | **UNSTABLE with n - caveat confirmed; NOT comparable to published FID** |
| Baseline: H-divergence proxy | What does a domain classifier alone say? | Ben-David et al. 2010, 2*acc-1 | — | — | v2 ep29 | v2 | — | **1.0000 - SATURATED**, cannot resolve the gap further | same | — | MOTIVATES THE ATTRIBUTION-BASED SCORE |
| **Split deviation from the Gantt** | Was the split by scene/sequence as planned? | sequence id parsed from Cityscapes filenames | 100 | 100 | v2 ep29 | v2 | measured, not assumed | **44/100 test real images share a sequence with train**; accuracy 1.0000 on BOTH leaked and clean subsets; hold-out clean subset slightly MORE confident | `outputs/v2/sequence_leakage_check.json` | — | **DEVIATION RECORDED, IMPACT IMMATERIAL** |
| **PHASE J: Spatial DGS, 8 conditions** | Is the spatial domain gap robust to method, layer and the ego-vehicle region? | DGS_cohen = mean over 9 spatial metrics of Cohen's d; definition reconstructed unchanged from `pattern_analysis.py` + `dgs_final.py` | 100 | 100 | v2 ep29 | v2 | none changed after seeing results; direction and metrics fixed in `spatial_dgs_v2.py` first | GC-L3 **0.5021**/**0.5882**, GC-L4 **1.8575**/**1.8249**, SC-L3 **0.8784**/**0.7436**, SC-L4 **1.6658**/**1.6364** (included/excluded) | `outputs/v2/dgs/phase_j_dgs.json`, `phase_j_per_image.csv` (1600 rows) | F18, F19 | **COMPLETE**, fingerprint `b3c3c564d5c663e7` |
| Phase J reconstruction check | Do the 8 scores follow from the per-image file? | recompute all 4 DGS spellings for all 8 conditions | 100 | 100 | v2 ep29 | v2 | max abs difference | **0.00e+00** | `phase_j_audit.json` | — | PASS |
| **Layer sensitivity** | Does the layer change the conclusion? | layer3 vs layer4, same method and bonnet | 100 | 100 | v2 ep29 | v2 | |change| in DGS_cohen | **mean 1.068** (range 0.787-1.356); ratio up to **3.70x** | same | F18 | **DOMINANT AXIS** |
| Method sensitivity | Does the attribution method change the conclusion? | Grad-CAM vs ScoreCAM, same layer and bonnet | 100 | 100 | v2 ep29 | v2 | |change| in DGS_cohen | mean **0.228** (0.156-0.376); effect label changes in 1 of 4 pairings | same | F18 | MODERATE |
| Bonnet sensitivity | How much is the camera rig worth? | included vs excluded, symmetric per-image labelId-1 mask in BOTH domains | 100 | 100 | v2 ep29 | v2 | change in DGS_cohen | mean **0.071**; +17.1% (GC-L3), -15.3% (SC-L3), -1.8% (both L4) | same | F18 | **SMALL - the gap is not a bonnet artefact** |
| Method x layer interaction | Is the method difference layer-dependent? | Grad-CAM minus ScoreCAM at each layer | 100 | 100 | v2 ep29 | v2 | sign of the difference | **-0.3763 at layer3, +0.1917 at layer4 - SIGN FLIP** | same | F18 | INTERACTION PRESENT |
| Direction stability of the 9 metrics | Is the qualitative conclusion stable? | sign of (mu_real - mu_synth) across all 8 conditions | 100 | 100 | v2 ep29 | v2 | sign agreement | **4/9 stable** (tl, tr, h_entropy, edge_score, all real>synthetic); 5/9 flip | same | F18 | PARTIALLY STABLE |
| Border effect on the DGS | Does the border elevation drive the score? | diagnostic recomputation with the outer 8 px removed | 100 | 100 | v2 ep29 | v2 | change in DGS_cohen | **+0.002, -0.007, -0.033, -0.010** across the 4 method-layer pairs | same | — | **IMMATERIAL - no correction applied** |
| Metric independence | Are the 9 metrics measuring 9 things? | per-image correlation among metrics | 100 | 100 | v2 ep29 | v2 | descriptive | mean \|r\| 0.35-0.47 over 36 pairs; **0.44-0.70 within (tl,tr,bl,br,gini)**; layer4 map level real 0.60 vs synth 0.39 | `phase_j_metric_independence.json` | — | **LIMITATION OF THE INHERITED DEFINITION** |
| **ScoreCAM attribution dataset (trained model)** | Does ScoreCAM have inputs equivalent to Grad-CAM for Phase J? | Wang et al. 2020, k=128 channels, grey baseline for the channel weight, true-label target | 100 | 100 | v2 ep29 | v2 | 200/200 images, 0 degenerate, identical manifest/logits to Grad-CAM | **200/200 complete, 0 degenerate, 0 prediction mismatches, logits identical to the Grad-CAM dataset (max diff 0.00e+00)**; layer2 128/128 = exact method, layer3 50%, layer4 25% | `attributions/scorecam/scorecam_224_v2.npz`, `scorecam_weights_v2.npz`, `scorecam_meta_v2.csv`, `scorecam_summary_v2.json` | F16, F17 | **CURRENT - 25/25 QA gates PASS**, runtime 19.41 min |
| Cross-method map agreement, layer3 | Are Grad-CAM and ScoreCAM measuring the same thing? | Spearman between the two 224 maps, per image | 100 | 100 | v2 ep29 | v2 | descriptive | mean **+0.3552**, median +0.3686, range [-0.361, +0.732] - negative on some images | `attributions/scorecam/scorecam_qa_v2.json` | — | MODERATE AGREEMENT - the Phase J cross-method check is a real test |
| Border elevation in the CAMs | Is there a positional artefact that Spatial DGS would absorb? | mean map value, outer 8 px frame / interior, aggregated | 100 | 100 | v2 ep29 | v2 | descriptive | layer2 ScoreCAM 1.62/1.40, Grad-CAM 1.82/1.62 (real/synth); layer3 1.40/1.35 vs 1.27/1.46; layer4 ~0.80 in both | same, plus `cams_224_v2.npz` | — | **PRESENT IN BOTH METHODS** - not a ScoreCAM artefact; must be stated in Phase J |
| **CONTROL: contiguous-random deletion (CPU, N=50 synthetic)** | Is the Phase I synthetic-deletion anomaly caused by spatial scattering? | same protocol as Phase I; only the random ordering changes, from scattered pixels to one growing 4-connected region (Eden growth) | 0 | 50 | v2 ep29 | v2 | deletion AUC lower is better; no criterion changed | contiguous random del AUC **7.8380** +/- 2.9413 (score), **0.8914** +/- 0.1047 (prob) vs scattered random **-1.2098** / **0.3549** | `validation/control_contiguous/contiguous_random_control_n50_{curves,auc}.csv`, `_summary.json` | F14, F15 | **DIAGNOSTIC CONTROL - COMPLETE**, fingerprint `3a2b1fc80658ab37` |
| Control: CAMs vs a spatially matched random baseline | Do the methods beat random once dispersion is matched? | paired per image, N=50 | 0 | 50 | v2 ep29 | v2 | win rate, deletion | Grad-CAM beats contiguous random **100%** (score) / **98%** (prob), paired mean **+5.64** [+4.88,+6.41]; ScoreCAM **90%** / **80%**, **+3.83** [+3.05,+4.63] | `validation/control_contiguous/contiguous_control_audit_n50.json` | F14 | BOTH METHODS BEAT MATCHED RANDOM |
| Control: size of the spatial-layout effect | How large is the confound? | scattered vs contiguous random, paired | 0 | 50 | v2 ep29 | v2 | shift in deletion AUC | **+9.0478** (score), **+0.5365** (prob), on **50/50** images - larger than the entire Grad-CAM vs ScoreCAM difference (1.63) | same | F14 | SPATIAL LAYOUT DOMINATES DELETION AUC |
| Control: perturbation-artefact measurement | Does deletion only remove evidence? | minimum class score along the deletion curve vs the grey-baseline score -2.7343 | 0 | 50 | v2 ep29 | v2 | fraction of images dipping below the baseline score | scattered random **100%** (mean min -6.26); Grad-CAM 94% (-4.56); ScoreCAM 80% (-3.17); contiguous random **30%** (-2.91) | same | F15 | PERTURBATION INJECTS A CUE; magnitude tracks dispersion |
| Control: engineering validation | Is the new ordering what it claims? | 27 mechanical gates before any image was run | — | — | v2 ep29 | v2 | all gates must pass | **27/27 PASS**; Phase I curve reproduced to **1.45e-07**; one criterion of mine failed, was shown unsatisfiable by any contiguous ordering, and was replaced on the record | `validation/control_contiguous/engineering_tests.json` | — | PASS |
| **Insertion/deletion device gate (A100)** | May the GPU stand in for the CPU? | CPU vs CUDA, fixed-order and end-to-end | 2 | 2 | v2 ep29 | v2 | 3 predeclared criteria | ranking identical **PASS**; AUC ratio 1.25e-04 **PASS**; **pointwise probability 7.31e-03 vs 1e-03 FAIL** | student-reported console output | — | **FAILED AS WRITTEN — not relaxed** |
| Gate-failure mechanism | Where does the 7.31e-03 come from? | sigmoid slope analysis + CPU curve inspection | 1 | 1 | v2 ep29 | v2 | slope x score-difference | curves reach \|score\| = 0.0097 where slope = 0.2500; a 0.03 score difference there gives **7.50e-03** | verified in session, Entry 13 | — | EXPLAINED |
| Insertion/deletion harness determinism | Is the CPU-vs-CUDA comparison harness itself exact? | two independent CPU models, identical inputs | 1 | — | v2 ep29 | v2 | max curve and AUC difference | **0.0e+00** on all four curves, all three methods | verified in session, Entry 12 | — | PASS |
| Insertion/deletion runner resume | Does a partial run resume without recomputing? | rerun a completed run | 1 | 1 | v2 ep29 | v2 | images skipped | 2/2 skipped, 0.0 min | verified in session, Entry 12 | — | PASS |
| Insertion/deletion engineering tests | Is the metric implemented correctly? | synthetic scorer with known ground truth + endpoint/AUC/tie checks | — | — | v2 ep29 | v2 | direction and endpoints | perfect 0.98968/0.01032, random 0.51862/0.48138, reversed 0.01032/0.98968; all endpoint and AUC checks pass | `validation/insdel_engineering_tests.json` | — | PASS |
| Probability-curve saturation | Is the standard RISE metric usable on this model? | deletion curve on one real image | 1 | — | v2 ep29 | v2 | fraction of steps with p>0.99 | **87.6%**; probability falls only 0.999999 → 0.939 while the class score falls +13.549 → +2.734 | same | — | SECONDARY METRIC PRE-DECLARED |
| Trained-model ScoreCAM degeneracy | Does Phase H degeneracy carry over to the trained model? | std of the trained-model map | 2 | 2 | v2 ep29 | v2 | degenerate count | **0/4** (Phase H degeneracy was on randomized models only) | same | — | NOT A TRAINED-MODEL PROBLEM |
| **IG CUDA discrepancy — cause** | Why did batched IG disagree on the A100? | 2x2 (ref/batched x CPU/CUDA) under 4 backend configs | 1 | 1 | v2 ep29 | v2 | raw relative diff; Spearman; downstream rho drift | TF32 on: **1.441e-01** / 0.99800 / 1.006e-03. TF32 off: **2.802e-04** / 0.9999999 / 4.295e-06. float64: **0.000e+00** in all configs | `validation/ig_diagnosis_cuda.json` | — | **OBSERVED BACKEND EFFECT — TF32** |
| Grad-CAM degenerate-map sensitivity | Does the PASS depend on constant maps counted as rho=0? | recompute the final step excluding degenerate rows | 100 | 100 | v2 ep29 | v2 | mean rho with / without | layer3 real -0.0768/-0.0997, synth -0.0743/-0.0885; fused real -0.0863/-0.0958, synth -0.0732/-0.0804 | `validation/sanity_v2_gradcam.csv` | — | PASS either way |
| Batching equivalence — ScoreCAM | Does batching change the result? | batch 16 vs 64 | 2 | — | v2 ep29 | v2 | max absolute difference | **0.00e+00** (bit-identical) | `validation/preflight_cpu.json` | — | EQUIVALENT |
| Batching equivalence — IG | Does batching change the result? | batched vs reference loop | 2 | — | v2 ep29 | v2 | Spearman of saliency maps; float64 cross-check | **0.99999985**; float64 agreement 8.8e-16; bit-identical at batch=1 | same | — | EQUIVALENT for the reported quantity |
| HPC pre-flight (CPU dry run) | Will the cluster run produce correct results? | execution + equivalence checks | 3 | 3 | v2 ep29 | v2 | pass/fail | **all passed** (incl. new downstream-rho drift check, 8.09e-06) | `validation/preflight_cpu.json` | — | PASS |
| **HPC pre-flight (A100, second attempt)** | same | same | 3 | 3 | v2 ep29 | v2 | pass/fail | **PASSED** under TF32-off / cuDNN-deterministic policy | `validation/preflight_cuda.json` | — | PASS |
| **HPC pre-flight (A100, first attempt)** | same | same | 3 | 3 | v2 ep29 | v2 | pass/fail | **CRASHED** — `RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'`; IG batching equivalence also degraded (Spearman 0.998, raw rel 1.4e-01) | student-reported console output | — | **FAILED — PORTABILITY DEFECT, FIXED, RE-RUN PENDING** |
| IG batching equivalence in float64 (CPU) | Is batched IG mathematically identical to the reference loop? | reference vs batched in double precision | 1 | 1 | v2 ep29 | v2 | raw difference, Spearman | **0.000e+00**, Spearman **1.00000000** | `validation/ig_diagnosis_cpu.json` | — | EXACT — batching is mathematically identical |
| IG batching downstream drift (CPU) | Does batching change the reported sanity rho? | rho(original, randomized) via each implementation | 1 | 1 | v2 ep29 | v2 | \|difference\| in rho | **2.30e-06** | same | — | NEGLIGIBLE |
| Randomization fix equivalence | Does the CUDA fix change the weights used by the completed Grad-CAM run? | old vs new `randomize()` on CPU, all 5 stages | — | — | v2 ep29 | — | bitwise equality | **BIT-IDENTICAL** at every stage | verified in session, Entry 8 | — | PRIOR RESULT PRESERVED |

**Acceptance criterion for the sanity checks, fixed before any result was seen:** a method
passes if mean \|rho\| after full cascading randomization is below **0.30 in both domains**.
A downward trend alone is not sufficient; the endpoint decides.

### Historical reproduction (V1 — not a current result)

| Result | Value | Source | Status |
|---|---|---|---|
| V1 test accuracy at 512 crop | 1.0000, loss 0.5198 | `outputs/v2/historical/v1_reproduction.json` | HISTORICAL — reproduces `test_results.json` |
| V1 test accuracy at 224 crop | 0.9850, loss 0.4670 | same | HISTORICAL |
| V1 mean \|logit\| at 224 | 0.538 | same | HISTORICAL |
| V1 per-image test logits | 200 rows x 2 geometries | `outputs/v2/historical/v1_test_logits.csv` | HISTORICAL |

---

## 2. Measurements used to justify design decisions

These are not report results, but they justify choices and must be traceable.

| Measurement | Value | Where computed | Status |
|---|---|---|---|
| v1 test accuracy at 512 crop | 1.0000, loss 0.5198 | Phase 2 audit — reproduces `test_results.json` exactly | CURRENT (about the v1 model) |
| v1 test accuracy at 224 crop | 0.9850, loss 0.4670 | Phase 2 audit | CURRENT (about the v1 model) |
| v1 mean \|logit\| at 224 | 0.538 | Phase 2 audit | CURRENT (about the v1 model) |
| v1 realised LR | 0.0 for 2 epochs, max 1.0e-06 | `training_history.json`, reproduced bit-for-bit offline | CURRENT (about the v1 model) |
| Perspective augmentation black area (v1) | mean 36.2 %, range 19.6–54.6 %, 200 draws | Phase 2 audit | CURRENT (about the v1 pipeline) |
| v1 `WeightedRandomSampler` unique images/epoch | 1004 / 1600 = 62.7 % | Phase 2 audit | CURRENT (about the v1 pipeline) |
| Raw saturated-white domain gap (option B crops) | +1.49 pp (real 1.62 %, synth 0.13 %) | jitter design measurement, 100 img/domain | CURRENT |
| Same gap after ±10 % jitter | +0.39 pp | same | CURRENT |
| Same gap after ±5 % jitter | +0.78 pp | same | CURRENT |
| Thin-class survival after 4.6× mask downsample | pole 1.08→1.26 %, tlight 0.30→0.45 %, tsign 0.53→0.51 %, person 0.23→0.24 % | option B validation, 20 images | CURRENT |
| Classes per image, v1 224 crop | mean 5.7, range 1–10; sky in 0/20 | option B validation | CURRENT (about v1 geometry) |

---

## 3. OLD / INVALIDATED — everything downstream of the v1 classifier

All rows below were produced with `best_model.pt` (v1) at the old 224-centre-crop geometry,
by a model whose effective learning rate was ~1e-6 and whose mean |logit| was 0.538.
**They are preserved for historical comparison and must not be reused in the report.**

| Result | v1 value | Source file | Why invalidated |
|---|---|---|---|
| Spatial DGS_cohen | 0.7776 | `archive/legacy_v1/outputs/results/json/dgs_final.json` | v1 checkpoint, v1 geometry |
| Spatial DGS_raw | 0.1017 | same | v1 |
| Spatial DGS_snr | 0.4023 | same | v1 |
| Semantic SDGS_cohen | 0.6297 | `archive/legacy_v1/outputs/results/json/semantic_dgs_summary.json` | v1 |
| Semantic SDGS_mass_abs | 0.0573 | same | v1 |
| N=100 spatial DGS_cohen | 0.7470 | `outputs/results/N100/json/dgs_final_N100.json` | v1 |
| N=100 semantic SDGS_cohen | 0.4963 | `outputs/results/N100/json/semantic_dgs_summary_N100.json` | v1 |
| Sanity check ρ (layer3, 10+10) | real −0.2043, synth −0.1445 | `archive/legacy_v1/outputs/results/json/multiscale_sanity_summary.json` | v1 |
| Sanity check ρ (multiscale, 10+10) | real −0.1485, synth +0.0094 | same | v1 |
| Insertion AUC (layer3) | 0.6288 | `archive/legacy_v1/outputs/results/csv/layer_comparison.csv` | v1; also near-random because of DEF-2 |
| Deletion AUC (layer3) | 0.5696 | same | v1 |
| Per-metric Cohen's d (9 spatial metrics) | see file | `archive/legacy_v1/outputs/results/json/dgs_final.json` | v1 |
| Fusion energy fractions | real 11.9/35.2/52.9 %, synth 16.6/13.3/70.0 % | `archive/legacy_v1/outputs/results/csv/fusion_contributions.csv` | v1 |
| Robustness DGS at N=5/10/15/20 | 0.9494 / 0.8081 / 0.8030 / 0.7776 | `archive/legacy_v1/outputs/results/json/robustness_summary.json` | v1 |

### 3.1 Known defects in the v1 downstream results, independent of the checkpoint

These would be wrong even if the classifier had been correct. Recorded so they are fixed
rather than reproduced during the rebuild.

| Problem | Evidence | Affected files |
|---|---|---|
| "sky zone" is not sky | 0/20 Cityscapes crops and 5/20 GTA5 crops contain any sky pixel | `table_spatial_attention.tex`, `fig_spatial_attention.png`, `semantic_overlap_gta5.py` region names |
| Real-domain spatial-zone numbers have no generating script | `generate_tables.py:209` and `report_figures.py:140` read `archive/legacy_v1/outputs/results/json/semantic_overlap_cityscapes_spatial.json`, which exists only in `archive_unused/` | both scripts currently crash |
| Table captions say "Grad-CAM layer3" but data is multi-scale | `pattern_analysis.py` uses the fused CAM | `dgs_per_metric_table.tex`, `table_dgs_breakdown.tex` |
| Spatial and semantic DGS use different attribution maps | `pattern_analysis.py` fused vs `semantic_overlap*.py` layer3 | both DGS scores |
| IG / ScoreCAM sanity values are hard-coded string literals | `generate_tables.py:51` | `table_sanity.tex` |
| `layer_comparison.csv` sanity columns are hard-coded and stale | `layer_comparison.py` `SANITY` dict, single-image −0.43/−0.11 | `table_insertion_deletion.tex` |
| `insertion_deletion.py` writes no numerical output | script produces only a PNG | insertion/deletion figure not traceable |
| `dgs_final.json` lost its `semantic_dgs` section | working tree differs from the committed version | current file is less complete than the committed one |
| **Two implementations of `DGS_snr` under one name** | `dgs.py` computes `Σ(d²·gap)/Σd²` = 0.1209; `dgs_final.py` computes `mean(gap/(σ_r+σ_s))` = 0.4023 | `dgs.py` (obsolete) vs `dgs_final.py` (produced every reported number) |

**Correction to an existing project document (Phase B, 2026-08-11).**
`REBUILD_AUDIT.md` "RISK 1 (CRITICAL)" and `result_traceability.md` §7 state that the LaTeX
`DGS_snr` equation does not match the code and yields 0.121 instead of 0.402.
**That is false.** The equation in `doc/main_context.tex` is
`(1/K) Σ |Δμ| / (σ_r + σ_s)`, which is exactly what `dgs_final.py` implements, and it yields
**0.4023 = the reported 0.402**. The 0.121 value comes from the obsolete `dgs.py`. Verified
numerically against `dgs_final.json`. No code or result changes; the "CRITICAL" risk is
withdrawn, but the duplicate-name problem above is real and must be resolved.
| Stale note contradicts its own JSON | `semantic_overlap_gta5_summary.json` says labels unavailable while `labels_available: true` | that file, `README.md` |

---

## 4. NEEDS VALIDATION

| Item | Note |
|---|---|
| `utils/preprocessing.py` | still holds v1 224-centre-crop geometry; imported by every xAI script. Phase C blocker. |
| All `xai/` implementations | not yet audited against the v2 architecture and geometry |
| `doc/main_context.tex` | contains v1 numbers throughout; not to be edited until the pipeline is stable |
| `doc/bibba.bib` | all 17 references verified to exist; **not** yet verified to support the sentences citing them |
