# Classifier Validation Report — corrected model (v2)

Date: 2026-08-11
Checkpoint under test: `outputs/v2/best_model_v2.pt` (epoch 29 of 30)
Status: **classifier checkpoint reached. No xAI, DGS or report work has been started.**

Everything below is reproducible from the files listed in §8.

---

## 1. Did the fixes take effect?

| Defect | v1 | v2 | Evidence |
|---|---|---|---|
| DEF-1 eval crop ≠ xAI crop | val/test at 512, xAI at 224 | one geometry everywhere, from `preprocess_v2.py` | `checks_v2.py` §1–2, all pass |
| DEF-2 learning rate | 0.0 for 2 epochs, max 1e-6 | **1.000e-04 at step 1**, annealed to 1.271e-06 over 1500 steps | `lr_schedule_realised.json` (per-step record) |
| DEF-3 black-fill augmentation | perspective blanked ~36 % of the crop | geometric transforms removed; measured added black area +0.012 % worst case | `checks_v2.py` §9 |
| DEF-4 sampler | `WeightedRandomSampler(replacement=True)`, 62.7 % unique/epoch | plain `shuffle=True`, 100 % unique | `run_config.json` |
| DEF-5 config logging | 15 fields, omitted `val_crop_size` | every parameter incl. augmentation policy | `run_config.json` |
| DEF-6 per-sample outputs | discarded | saved for val, test and hold-out | `per_sample_*.csv` |
| DEF-7 `squeeze()` | unqualified | `squeeze(1)` | `train_v2.py`, `checks_v2.py` §5 |

The learning-rate fix is the one that mattered. v1 needed 10 epochs to leave 51 % training
accuracy; v2 reaches 89.7 % in epoch 1 and 100 % validation accuracy by epoch 2.

---

## 2. Training and validation curves

30 epochs, 72 s each, 36.4 minutes total on Apple MPS. Early stopping (patience 7) never
triggered because validation loss kept improving in the fourth decimal place.

| Epoch | train loss | train acc | val loss | val acc | LR (head) |
|---|---|---|---|---|---|
| 1 | 0.3456 | 0.8969 | 0.0406 | 1.0000 | 1.00e-04 |
| 2 | 0.0262 | 0.9981 | 0.0019 | 1.0000 | 9.97e-05 |
| 3 | 0.0055 | 1.0000 | 0.0008 | 1.0000 | 9.89e-05 |
| 5 | 0.0027 | 0.9994 | 0.0002 | 1.0000 | 9.57e-05 |
| 10 | 0.0009 | 1.0000 | 0.0000 | 1.0000 | 7.96e-05 |
| 20 | 0.0001 | 1.0000 | 0.0000 | 1.0000 | 3.04e-05 |
| **29** | **0.0002** | **1.0000** | **0.0000** | **1.0000** | **2.08e-06** |
| 30 | 0.0002 | 1.0000 | 0.0000 | 1.0000 | 1.27e-06 |

Full table in `training_history_v2.json`.

**Checkpoint selection:** lowest validation loss → epoch 29. Because validation accuracy is
1.0000 from epoch 2 onward, the selection is effectively driven by fourth-decimal loss
differences. This is worth saying plainly to a supervisor: the choice of epoch 29 over
epoch 10 is not meaningful, and any epoch from ~5 onward would give the same classifier
behaviour. Train−val accuracy gap at the best epoch is **+0.0000** — no overfitting signal.

---

## 3. Performance

| Split | n | accuracy | loss | real acc | synth acc | mean \|logit\| |
|---|---|---|---|---|---|---|
| train | 1600 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 13.370 |
| val | 200 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 13.315 |
| test | 200 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 13.392 |
| **fresh hold-out** | **600** | **1.0000** | **0.0000** | **1.0000** | **1.0000** | — |

Test confusion matrix:

|  | predicted real | predicted synth |
|---|---|---|
| **actual real (Cityscapes)** | 100 | 0 |
| **actual synth (GTA5)** | 0 | 100 |

Misclassified test images: **0**.

The fresh hold-out is 300 Cityscapes + 300 GTA5 images that appear in **no** split — drawn
from the 4000 Cityscapes and 1500 GTA5 files left over after `splits.json`. Generalisation
gap versus test: **+0.0000**. This rules out memorisation as an explanation for the perfect
test score. Per-sample results in `per_sample_holdout.csv`.

---

## 4. Decision confidence — the reason this retraining mattered

| | v1 (at 224) | v2 |
|---|---|---|
| mean \|logit\| | 0.538 | **13.392** |
| logit range | −0.90 … +1.24 | −16.21 … +17.31 |
| mean P(predicted class) | ≈0.63 | **1.0000** (min 0.9997) |
| fraction of test images with P > 0.9 | ~0 % | **100 %** |

v1's probabilities never left a narrow band around 0.5–0.65. That is precisely why its
insertion/deletion curves were flat and Grad-CAM was almost indistinguishable from a random
baseline — there was no dynamic range for the curves to move through. v2 gives a clean
bimodal logit distribution with a wide margin (see the figure), which is a precondition for
the faithfulness tests to be informative at all.

---

## 5. Shortcut analysis

This section answers "is the classifier learning something worth explaining, or exploiting a
trivial cue?" It matters more than the accuracy numbers.

### 5.1 The alarm

Single low-level statistics of the crop separate the domains almost perfectly on their own:

| feature | AUC alone | corr. with model logit |
|---|---|---|
| b_mean | 0.959 | 0.807 |
| r_mean | 0.950 | 0.827 |
| luminance | 0.944 | 0.808 |
| g_mean | 0.925 | 0.772 |
| contrast_std | 0.837 | 0.578 |
| sat_white_frac | 0.209 | −0.288 |

And a logistic regression on those six numbers alone reaches **97.5 % test accuracy**.
So the *task* is nearly solvable by colour. The open question is whether the *model* solves
it that way.

### 5.2 The correlations are label-induced, not causal

A correlation of 0.83 between a feature and the logit proves nothing on its own: any
feature that tracks the label will correlate with a logit that also tracks the label.
Computing the correlation **within each domain separately** removes that:

| feature | overall r | r within real | r within synth |
|---|---|---|---|
| b_mean | 0.807 | 0.149 | −0.123 |
| r_mean | 0.827 | 0.128 | −0.084 |
| luminance | 0.808 | 0.138 | −0.107 |
| contrast_std | 0.578 | 0.080 | −0.016 |

Largest within-domain |r| across all six features: **0.149**. A colour-driven model would
show strong within-domain correlation — brighter real images would get more
"synthetic-like" logits. It does not happen.

### 5.3 Ablations — remove one cue at a time and re-test

| condition | what it removes | test acc | mean \|logit\| |
|---|---|---|---|
| original | nothing | 1.0000 | 13.39 |
| grayscale | all colour | **1.0000** | 9.63 |
| channel standardised | global colour statistics | **1.0000** | 10.07 |
| high-pass | colour + coarse layout, keeps texture | **1.0000** | 9.89 |
| downsample to 32×32 | everything finer than 32×32 | **1.0000** | 9.01 |
| blur σ=8 (kernel 21) | most texture | 0.9950 | 6.09 |
| **blur σ=16 (untruncated)** | texture and all but the coarsest structure | **0.5900** | 2.95 |

### 5.4 What this means

**The classifier is not a colour detector.** Accuracy is completely unaffected by removing
all colour, and within-domain correlations are ≈0.

**The domain gap is redundantly encoded.** Fine texture alone is sufficient (high-pass:
100 %). Structure at 32×32 alone is sufficient (100 %). Colour alone is nearly sufficient
(97.5 % by logistic regression). No single cue is necessary; several are individually
enough.

**There is a floor.** Only when the σ=16 low-pass removes everything above roughly 2 cycles
per image does performance collapse to 59 %, near chance. So the evidence lives across a
broad band of spatial frequencies rather than in one place.

**Consequence for the xAI stage, to be carried forward as a stated limitation:** when
several independent cues each suffice, an attribution map shows where the model *did* look,
not where it *had* to look. The Domain Gap Score therefore measures how the evidence the
model actually used is distributed, not a unique physical location of the domain gap. This
does not invalidate the approach, but it must be stated rather than discovered by the
examiner.

**Also worth reporting honestly:** Cityscapes and GTA5 are trivially separable — 97.5 % from
six numbers. The 100 % accuracy is a property of this dataset pair, not evidence of a
sophisticated model.

---

## 6. Comparison with the v1 model (preserved, untouched)

| | v1 | v2 |
|---|---|---|
| checkpoint | `best_model.pt` | `outputs/v2/best_model_v2.pt` |
| effective LR | 0 → 1e-6 | 1e-4 → 1.27e-6 |
| train acc (final) | 0.855 | 1.0000 |
| val acc | 1.0000 (at 512 crop) | 1.0000 |
| test acc | 1.0000 at 512 / **0.9850 at 224** | 1.0000 |
| test loss | 0.5198 | 0.0000 |
| mean \|logit\| | 0.538 | 13.392 |
| fresh hold-out | never measured | 1.0000 on 600 images |
| preprocessing | 224 crop, 2.4 % of image | resize + crop, full vertical extent |
| classes per image (mask) | 5.7 mean, min 1 | 10.8 mean, min 7 |
| images containing sky | 0/20 | 17/20 |

v1 files are unchanged: `best_model.pt`, `test_results.json`, `training_history.json`,
`splits.json`, and every file under `outputs/results/` and `outputs/figures/` except the
new `v2_classifier/` directory.

---

## 7. Open issues carried to the next phase

1. **Epoch selection is not meaningful** — validation accuracy is saturated from epoch 2, so
   "best epoch 29" is a fourth-decimal artefact. Report it as such.
2. **Redundant cues** (§5.4) must be a stated limitation of the DGS interpretation.
3. **The dataset pair is trivially separable** (97.5 % from six colour statistics).
4. `utils/preprocessing.py` still holds the **old** 224-centre-crop geometry and is imported
   by every existing xAI script. It must be repointed at `preprocess_v2.py` before any
   attribution work, or the v2 model will be explained on v1 geometry — a repeat of DEF-1.

---

## 8. Traceability

| Artefact | File |
|---|---|
| checkpoint | `outputs/v2/best_model_v2.pt` (epoch 29) |
| full configuration | `outputs/v2/run_config.json` |
| per-epoch curves | `outputs/v2/training_history_v2.json` |
| per-step learning rate (1500 steps) | `outputs/v2/lr_schedule_realised.json` |
| test / val metrics | `outputs/v2/test_results_v2.json` |
| per-sample predictions | `outputs/v2/per_sample_{val,test,holdout}.csv` |
| validation report data | `outputs/v2/validation_report_v2.json` |
| shortcut analysis data | `outputs/v2/shortcut_probe_v2.json` |
| figure | `outputs/figures/v2_classifier/classifier_v2_validation.png` |
| training script | `scripts/train_v2.py` |
| preprocessing (single source of truth) | `scripts/preprocess_v2.py` |
| split resolution | `scripts/data_v2.py` |
| pre-training checks (22, all pass) | `scripts/checks_v2.py` |
| validation script | `scripts/validate_v2.py` |
| shortcut probes | `scripts/shortcut_probe_v2.py` |
| input splits | `splits.json` (unchanged from v1) |

Commands:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python scripts/checks_v2.py
KMP_DUPLICATE_LIB_OK=TRUE python scripts/train_v2.py
KMP_DUPLICATE_LIB_OK=TRUE python scripts/validate_v2.py
KMP_DUPLICATE_LIB_OK=TRUE python scripts/shortcut_probe_v2.py
```
