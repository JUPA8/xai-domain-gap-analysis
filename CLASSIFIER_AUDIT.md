# Classifier Pipeline Audit (Phase 2)

Date: 2026-08-11
Scope: dataset loading → preprocessing → splits → architecture → training → checkpoint
selection → evaluation → logit computation.
Status: **audit complete, nothing changed.** Awaiting approval of the corrected
configuration before retraining.

Environment used for the audit: `/opt/anaconda3/envs/ki/bin/python`, torch 2.8.0,
torchvision 0.23.0 (matches the environment named in the report).

---

## 1. Verified correct — do not change

These were checked against the actual files and need no modification.

| Item | Evidence |
|---|---|
| **No leakage between splits** | `splits.json` holds 2000 path entries and 2000 unique paths; train/val/test are disjoint. |
| **Class balance** | 800/800 train, 100/100 val, 100/100 test. Confirmed by counting labels. |
| **Label convention** | `0 = Cityscapes (real)`, `1 = GTA5 (synthetic)`, set in `dataset.py:255` and used consistently in `evaluate.py:136`. Verified against the actual paths in every split. |
| **Single-logit head** | `Linear(512→512) → ReLU → Dropout → Linear(512→1)`; checkpoint state dict confirms shapes `classifier.1.weight (512,512)`, `classifier.4.weight (1,512)`. `backbone.fc` removed. 11 449 301 parameters. |
| **Loss** | `BCEWithLogitsLoss` — correct for a single logit. Sign convention (positive ⇒ synthetic) follows from the label convention, not from an assumption. |
| **Checkpoint selection** | Lowest validation loss. Checkpoint stores `epoch = 19` (0-based) ⇒ epoch 20; `argmin(val_loss)` over the stored history is also epoch 20. Consistent. Early stopping never triggered (20 = `max_epochs`). |
| **Normalization** | ImageNet mean/std, identical for both domains, identical in training and in `utils/preprocessing.py`. |
| **All data present locally** | Every one of the 2000 images in `splits.json` exists on this machine (1000 Cityscapes, 1000 GTA5). **The original run can be reproduced locally — no HPC dependency.** |
| **GTA5 image/label integrity** | All 2500 GTA5 images are 1914×1052; all 2500 labels match their image size exactly; 0 mismatches, 0 missing. |
| **Centre-crop offset parity** | For 2048×1024 and 1914×1052, `TF.center_crop`'s `int(round((d-c)/2))` and the mask code's `(d-c)//2` give identical offsets. Image and mask crops are pixel-aligned. |

Also worth recording: the classifier's Cityscapes pool spans **27 cities** drawn from all
three official Cityscapes splits (586 train / 314 test / 100 val). The xAI analysis samples
only from `leftImg8bit/train/` (18 cities). Not a defect, but the two samples are not drawn
from the same pool, and that should be stated in the report.

---

## 2. Confirmed defects

Each defect below is stated with the evidence that proves it, why it is scientifically
wrong, and whether it can affect the Grad-CAM / DGS results downstream.

### DEF-1 — Validation and test ran at a 512×512 crop, all xAI runs at 224×224

**Evidence.** `train.py` overrides `config.data.crop_size = 224` but never touches
`config.data.val_crop_size`, which keeps its dataclass default of **512**
(`config.py:29`). `dataset.py:344` and `dataset.py:356` build the val and test datasets
with `crop_size=config.data.val_crop_size`. `config.json` does not record `val_crop_size`,
so the setting is invisible in the saved configuration.

Proven by re-running the stored checkpoint over the original test split:

| Split | Crop | Accuracy | Loss |
|---|---|---|---|
| test | **512** | **1.0000** | **0.5198** |
| test | 224 | 0.9850 | 0.4670 |
| val | **512** | **1.0000** | **0.5272** |
| val | 224 | 0.9850 | 0.4685 |

The 512 numbers reproduce `test_results.json` (`accuracy 1.0`, `loss 0.5198560857772827`)
and the checkpoint's stored `val_loss` (`0.5271893978118897`) to four decimal places. This
is not an inference — it is an exact reproduction.

**Why this is wrong.** The headline metric describes a model evaluated on an input
distribution that is never used again. Training used 224 random crops; all attribution work
uses 224 centre crops; only the reported metric used 512. The claim "100 % test accuracy,
therefore the domains are separable and the classifier's attention is meaningful" rests on a
measurement of a different configuration than the one being explained.

**Downstream impact.** The attribution maps themselves are unaffected — they were computed
at 224 with these weights. What is affected is the **premise** of the whole study. At the
resolution actually explained, the model makes 3 errors in 200. The correct statement is
98.5 %, not 100 %.

---

### DEF-2 — The learning rate was ~0 to 1×10⁻⁶ for the entire run, never the configured 1×10⁻⁴

**Evidence.** `trainer.py:190` computes

```python
param_group["lr"] = param_group["lr"] * warmup_factor / max(warmup_factor, 1e-8)
```

At the first optimizer step `warmup_factor = 0`, so the expression evaluates to
`lr * 0 / 1e-8 = 0`. The learning rate becomes exactly zero and stays zero for the whole
warmup period. From epoch 2 the `CosineAnnealingLR` recursive update can only climb back
towards `eta_min = learning_rate * 0.01 = 1e-6`.

I simulated the schedule offline — no data, no GPU, no model — and it reproduces
`training_history.json`'s `learning_rate` array **bit-for-bit**:

```
0.0, 0.0, 7.596123493895972e-09, 3.015368960704583e-08, ... , 1.0000000000000002e-06
```

**Why this is wrong.** The reported configuration (`learning_rate: 0.0001` in
`config.json`, "AdamW with cosine schedule" in the report) does not describe the run. The
effective peak LR was 100× smaller than the configured value, and the backbone group
(`lr_mult = 0.1`) was smaller still. The training curve is the signature of this: train
accuracy sits at 0.51–0.55 for ten epochs before slowly reaching 0.855, and validation loss
only falls from 0.696 to 0.527 in twenty epochs. **The model is undertrained, not
converged.**

**Downstream impact — this is the serious one.** Three consequences:

1. **Weak logits.** Mean |logit| is 0.54 at 224, so predicted-class probabilities live in a
   narrow band around 0.5–0.65. This is why the insertion/deletion curves in
   `outputs/figures/04_insertion_deletion/insertion_deletion.png` are nearly flat and
   Grad-CAM is barely distinguishable from the random baseline. The faithfulness validation
   is uninformative *because of this defect*, not because Grad-CAM fails.
2. **Features close to ImageNet initialisation.** With an effective LR of 1e-6 over 1000
   steps, the backbone moved very little from its pretrained weights. "Which regions made
   the model decide real vs synthetic" therefore partly reflects generic ImageNet features
   rather than learned domain-discriminative ones. This weakens the central claim of the
   project.
3. **Every DGS number inherits it.** Spatial DGS, semantic DGS and all N=100 results are
   computed from CAMs of this undertrained model. They are not *wrong arithmetic*, but they
   describe a model that never converged.

This defect alone justifies retraining.

---

### DEF-3 — Geometric augmentation fills with black, corrupting a large fraction of every training image

**Evidence.** `dataset.py:141–163` applies `TF.rotate`, `TF.affine` and `TF.perspective`
with the default `fill=0`, each with probability 0.5, and `RandomErasing` (fill 0) with
probability 0.5. Measured on a real 224 crop using the exact endpoint formula from the code,
over 200 random draws:

| Augmentation | Black area introduced |
|---|---|
| `perspective(distortion=0.2)` | mean **36.2 %**, range 19.6 – 54.6 % |
| `rotate(±10°)` | mean 3.8 %, max 7.3 % |
| `affine(scale 0.95–1.05)` | up to ~10 % |
| `RandomErasing` | ~5 %, fill value exactly `[0,0,0]` |

`P(at least one of rotate/affine/perspective fires) = 1 − 0.5³ = 0.875`.

**Why this is wrong.** Roughly seven of every eight training samples carried a hard black
geometric border, and the perspective transform alone blanked out about a third of the crop
on average. At inference no augmentation is applied, so the model was optimised on an input
distribution that differs substantially from the one it is evaluated and explained on. The
black regions are also a strong, trivially learnable structure competing with the actual
domain cue.

**Downstream impact.** Indirect but real: the feature statistics the CAMs are computed from
were shaped by inputs that do not occur at explanation time. Both domains are affected
equally, so this is *not* a domain shortcut — it does not fake the domain gap — but it does
degrade the quality of what the CAMs can show.

---

### DEF-4 — `WeightedRandomSampler` with replacement on an already balanced training set

**Evidence.** `dataset.py:366–392` computes inverse-frequency weights and samples with
`replacement=True`. The training set is 800/800, so all weights are equal and the sampler
degenerates to uniform sampling with replacement. Measured over one epoch (seed 42):
**1004 of 1600 images unique (62.7 %)**; 596 images never seen that epoch; one image drawn
7 times.

**Why this is wrong.** The class-imbalance correction is a no-op on balanced data, but the
`replacement=True` it brings along silently discards about 37 % of the training set every
epoch and over-weights others. With only 20 epochs and an effective LR of 1e-6, this
compounds DEF-2.

**Downstream impact.** Slower/weaker convergence only. No effect on the CAM computation
itself.

---

### DEF-5 — `config.json` does not record the configuration

**Evidence.** The saved `config.json` contains 15 fields. It omits `val_crop_size` (the
cause of DEF-1), `seed`, optimizer, `weight_decay`, `backbone_lr_multiplier`, scheduler
type, `warmup_epochs`, `gradient_clip_val`, and the entire augmentation policy.

**Why this is wrong.** The run cannot be reconstructed from its own artefacts. DEF-1 was
invisible precisely because the responsible parameter was not logged.

**Downstream impact.** Reproducibility only — but it is the reason two defects survived
this long.

---

### DEF-6 — Per-sample test predictions are computed but never saved

**Evidence.** `evaluate.py:101` builds a `per_sample` dict with paths, predictions, labels
and probabilities. `train.py:340` writes only `test_results["metrics"]` to
`test_results.json`.

**Why this is wrong.** The 100 % claim cannot be checked image-by-image without re-running.
There is no record of which images were near the decision boundary.

**Downstream impact.** Traceability. Directly relevant to the requirement that every number
be traceable to its source.

---

### DEF-7 — Latent crash in `evaluate.py` when a batch has size 1

**Evidence.** `evaluate.py:83`: `probabilities = torch.sigmoid(outputs).squeeze()`. For a
final batch of size 1 this squeezes `(1,1)` to a 0-dimensional tensor and the subsequent
`extend()` fails. With 200 samples and batch 32 the last batch is 8, so it does not fire
today — but any change to the sample count can trigger it.

**Why this is wrong.** `squeeze()` without a dimension argument is unsafe. `squeeze(1)` is
correct.

**Downstream impact.** None currently; a hazard once counts change.

---

### DEF-8 — `discover_images` is not recursive, so it cannot read the local Cityscapes layout

**Evidence.** `dataset.py:213` uses `directory.glob("*.png")`. On the HPC the Cityscapes
images sat in one flat directory; locally they are nested as
`leftImg8bit/{split}/{city}/*.png`.

**Why this is wrong.** Not a scientific defect, but it blocks local reproduction. Since all
2000 images are present locally, this is the only thing standing between us and an exactly
reproducible rerun.

**Downstream impact.** Reproducibility.

---

## 3. Not a defect, but the decision that shapes everything downstream

### The 224 centre crop sees ~2.4 % of the image

| Dataset | 224×224 crop | 512×512 crop |
|---|---|---|
| Cityscapes 2048×1024 | 2.39 % of image area | 12.50 % |
| GTA5 1914×1052 | 2.49 % of image area | 13.02 % |

A 224 crop taken from the vertical middle of a 1024/1052-pixel image is a texture patch, not
a scene. Measured over the exact 20-image xAI sample:

- **0 of 20** Cityscapes crops contain a single sky pixel; **5 of 20** GTA5 crops do.
- Crops contain between **1 and 12** semantic classes, and are dominated by `road`
  (one GTA5 crop contains *only* road).
- Class coverage differs sharply between domains, which is what drives the `n ≥ 5`
  stability filter in the semantic DGS.

This is the root cause of the "sky zone" error and of the semantic analysis being thin. It
is a **design decision, not a bug** — but it decides whether the project can answer its own
research question. A *semantically meaningful* domain gap score needs the semantic classes
to actually be present in what the model sees.

Three options, with the trade-off stated honestly:

| Option | What the model sees | Effect on semantic DGS | Risk |
|---|---|---|---|
| **A — keep 224 centre crop** | texture patch, ~2.4 % | stays thin and road-dominated | none new; but the semantic claim stays weak |
| **B — resize aspect-preserving to height 224, then centre-crop 224 wide** | full vertical extent (sky → hood), central ~50 % horizontally | all vertical strata present in every image; far richer per-class statistics | mild — some horizontal context lost |
| **C — resize whole image to 224×224** | entire scene | richest | **aspect ratios differ (2.000 vs 1.819)**, so squashing to square encodes a subtle domain cue — a possible shortcut |

**My recommendation: B.** It gives the semantic analysis real content, it keeps both domains
geometrically comparable, and it avoids the aspect-ratio shortcut in C. If you want the
contrast, A can be kept as a secondary "texture-only" condition — *texture-level gap vs
scene-level gap* is a genuinely interesting result rather than a limitation.

Whatever is chosen must be applied identically in three places: training, inference in
`utils/preprocessing.py`, and the label-mask loading in the semantic scripts (with
**nearest-neighbour** resampling for masks).

---

## 4. Proposed corrected configuration

Pending your approval. Deliberately conservative: fix what is broken, change nothing else,
so the new model stays comparable to the old one.

| Parameter | Current | Proposed | Reason |
|---|---|---|---|
| Splits | `splits.json`, seed 42 | **reuse `splits.json` unchanged** | all 2000 images are present locally; keeps the new run directly comparable and preserves the xAI-sample overlap analysis |
| Train preprocessing | random 224 crop | **decision pending (§3)** | — |
| Val/test preprocessing | centre **512** crop | **identical to training inference** | fixes DEF-1 |
| Backbone | ResNet18, ImageNet, fully trainable | unchanged | matches the report |
| Head | 512→512→ReLU→1, dropout 0.3/0.18 | unchanged | matches the report |
| Loss | `BCEWithLogitsLoss` | unchanged | correct |
| Optimizer | AdamW, wd 1e-4 | unchanged | correct |
| LR | configured 1e-4, **effective ~1e-6** | **1e-4 head / 1e-5 backbone, actually applied** | fixes DEF-2 |
| Warmup | broken `_warmup_lr` | **removed**; plain `CosineAnnealingLR` over all epochs | simplest correct fix; fewer moving parts than repairing it |
| Sampler | `WeightedRandomSampler(replacement=True)` | **plain `shuffle=True`** | fixes DEF-4; data is already balanced |
| Augmentation | hflip, rotate, affine, perspective, jitter, blur, erasing | **hflip + mild colour jitter + light blur only** | fixes DEF-3; removes all black-fill geometry. The domain cue is rendering/texture — geometric distortion with black fill corrupts it |
| Batch size | 32 | 32 | unchanged |
| Epochs | 20 | **30**, early stopping patience 7 on val loss | allows genuine convergence |
| Seed | 42 | 42, plus `worker_init_fn` and a seeded `DataLoader` generator | full determinism |
| Config logging | 15 fields | **complete `run_config.json`** with every parameter incl. augmentation | fixes DEF-5 |
| Eval output | metrics only | metrics **+ per-sample paths/labels/predictions/logits/probabilities** | fixes DEF-6 |
| `squeeze()` | unqualified | `squeeze(1)` | fixes DEF-7 |
| Image discovery | non-recursive glob | `rglob`, or an explicit path list from `splits.json` | fixes DEF-8 |
| AMP | on | **off for local MPS run** | AMP is CUDA-oriented; not needed at this scale |

**Where to run.** Locally. MPS is available on this machine and benchmarks at 0.41 s per
forward+backward of a batch of 32 (vs 1.22 s on CPU). At 50 batches/epoch, 30 epochs is
roughly 30–45 minutes including PNG decoding. No HPC access is required.

---

## 5. What retraining will invalidate

Everything downstream of the classifier must be regenerated. Nothing may be carried over.

- all Grad-CAM and multi-scale Grad-CAM maps, and every figure containing them
- the sanity check results (`multiscale_sanity.csv/json`)
- insertion/deletion curves and AUCs
- layer comparison, layer agreement, fusion contributions
- `pattern_analysis.csv` → spatial DGS (`DGS_cohen = 0.7776`)
- semantic overlap CSVs → semantic DGS (`SDGS_cohen = 0.6297`)
- robustness analysis
- the entire N=100 scale-up (`DGS 0.7470`, `SDGS 0.4963`)
- every number in `doc/main_context.tex`

The old values are not deleted — they move into `CORRECTION_LOG.md` as the "before" column,
so the correction itself is documented and defensible.

---

## 6. Verification checkpoint — decisions needed before retraining

1. **Preprocessing (§3): A, B or C?** This is the one decision that changes the scientific
   scope, not just the numbers.
2. **Reuse `splits.json` unchanged, or redraw with a larger sample?** Reuse keeps
   comparability; redrawing gives more data but breaks the comparison.
3. **Approve the corrected configuration in §4?**
4. **Keep the old model as a documented secondary condition, or replace it entirely?**
