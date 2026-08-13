# AI Usage Log (internal working log)

Purpose: a running record of where generative AI materially assisted this project.
`AI_DOCUMENTATION.md` (the file submitted with the repository) is derived from the
**VERIFIED** entries in this log. Nothing moves into `AI_DOCUMENTATION.md` until I have
personally checked the code or result and marked it VERIFIED here.

Status values:
- `NOT YET VERIFIED` — AI assisted, I have not yet re-derived / re-run / re-read it myself.
- `VERIFIED` — I can explain the algorithm and formulas, I traced every reported number to
  its source file, I reproduced the experiment, and I accept the result.
- `NEEDS USER CONFIRMATION` — the historical fact itself (tool, model, or scope) is not
  established from evidence and must be confirmed by me before it is written down anywhere.

> **Note on the development log.** `PROJECT_REBUILD_LOG.md`, referenced in places below,
> is a detailed record of the rebuild process. It is retained by the author but is not
> published with the repository, because it documents process rather than results. Every
> scientific result it refers to is published, in the report and in
> `outputs/results/RESULT_PROVENANCE.md`. It is available on request.

---

## Part 1 — Reconstructed history (from repository evidence, 2026-08-11)

These entries were reconstructed from git commit trailers and local Claude Code session
records. They are **evidence, not memory**. Where the evidence does not establish a fact,
the row says so instead of guessing.

### Evidence sources used

| Source | What it proves |
|---|---|
| `git log` trailers `Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>` | Claude Code was used on commits `be5c010` (2026-05-02) and `5e3f461` (2026-05-17) |
| `~/.claude/projects/-Users-abdelrahmanahmed-Desktop-step1/*.jsonl` | Claude Code sessions on 2026-06-23 (model `claude-sonnet-4-6`) and 2026-08-11 (model `claude-opus-5`) |
| `~/.claude/history.jsonl` (5 entries, `project: .../step1`) | Additional Claude Code sessions on 2026-05-27/28 (session `7a17d2ba`) and 2026-06-03/04 (session `80b9dbbc`); transcripts no longer on disk |

---

### 2026-05-02 — commit `be5c010` "Initial commit: Step 1 classifier + Step B Grad-CAM smoke test"

- **Files:** `config.py`, `dataset.py`, `model.py`, `train.py`, `trainer.py`, `evaluate.py`
  (later moved to `scripts/`), `utils/preprocessing.py`, `xai/gradcam.py`, `README.md`,
  `experiment_log.md`, `.gitignore`
- **AI-assisted task:** unclear from the commit alone — the trailer proves involvement but
  not scope. See "Items requiring confirmation" C1.
- **Tool/model:** Claude Code — Claude Sonnet 4.6 (Anthropic) *(from commit trailer)*
- **What changed:** initial training pipeline and first Grad-CAM implementation
- **Still to verify personally:** everything in `scripts/`; in particular the two defects
  found on 2026-08-11 (`val_crop_size` never overridden; `_warmup_lr` zeroing the LR)
- **STATUS: NEEDS USER CONFIRMATION** (scope), then NOT YET VERIFIED

### 2026-05-02 — commit `2ea6be8` "Steps C–E: xAI implementation, optimization, and validation"

- **Files:** `xai/sanity_checks.py`, `xai/insertion_deletion.py`, `xai/integrated_gradients.py`,
  `xai/scorecam.py`, `xai/gradcam_qualitative.py`
- **Tool/model:** **no `Co-Authored-By` trailer on this commit.** Absence of a trailer is not
  proof that AI was not used. See C2.
- **STATUS: NEEDS USER CONFIRMATION**

### 2026-05-17 — commit `5e3f461` "Re-evaluation phase: multi-scale Grad-CAM + codebase cleanup"

- **Files:** `xai/multiscale_gradcam.py` (new), edits to `gradcam.py`, `sanity_checks.py`,
  `insertion_deletion.py`, `scorecam.py`, `integrated_gradients.py`, `README.md`,
  `experiment_log.md`
- **AI-assisted task:** implementing the layer2+3+4 fused Grad-CAM in a single
  forward/backward pass, plus comment/style cleanup across the xAI files
  *(scope inferred from the commit message body, which lists these changes)*
- **Tool/model:** Claude Code — Claude Sonnet 4.6 (Anthropic) *(from commit trailer)*
- **Still to verify personally:** that the fusion order (ReLU → upsample → max-normalise →
  mean/3 → max-normalise) is what I intend, and that equal 1/3 weights are defensible
- **STATUS: NOT YET VERIFIED**

### 2026-05-27/28 and 2026-06-03/04 — Claude Code sessions (transcripts no longer on disk)

- **Evidence:** `~/.claude/history.jsonl` records 5 prompts with `project: .../step1`,
  sessions `7a17d2ba` and `80b9dbbc`. One preserved prompt reads *"Read the entire
  repository first before changing anything… First summarize: current pipeline, validated
  methods/results, current DGS status, pending work, possible inconsistencies."*
- **Scope of any code changes:** not recoverable from the remaining records.
- **Tool/model:** Claude Code — model not recorded in `history.jsonl`. See C3.
- **STATUS: NEEDS USER CONFIRMATION**

### 2026-06-14 — commit `654f5d5` "Phase 4"

- **Files:** the entire `xai/analysis/` tree (`pattern_analysis.py`, `dgs.py`, `dgs_final.py`,
  `semantic_overlap.py`, `semantic_overlap_gta5.py`, `semantic_dgs.py`,
  `fusion_contributions.py`, `robustness_analysis.py`), `xai/evaluation/layer_comparison.py`,
  `layer_agreement.py`, `multiscale_sanity.py`, the `scripts/` reorganisation, all LaTeX
  table fragments, `PROJECT_WALKTHROUGH.md`
- **Tool/model:** **no `Co-Authored-By` trailer.** See C2.
- **STATUS: NEEDS USER CONFIRMATION**

### 2026-06-23 — Claude Code session `0d4896e2`

- **Evidence:** session transcript on disk, model field `claude-sonnet-4-6`, 09:02–10:02 UTC.
- **Files with the same date stamp:** `REBUILD_AUDIT.md`, `outputs/results/result_traceability.md`,
  `outputs/results/TABLE_VERIFICATION.md`, `outputs/figures/FIGURE_VERIFICATION.md`,
  `PROJECT_DEFENSE.md`, `MEETING_CHEAT_SHEET.md`, `FINAL_MEETING_SCRIPT.md`,
  `outputs/results/N20_vs_N100_comparison.md`, and the five `*_N100.py` scripts
  (all created 2026-06-23, none committed)
- **AI-assisted task:** audit/verification documents and the N=100 scale-up scripts
  *(inferred from matching timestamps — see C4 for the part that needs confirming)*
- **Tool/model:** Claude Code — Claude Sonnet 4.6 (Anthropic)
- **Still to verify personally:** the N=100 scripts and every claim in those audit documents
  (several are already known to be wrong — e.g. the "sky zone" interpretation)
- **STATUS: NOT YET VERIFIED**

---

## Part 2 — Current rebuild (append one entry per component, newest last)

### 2026-08-11 — Phase 0/1 repository audit

- **File / section:** whole repository (read-only); no files modified
- **AI-assisted task:** reconstructing the implemented pipeline from source, tracing every
  reported number to its generating script, and identifying defects
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **What changed:** nothing on disk. Findings produced:
  1. `val_crop_size` is never overridden in `train.py`, so val/test ran at a **512×512**
     centre crop while all xAI runs at **224×224**
  2. `_warmup_lr` sets the learning rate to exactly 0 at step 0; the effective LR was
     ~0–1e-6, never the configured 1e-4 — **reproduced bit-for-bit offline against
     `training_history.json`**
  3. `generate_tables.py` and `report_figures.py` both read
     `archive/legacy_v1/outputs/results/json/semantic_overlap_cityscapes_spatial.json`, which exists only in
     `archive/legacy_v1/archive_unused/` and has no generating script — both scripts currently crash
  4. the "sky zone" label is wrong: **0/20** Cityscapes crops and **5/20** GTA5 crops
     contain any sky pixel
  5. spatial DGS uses the fused multi-scale CAM, semantic DGS uses single-layer layer3,
     while both table captions say "layer3"
  6. a re-run of `dgs_final.py` overwrote the merged `dgs_final.json`, deleting its
     `semantic_dgs` section
  7. GTA5 label handling is **correct** (palette index = Cityscapes labelId, no
     interpolation, crop offsets match `TF.center_crop`); classifier splits have **no leakage**
- **Still to verify personally:** I need to re-read `trainer.py:179` and `config.py:29` and
  satisfy myself that findings 1 and 2 are real before they go into the report
- **STATUS: NOT YET VERIFIED**

### 2026-08-11 — Corrected training pipeline (v2)

- **File / section:** `scripts/preprocess_v2.py`, `scripts/data_v2.py`, `scripts/train_v2.py`,
  `scripts/checks_v2.py`, `scripts/validate_v2.py` (all new)
- **AI-assisted task:** implementing the corrected classifier pipeline agreed at the
  Phase 2 checkpoint — option-B preprocessing, the LR fix, reduced augmentation, full
  config logging, per-sample outputs — plus the pre-training check suite and the
  post-training validation script.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **What changed:** five new scripts. No existing scientific code was modified; the v1
  training path is untouched so the before-state stays reconstructable.
- **Two measurement-driven corrections made during implementation** (both worth
  remembering, because in each case the first answer was wrong):
  1. Colour jitter was first narrowed from ±20% to ±10% because ±20% clipped darks to
     pure black on GTA5 only. A fuller measurement then showed the raw crops already
     differ by **+1.49 pp in saturated-white area** (real 1.62%, synth 0.13%) and that
     jitter *shrinks* that gap to +0.39 pp. So jitter suppresses a pre-existing
     low-level shortcut rather than creating one. ±10% was kept (it removes the black
     clipping and still removes most of the shortcut), but the stated reason changed.
  2. Two of the pre-training checks were themselves wrong and had to be fixed: the LR
     check demanded that cosine reach `eta_min` one step too early, and the
     constant-fill check compared pixel positions between augmented and raw images,
     which measures the horizontal flip rather than the augmentation. The second is
     now flip-invariant (it compares saturated *area*).
- **Still to verify personally:** I must read `preprocess_v2.py` and confirm the option-B
  geometry matches what I approved; re-run `checks_v2.py` myself; and satisfy myself that
  the ±10% jitter decision is right given the measurements above.
- **STATUS: NOT YET VERIFIED**

### 2026-08-11 — Classifier retraining and validation (v2)

- **File / section:** `outputs/v2/*`, `scripts/shortcut_probe_v2.py`,
  `CLASSIFIER_VALIDATION_V2.md`
- **AI-assisted task:** running the corrected training, then designing and running the
  validation and shortcut analysis, and writing the validation report.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **What changed:** trained model at `outputs/v2/best_model_v2.pt` (30 epochs, 36.4 min,
  best epoch 29). 100% on train/val/test and on a 600-image fresh hold-out.
  Mean |logit| 13.39 vs 0.54 in v1.
- **One interpretation I had to correct mid-analysis:** the first shortcut probe showed
  colour statistics with AUC up to 0.959 and correlation 0.83 with the model logit, which
  looks like a colour shortcut. It is not — that correlation is induced by the label.
  Within-domain correlation is ≤0.149, and accuracy is unchanged by grayscale conversion
  and by channel standardisation. The first blur ablation was also too weak (kernel 21
  truncated a σ=8 Gaussian) and had to be redone with an untruncated σ=16 kernel before
  its conclusion was valid.
- **Still to verify personally:** I need to re-run `validate_v2.py` and
  `shortcut_probe_v2.py` myself, read the ablation definitions in `shortcut_probe_v2.py`,
  and satisfy myself that I can explain (a) why within-domain correlation is the right
  test and (b) what the σ=16 collapse to 59% means, before any of this enters the report.
- **STATUS: NOT YET VERIFIED**

### 2026-08-11 — Phase A: freeze and document the corrected classifier

- **File / section:** `PROJECT_REBUILD_LOG.md`, `outputs/results/RESULT_PROVENANCE.md` (both new)
- **AI-assisted task:** verifying the v2 artefacts against each other rather than against the
  conversation, then writing the rebuild log and the provenance registry from that evidence.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the cross-check design and drafted both documents.
  *CODE EXECUTED* the verification. *RESULT OBSERVED* from the artefacts themselves.
  *STUDENT DECISION* still required on whether these documents may be relied upon.
- **What changed:** two documents created. No code or result was modified. Verification run:
  sha256 of all 11 v2 artefacts; checkpoint metadata read from the `.pt`; 1500 recorded LR
  steps = 30 epochs × 50 batches; per-epoch LR matches the per-step record for all 30 epochs;
  checkpoint `val_loss` matches the history value to 1e-12; best epoch agrees across three
  independent files; all metrics recomputed from the per-sample CSVs and matched; per-sample
  paths match `splits.json` in set *and* order; hold-out overlap with any split = 0/600; and
  the checkpoint re-run reproduces stored logits to 7.63e-06 (CPU vs MPS float noise), which
  rules out checkpoint mixing.
- **Two details this verification corrected in my own earlier reporting:** the losses are
  ~1e-5, not the `0.0000` the console printed, and the v2 checkpoint stores no
  `optimizer_state_dict`, so training can be re-run but not resumed.
- **Still to verify personally:** read both documents against the source files and confirm I
  can defend the "best epoch 29 is not meaningful" and "redundant cues" statements.
- **STATUS: NOT YET VERIFIED**

### 2026-08-11 — Phase B: downstream dependency audit

- **File / section:** `outputs/results/DOWNSTREAM_REBUILD_CHECKLIST.md` (new);
  read-only inspection of all 21 downstream components
- **AI-assisted task:** designing and running a mechanical extraction of checkpoint,
  preprocessing import, sample definition, layer, inputs and outputs from every script, then
  writing the dependency checklist.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the audit structure and drafted the checklist.
  *CODE EXECUTED* the regex extraction over the sources and the numerical comparison of the
  three `DGS_snr` formulas. *RESULT OBSERVED* from the files. *STUDENT DECISION* pending on
  the KEEP/REMOVE calls flagged for Phase G and J.
- **What changed:** one document created; no scientific result modified. Established that
  17 of 17 attribution scripts use the v1 checkpoint and v1 geometry, 2 scripts crash, and
  `DGS_snr` has two conflicting implementations.
- **Correction produced by execution evidence:** `REBUILD_AUDIT.md`'s "RISK 1 (CRITICAL)"
  claim that the report's `DGS_snr` equation does not match the code is **false** — the
  equation matches `dgs_final.py` and yields the reported 0.402. The 0.121 figure comes from
  the obsolete `dgs.py`. This was verified by computing all three candidate formulas against
  `dgs_final.json`, not by reading the documents.
- **Still to verify personally:** the per-component KEEP/REGENERATE calls, and the two
  decisions deferred to Phases G and J.
- **STATUS: NOT YET VERIFIED**

### 2026-08-11 — Phase C: preprocessing compatibility

- **File / section:** `scripts/checks_preprocessing_v2.py` (new);
  `outputs/v2/preprocessing_checks_v2.json`;
  `outputs/figures/v2_preprocessing/preprocessing_alignment.png`
- **AI-assisted task:** designing and implementing 44 regression tests for the V2 geometry,
  including an objective mask-alignment proof and an AST guard against V1 imports.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the shift-based alignment test and the AST guard.
  *CODE EXECUTED* all 44 tests. *RESULT OBSERVED* — all pass. *STUDENT DECISION* pending on
  whether the alignment argument is one I can defend.
- **What changed:** `utils/preprocessing.py` was **not** modified. New checker added.
- **A failure that turned out to be a dataset property, not a bug:** the alignment test
  failed on `berlin_000210_000019`. Investigating rather than loosening the test showed that
  Cityscapes withholds test-split annotations — those gtFine masks are 100% void (train
  10.4% void / 12.3 classes, val 13.8% / 13.1, test 100% / 0.0). **314 of the classifier's
  1000 Cityscapes images have no usable semantic labels**, which constrains the Phase L
  sample. Now a permanent check.
- **Two defects in my own tests, fixed and recorded:** the guard listed the checker itself
  (which imports V1 deliberately), and `np.roll` wrap-around manufactured a false boundary
  band at the seam.
- **Still to verify personally:** read `preprocess_v2.py` and the checker; confirm the
  alignment argument; confirm the train/val-only constraint for semantic work.
- **STATUS: NOT YET VERIFIED**

### 2026-08-11 — Phase D: logit traceability

- **File / section:** `scripts/logit_trace_v2.py` (new), `outputs/v2/logit_trace_v2.json`,
  `outputs/v2/LOGIT_TRACE_EXPLANATION.md`
- **AI-assisted task:** deriving the output convention from the implementation, building
  reproducible worked examples, and generating the defence-ready explanation from the
  computed values rather than by typing them.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the verification design. *CODE EXECUTED* the checks.
  *RESULT OBSERVED* — sign convention holds for 200/200 test images. *STUDENT DECISION*
  required before this enters the report.
- **One defect in my own test, fixed and recorded:** the float64 hand-check tolerance was
  1e-9, but the model computes sigmoid in float32 where spacing near saturation is ~6e-8;
  the observed difference was 1.41e-09. Tolerance corrected to 1e-6 with justification.
- **Verified claim that I had first written without checking:** I asserted in the rebuild log
  that old figure logits do not reproduce under V2. I then computed it —
  `aachen_000000_000019` gives −0.5053 under V1+V1 (reproducing the old annotation exactly),
  −12.6244 under V2+V2, and −11.5274 under V2+V1. The claim held, but it was verified only
  after being written.
- **Still to verify personally:** the sign-convention derivation and the worked examples.
- **STATUS: NOT YET VERIFIED**

### 2026-08-11 — Phases E–F: Grad-CAM audit, extraction and figures

- **File / section:** `xai/v2/gradcam_v2.py`, `scripts/audit_gradcam_v2.py`,
  `build_sample_v2.py`, `extract_gradcam_v2.py`, `analyze_gradcam_v2.py`,
  `figures_gradcam_v2.py`, `probe_egovehicle_v2.py`;
  `outputs/v2/attributions/gradcam/`; `outputs/figures/v2_gradcam/`
- **AI-assisted task:** re-deriving the Grad-CAM target score for a one-logit model,
  implementing Grad-CAM against the V2 classifier, designing the verification (independent
  reference implementation and a finite-difference check on alpha_k), building the
  deterministic multi-city sample, running the N=100+100 extraction, and designing figures
  with selection rules fixed before any map was viewed.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the finite-difference validation of alpha_k, the
  sampling scheme, and the figure selection rules. *CODE EXECUTED* the audit, the
  extraction and the ego-vehicle probe. *RESULT OBSERVED* — reference agreement 0.00e+00,
  finite-difference error <0.5 %, 200/200 predictions correct. *STUDENT DECISION* required
  on how the ego-vehicle finding should affect the DGS design.
- **What changed:** first trusted V2 attribution dataset created. No V1 file modified.
- **Finding that needs a research decision:** the Cityscapes ego-vehicle bonnet (labelId 1,
  6.8 % of the crop, present in 100/100 images) receives **1.94x** its area share of
  attention at layer3 — but occluding it entirely leaves test accuracy at **1.0000**
  (confidence 13.39 -> 9.38). A measurable dataset-artefact component that is not
  determinative.
- **A descriptive label of mine that was wrong and was corrected:** I first classified maps
  as "border-dominated" at >40 % mass in a 22 px frame, without noting that the frame is
  35.4 % of the pixel area — so the threshold was barely above proportional. Replaced by a
  ratio to area share.
- **Still to verify personally:** the Grad-CAM derivation and the finite-difference argument;
  the sampling decisions; and whether I accept the ego-vehicle interpretation.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — Phase H part 1 and HPC migration

- **File / section:** `scripts/sanity_checks_v2.py`, `preflight_hpc.py`,
  `xai/v2/methods_v2.py`, `outputs/v2/hpc/` (2 SLURM jobs + runbook),
  `outputs/v2/validation/`
- **AI-assisted task:** implementing the cascading-randomization harness, diagnosing a bug
  in my own ScoreCAM implementation, adding device support, per-image checkpointing and a
  configuration fingerprint, proving batching equivalence, and preparing the HPC package.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the degenerate-map flag, the fingerprint-guarded
  resume, and the equivalence tests. *CODE EXECUTED* the Grad-CAM sanity run (N=100),
  the pre-flight, and the resume verification. *RESULT OBSERVED* — Grad-CAM PASS with and
  without degenerate rows. *STUDENT DECISION* — Phase G deliberately left open.
- **Two errors of mine, both caught by execution evidence rather than review:**
  1. ScoreCAM channel weights referenced the full image instead of a baseline, collapsing
     the CAM to zero; the apparent PASS was 771/1000 degenerate maps. Corrected, old
     artefacts retained as `INVALID_*`.
  2. The batching equivalence check asserted on raw tensor values at 1e-4 tolerance and
     failed at 7e-4. Investigation showed pure float32 summation order (float64 agreement
     8.8e-16, bit-identical at batch=1). The criterion was wrong, not the code — it now
     asserts on the rank ordering the experiment actually reports.
- **Still to verify personally:** the ScoreCAM baseline definition against Wang et al.;
  the acceptance criterion; and that I accept batching as scientifically neutral.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — HPC transfer plan (no experiment run)

- **File / section:** `outputs/v2/hpc/transfer_files.txt`, `transfer_checksums.sha256`,
  `verify_transfer.py`
- **AI-assisted task:** resolving the transitive import closure with `ast`, extracting the
  exact image set from the manifest, determining what is *not* required, and generating the
  transfer list, checksums and post-transfer verification.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the substitution checks (city count, split
  composition, absence of `/test/` paths) that go beyond file counting. *CODE EXECUTED* the
  dependency trace, the manifest extraction and the verifier against the local source.
  *RESULT OBSERVED* — 213 files, 524.5 MB, 2.9 % of the project; verifier passes locally.
  *STUDENT DECISION* — the transfer and job submission are the student's to perform.
- **What changed:** three new files under `outputs/v2/hpc/`. No scientific result produced;
  no experiment executed.
- **Still to verify personally:** that the 200 images are the ones I intend, and that
  excluding masks is right for Phase H (`load_mask` is defined but never called there).
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — CUDA pre-flight failure: diagnosis and fixes

- **File / section:** `scripts/sanity_checks_v2.py` (`randomize`, `configure_backend`),
  `scripts/preflight_hpc.py`, `scripts/diagnose_ig_cuda.py` (new)
- **AI-assisted task:** diagnosing the CUDA generator crash, fixing it without losing
  cross-device reproducibility, proving the fix leaves earlier results bit-identical, and
  building a 2x2 diagnostic (reference|batched x CPU|CUDA) under four backend
  configurations to locate the IG discrepancy.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* generating random values on CPU and copying to the
  parameter, the TF32 hypothesis, and the downstream-rho drift criterion. *CODE EXECUTED*
  the bit-identity proof, the CPU float64 comparison, and the CPU pre-flight.
  *RESULT OBSERVED* — float64 agreement exactly 0.000e+00; old vs new randomization
  bit-identical at all five stages. *STUDENT DECISION* — the CUDA diagnostic and pre-flight
  must be run on the cluster before anything is concluded.
- **A correction to my own earlier claim:** I had described the two branches of the old
  `randomize()` as a portability hazard producing different values. Tested: they are
  **bit-identical**, because fan-in kaiming with ReLU gain is exactly
  `randn * sqrt(2/fan_in)` drawn in the same generator order.
- **Still to verify personally:** whether disabling TF32 is the right scientific choice, and
  whether the remaining CUDA difference (once measured) is negligible for the reported rho.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — HPC job finalisation

- **File / section:** `outputs/v2/hpc/sanity_scorecam.sbatch`, `sanity_ig.sbatch`,
  `HPC_RUNBOOK.md`
- **AI-assisted task:** inserting the student's real cluster configuration into both SLURM
  jobs and verifying by diff that only the intended fields differ between them.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* nothing scientific here; this is configuration.
  *CODE EXECUTED* the diff check confirming the two jobs share an identical scientific
  configuration. *RESULT OBSERVED* — differences limited to job name, wall time, log names,
  method, batch size and tag. *STUDENT DECISION* — submission is the student's action.
- **What changed:** cluster values filled in; no scientific parameter altered.
- **Still to verify personally:** that the account, partition and GPU-type strings are the
  ones my cluster expects, and that the venv activates inside a batch job.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — Phase H post-run audit and Phase G decision

- **File / section:** `outputs/v2/validation/*`, `scripts/figure_sanity_v2.py`,
  `outputs/figures/v2_validation/fig_sanity_method_comparison.{png,json}`
- **AI-assisted task:** auditing the returned HPC artefacts against their own files,
  reconciling partial and final outputs, auditing degenerate maps at every stage, reading
  the CUDA diagnosis, producing the comparison figure, and drafting the Phase G decision.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the degenerate-map panel and the both-accountings
  reporting. *CODE EXECUTED* the integrity audit (fingerprints, partial-vs-final row
  equality, NaN scan) and the figure. *RESULT OBSERVED* — 200/200 for both jobs, per-row
  values identical between partial and final, zero NaN, TF32 identified as the backend cause
  by direct toggling. *STUDENT DECISION* — the Phase G roles, and whether to accept the
  deferral of PRIMARY to Phase I.
- **What changed:** no scientific parameter; documentation and one figure.
- **Still to verify personally:** the acceptance criterion as applied; whether ScoreCAM's
  34% degenerate rate and narrow margin are acceptable; and the IG exclusion.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — Phase I implementation validation

- **File / section:** `xai/v2/insertion_deletion_v2.py`,
  `scripts/test_insertion_deletion_v2.py`, `scripts/run_insertion_deletion_v2.py`
- **AI-assisted task:** specifying the insertion/deletion protocol in advance, implementing
  it, and building engineering tests against a synthetic scorer with known ground truth.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the zero-baseline justification, seeded tie-breaking,
  the exact step arithmetic, and pre-declaring the class score as a secondary metric.
  *CODE EXECUTED* the engineering tests and the benchmark. *RESULT OBSERVED* — synthetic
  direction exactly symmetric; probability curve 87.6% saturated. *STUDENT DECISION* — the
  protocol, and whether to accept the baseline choice.
- **A defect in my own test, found and fixed:** the synthetic patch was first filled with
  signed noise, making the score non-monotone in the inserted fraction, so two direction
  assertions failed for a reason that had nothing to do with the metric. Corrected to a
  constant positive patch; monotonicity assertions added.
- **Still to verify personally:** the baseline choice against the classifier's normalisation,
  and that reporting insertion and deletion separately is the right call.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — Phase I device-equivalence preparation

- **File / section:** `scripts/check_insdel_device_equivalence.py`,
  `scripts/run_insertion_deletion_v2.py` (resume), `outputs/v2/hpc/insdel_phase_i.sbatch`
- **AI-assisted task:** designing a CPU-vs-CUDA equivalence check for the insertion/deletion
  metric, adding per-image resume with fingerprint guarding, and preparing the A100 job.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the two-mode comparison (fixed order vs end-to-end)
  and the criterion that the device difference must be 100x smaller than the between-method
  spread. *CODE EXECUTED* the harness self-test and the resume verification.
  *RESULT OBSERVED* — CPU-vs-CPU difference exactly 0.0e+00, resume skips completed images.
  *STUDENT DECISION* — running the equivalence check and the job on the cluster.
- **Still to verify personally:** the acceptance criterion for device equivalence, and that
  the ranking-preservation test is the right decision rule.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — Audit of the failed device-equivalence gate

- **File / section:** `scripts/audit_insdel_device_gate.py` (new); rebuild log Entry 13
- **AI-assisted task:** explaining the failed criterion mechanically and assessing whether
  the criterion itself was defensible.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the sigmoid-slope explanation and the audit design.
  *CODE EXECUTED* the slope analysis and the CPU curve inspection showing curves reach
  \|score\| = 0.0097 with slope 0.2500. *RESULT OBSERVED* — a 0.03 class-score difference at
  the zero crossing predicts 7.50e-03, matching the observed 7.31e-03.
  *STUDENT DECISION* — whether to accept Option A.
- **An error of mine, stated plainly:** the 1e-03 pointwise probability threshold was an
  engineering tolerance I wrote without deriving it from the estimand. Phase I reports AUCs
  and a between-method comparison, not individual curve points, and the probability curve is
  87.6% saturated. The criterion was over-specified. It has NOT been changed.
- **Recommendation given:** Option A — honour the gate and run on CPU (~79 min), because
  redesigning a just-failed gate to save 75 minutes of compute is a poor trade against the
  methodological doubt it creates.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — Phase I post-run audit

- **File / section:** `scripts/audit_phase_i.py`, `scripts/figure_insdel_v2.py`,
  `outputs/v2/validation/insdel_audit_n100.json`,
  `outputs/figures/v2_validation/fig_insdel_{curves,paired}.png`
- **AI-assisted task:** auditing the completed Phase I run against its own files, recomputing
  every aggregate from the stored curves, paired per-image analysis, and producing the
  figures.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the paired bootstrap presentation and the
  baseline-endpoint diagnosis. *CODE EXECUTED* the integrity audit, the reconstruction
  (max 2.9e-06), and the paired statistics. *RESULT OBSERVED* — verdict C, neither method
  dominates; the grey baseline is classified REAL at exactly +/-2.734; both methods lose to
  random on synthetic deletion. *STUDENT DECISION* — the PRIMARY method, still deferred.
- **No metric, baseline, target, direction or interpretation was changed after seeing the
  results.** Bootstrap CIs are labelled descriptive, not a pre-registered test.
- **Still to verify personally:** the baseline-asymmetry argument, the scattered-perturbation
  explanation for the deletion anomaly, and whether to carry both methods into the DGS.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — Contiguous-random deletion control

- **File / section:** `xai/v2/contiguous_random_v2.py`, `scripts/checks_contiguous_v2.py`,
  `scripts/run_contiguous_control_v2.py`, `scripts/audit_contiguous_control.py`,
  `scripts/figure_contiguous_control.py`, `outputs/v2/validation/control_contiguous/*`,
  `outputs/figures/v2_control_contiguous/*`
- **AI-assisted task:** designing and implementing a spatially contiguous random deletion
  baseline (Eden growth) to test the Phase I scattering hypothesis, its 27 engineering
  gates, the N=50 run, the paired audit and the two figures.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* Eden growth as the ordering, and the rejection of
  two alternatives before running. *CODE EXECUTED* the gates, the run and the paired
  statistics. *RESULT OBSERVED* — the spatial-layout effect (+9.05 deletion AUC) is larger
  than the entire Grad-CAM vs ScoreCAM difference (1.63); both CAMs beat the matched random
  baseline; and all four orderings drive the score below the grey-baseline value, i.e. the
  perturbation injects a cue. *STUDENT DECISION* — whether this changes anything in the
  report, and the still-open PRIMARY method choice.
- **A criterion written by the AI failed and was replaced.** It was shown to be both
  non-estimable at the sample size used and unsatisfiable by any contiguous ordering; the
  failure and the reasoning are stored in `engineering_tests.json` rather than deleted.
- **No Phase H or Phase I output was modified.** The three pre-existing methods were read
  from the completed Phase I CSVs, never recomputed.
- **Still to verify personally:** the Eden-growth argument, the centre-vs-border limitation,
  and the perturbation-artefact interpretation.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — ScoreCAM attribution dataset

- **File / section:** `scripts/extract_scorecam_v2.py`, `scripts/qa_scorecam_v2.py`,
  `outputs/v2/attributions/scorecam/*`, `outputs/figures/v2_scorecam/*`, plus one additive
  `return_parts` argument in `xai/v2/methods_v2.py`
- **AI-assisted task:** generating the trained-model ScoreCAM attribution dataset for the
  same 200 images as the Grad-CAM dataset, its 25 QA gates and two QA figures.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* storing channel weights instead of inventing a
  "raw" low-resolution ScoreCAM map, and generating all three layers rather than inheriting
  one. *CODE EXECUTED* the extraction and the gates. *RESULT OBSERVED* — 200/200 complete,
  0 degenerate, logits identical to the Grad-CAM dataset; cross-method layer3 agreement only
  ~0.36 Spearman; a border elevation present in both methods. *STUDENT DECISION* — the layer
  that enters Spatial DGS, and the PRIMARY method.
- **The one code change was proved inert:** the stored Phase I ScoreCAM AUC reproduced to
  3.27e-07 after it.
- **Still to verify personally:** the ScoreCAM formula as implemented, the k=128 top-channel
  approximation at layer3/layer4, and the border-elevation measurement.
- **STATUS: NOT YET VERIFIED**

### 2026-08-12 — Phase J, Spatial DGS robustness

- **File / section:** `xai/v2/spatial_dgs_v2.py`, `scripts/audit_dgs_inputs_v2.py`,
  `scripts/checks_spatial_dgs_v2.py`, `scripts/run_spatial_dgs_v2.py`,
  `scripts/audit_phase_j.py`, `scripts/figure_phase_j.py`, `outputs/v2/dgs/*`,
  `outputs/figures/v2_dgs/*`
- **AI-assisted task:** reconstructing the existing Spatial DGS definition from the V1 code,
  re-implementing it unchanged with mask support, the 34 input checks and 33 smoke gates, the
  8-condition run, the sensitivity audit and the figures.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI SUGGESTED* the 2x2x2 design and identified that the Phase F
  bonnet rule was silent on the synthetic domain. *AI STOPPED AND ASKED* rather than choosing
  a masking rule, and presented only support statistics so the decision could not be made on
  results. *CODE EXECUTED* the run and the audit. *RESULT OBSERVED* — layer sensitivity
  (mean 1.068) dominates method (0.228) and bonnet (0.071); a method x layer sign flip; only
  4 of 9 metric directions stable; the border effect immaterial; the 9 metrics substantially
  correlated. *STUDENT DECISION* — the masking rule, the no-renormalisation rule, the DGS_snr
  handling, and the still-open PRIMARY method.
- **No metric, aggregation rule, sample, checkpoint or direction was changed after seeing
  results.** Bootstrap CIs are labelled descriptive, not a pre-registered test.
- **Still to verify personally:** the nine metric formulas against `pattern_analysis.py`, the
  pooled-std equivalence at n=100, the ego-mask geometry, and the metric-correlation finding.
- **STATUS: NOT YET VERIFIED**

### 2026-08-13 — Project completion: freeze, Semantic DGS, baselines, seeds

- **File / section:** `XAI_CONFIGURATION_DECISION.md`, `PROJECT_COMPLETION_MATRIX.md`,
  `xai/v2/semantic_dgs_v2.py`, `scripts/run_semantic_dgs_v2.py`,
  `scripts/audit_semantic_dgs_v2.py`, `scripts/figure_semantic_dgs_v2.py`,
  `scripts/run_baseline_metrics_v2.py`, `scripts/run_seed_robustness_v2.py`,
  `scripts/figure_seed_robustness_v2.py`, `scripts/final_project_audit.py`,
  `outputs/v2/{semantic,baseline,seeds}/*`, `outputs/figures/v2_{semantic,seeds}/*`
- **AI-assisted task:** applying the pre-declared Phase G rule to freeze the XAI
  configuration; mapping the repository against the original Gantt; implementing the
  Semantic DGS, the FID/MMD baselines and the 4-seed robustness experiment; the final audit.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI IDENTIFIED* that the Gantt specified a scene/sequence split
  while the repository uses an image-level split, and measured the impact rather than
  assuming it. *AI SUGGESTED* enrichment (density relative to the image) as the per-class
  measure, following the existing `edge_score` idiom, to separate area from preference.
  *CODE EXECUTED* all four experiments. *RESULT OBSERVED* — SDGS 1.0229 with traffic_light,
  vegetation and pole leading; MMD p = 0.0000 while the H-divergence proxy is saturated at
  1.0; **the scalar Spatial DGS varies 0.284–0.770 across seeds (CV 38 %) while the semantic
  top-3 is identical in all four**. *STUDENT DECISION* — accepting the frozen configuration,
  the scope classification of SYNTHIA, and how to present the seed-dependence in the report.
- **No criterion was changed after seeing results.** The presence and stability thresholds
  and the FD rank-deficiency caveat were all declared before running.
- **Still to verify personally:** the Grad-CAM-versus-ScoreCAM freeze argument, the
  enrichment definition, the MMD implementation, and the seed-robustness interpretation.
- **STATUS: NOT YET VERIFIED**

### 2026-08-13 — Gantt closure: true FID and the baseline comparison

- **File / section:** `scripts/gantt_audit.py`, `scripts/run_fid_v2.py`,
  `scripts/compare_baseline_vs_dgs.py`, `outputs/v2/gantt_audit.json`,
  `outputs/v2/baseline/{fid_v2,baseline_vs_dgs_comparison}.json`,
  `outputs/figures/v2_baseline/*`
- **AI-assisted task:** mechanically re-deriving every original-Gantt item's status from
  artefacts rather than from logs; implementing true FID; the baseline-vs-DGS synthesis.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **Type of assistance:** *AI IDENTIFIED* that the Frechet distance previously computed used
  ResNet18 features and was therefore NOT FID, so the Gantt item was only half satisfied —
  and marked it PARTIAL rather than claiming completion. *CODE EXECUTED* InceptionV3 pool3
  FID at three sample sizes under two declared input protocols. *RESULT OBSERVED* — FID
  114.13 (project-aligned) / 90.91 (conventional) at n=2500, and a **39 % drop from n=100**
  that confirms the rank caveat declared in advance. *STUDENT DECISION* — which FID protocol
  and sample size to quote in the report, and the three intentionally uncompleted Gantt items.
- **No threshold or definition was changed.** The rank caveat was declared before running and
  is reported as measured.
- **Still to verify personally:** the Inception feature extraction, the two input protocols,
  and the capability-matrix claims in F23.
- **STATUS: NOT YET VERIFIED**

### 2026-08-11 — AI documentation setup

- **File / section:** `AI_USAGE_LOG.md`, `AI_DOCUMENTATION.md`
- **AI-assisted task:** locating the supervisor's guideline document
  (`~/Downloads/Guide_Statement_of_GenAI.pdf`), extracting the official statement wording,
  reconstructing AI-use history from git trailers and local session records, and drafting
  the two documentation files
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **What changed:** these two files created
- **Still to verify personally:** answer the questions in "Items requiring confirmation"
  below; confirm the official statement wording against the PDF myself
- **STATUS: NOT YET VERIFIED**

### 2026-08-11 — Phase 2 classifier pipeline audit

- **File / section:** `CLASSIFIER_AUDIT.md` (new); read-only inspection of `scripts/config.py`,
  `dataset.py`, `model.py`, `train.py`, `trainer.py`, `evaluate.py`, `best_model.pt`,
  `splits.json`, `config.json`, `training_history.json`
- **AI-assisted task:** auditing the classifier pipeline end to end, running read-only
  verification experiments, and drafting the audit document. No project file was modified.
- **Tool/model:** Claude Code — Claude Opus 5 (Anthropic)
- **What changed:** `CLASSIFIER_AUDIT.md` created. Eight defects confirmed (DEF-1 … DEF-8),
  each with evidence and downstream impact; a corrected configuration proposed.
  Verification experiments run (all read-only, nothing written into the project):
  1. re-evaluated `best_model.pt` on the original test and val splits at 512 and 224 crops —
     **512 reproduces `test_results.json` and the checkpoint `val_loss` exactly**, 224 gives
     98.5 %
  2. offline simulation of the LR schedule — reproduces `training_history.json`'s
     `learning_rate` array bit-for-bit
  3. measured black-fill area introduced by the geometric augmentations using the exact
     formula in `dataset.py` (perspective: mean 36.2 % of the crop)
  4. measured `WeightedRandomSampler` coverage (62.7 % unique images per epoch)
  5. confirmed all 2000 split images exist locally, and that GTA5 images/labels are
     size-consistent with pixel-exact centre-crop alignment
- **Still to verify personally:** I must read `config.py:29`, `dataset.py:344`,
  `trainer.py:190` and `evaluate.py:83` myself and satisfy myself that DEF-1, DEF-2, DEF-3
  and DEF-7 are real before they justify retraining or appear in the report.
- **STATUS: NOT YET VERIFIED**

---

## Part 3 — Confirmed by the student, 2026-08-11

Answers given directly by me in the working session on 2026-08-11. These are statements of
fact about my own working practice, not inferences from the repository.

### A. Division of labour between the two tools

- **Claude Code** was the primary tool for **code implementation and repository changes**.
- **ChatGPT** was used for **project planning, scientific discussion, interpretation of
  results and figures, report guidance, and preparation for supervisor meetings**.
  It was *not* the primary tool for writing code.

The distinction matters for the two required tables: ChatGPT use belongs mainly in the
**report appendix table** (it shaped how results were interpreted and written up), while
Claude Code use belongs mainly in **`AI_DOCUMENTATION.md`** (the code table).

Note on scope: assistance with *supervisor meeting preparation* is not part of the
submitted report or repository. It is recorded here for completeness but is not carried
into either submitted table unless the supervisor asks for it.

### B. Commits without a `Co-Authored-By` trailer

Confirmed: commits `2ea6be8` (xAI methods) and `654f5d5` (the whole `xai/analysis/` and DGS
tree) **were AI-assisted — the trailer was simply omitted.** They are therefore documented
the same way as the two trailered commits. Resolves C2.

### C. The LaTeX report

Confirmed: `doc/main_context.tex` **was drafted with AI assistance, using Claude Code.**
The assistance covered four levels, all of which apply somewhere in the document:

1. drafting prose from my experiment notes and verified outputs,
2. restructuring existing text for clarity,
3. language and grammar refinement,
4. summarising papers for the Related Work chapter.

Per-section granularity is still to be assigned — see C8b.

**Corroborating file timestamps** (found 2026-08-11, consistent with the above):

- `doc/main_context.tex` was last modified **2026-06-23 11:37 CEST**, inside the recorded
  Claude Code session window of 11:02–12:02 CEST (session `0d4896e2`, model
  `claude-sonnet-4-6`).
- `doc/bibba.bib` was last modified **2026-06-03 18:31 CEST**, 28 minutes after a recorded
  Claude Code prompt in session `80b9dbbc` at 18:03 CEST.

### D. Claude model version

Confirmed: **Claude Sonnet 4.6 throughout May–June 2026**, including the two commits that
carry no trailer. This is consistent with all available evidence (the trailers on
`be5c010` and `5e3f461` name Sonnet 4.6; the 2026-06-23 session log records
`claude-sonnet-4-6`). Resolves C2a. The 2026-08-11 rebuild session uses Claude Opus 5.

### E. OpenAI model versions

Confirmed: **several OpenAI models over the project's lifetime.** The specific versions are
not yet identified and cannot be recovered from this machine — they must be read off the
per-conversation model label in the ChatGPT history. Remains open as C5a.

### F. Bibliography integrity check (done 2026-08-11)

Because Related Work was AI-assisted for paper summarising, every entry in `doc/bibba.bib`
was checked. **All 17 references are real publications with correct authors, venues and
years** — Ben-David 2010, Ganin 2016, Richter 2016, Cordts 2016, Ros 2016, Heusel 2017,
Bińkowski 2018, Selvaraju 2017, Sundararajan 2017, Wang 2020, Adebayo 2018, Petsiuk 2018,
Lapuschkin 2019, Geirhos 2020, Torralba 2011, Hoyer 2022, Gulrajani 2021. **No fabricated
references.**

One detail to correct: Score-CAM (Wang et al. 2020) was published at the **CVPR Workshops**,
and the entry lists the main CVPR conference. This is a venue accuracy fix, not a
fabrication.

**Still to do myself:** confirm that each cited paper actually says what the report claims
it says. Verifying that a reference exists is not the same as verifying that it supports the
sentence citing it.

---

## Items requiring confirmation

Remaining open points. They must be answered before the corresponding rows are written into
`AI_DOCUMENTATION.md` or the report appendix. Resolved items are kept with their answer so
the reasoning stays auditable.

| # | Question | Status |
|---|---|---|
| C1 | Commit `be5c010` carries a Claude trailer but covers both the training pipeline and the first Grad-CAM. Which parts did Claude actually contribute? | **RESOLVED 2026-08-13 (student)** — the `scripts/` training pipeline (config, dataset, trainer, train, evaluate, model) was **implemented by the student for this project**. AI assistance in this commit applies to the Grad-CAM implementation; AI was used mainly later, for the xAI implementation, debugging, validation and the subsequent revisions. The style difference between `scripts/` and `xai/` is explained by the different authorship. |
| C2 | Commits `2ea6be8` and `654f5d5` carry no Claude trailer. Was AI used? | **RESOLVED 2026-08-11** — yes, trailer omitted; Claude Code. Model version still to confirm (see C2a). |
| C2a | Which Claude model was in use for `2ea6be8` (2026-05-02) and `654f5d5` (2026-06-14)? | **RESOLVED 2026-08-11** — Claude Sonnet 4.6 throughout May–June 2026. |
| C3 | The 2026-05-27/28 and 2026-06-03/04 Claude Code sessions have no surviving transcript. Did they change code or only produce summaries? | **RESOLVED 2026-08-13 (student)** — the 2026-05-27/28 session was **repository review, summary and discussion only; no code was modified**, consistent with the surviving prompt. The 2026-06-03/04 session is accounted for by C9 (bibliography formatting). Model: Claude Sonnet 4.6. |
| C4 | Were the five `*_N100.py` scripts and the seven audit/meeting documents produced in the 2026-06-23 Claude Code session? | **RESOLVED 2026-08-13 (student)** — yes, **both groups** were produced with Claude Code (Sonnet 4.6). Note that several claims in those documents were later disproved by the rebuild; all are archived under `archive/legacy_v1/` and none is cited in the final report. |
| C5 | Was ChatGPT used, and where? | **RESOLVED 2026-08-11** — yes: project planning, scientific discussion, interpretation of results and figures, report guidance, supervisor meeting preparation. Exact model still to confirm (see C5a). |
| C5a | Which exact OpenAI model(s)? **RESOLVED 2026-08-13 (student): recorded as unreconstructable, with the scope stated in full.** Original question retained below for the record. Confirmed that **several** were used over the project's lifetime, but not which. The guide requires the specific version (e.g. "GPT-4o (OpenAI)"), not just "ChatGPT". **How to resolve:** open chatgpt.com → History, and for the conversations about this project read the model name shown per conversation (or under the regenerate menu). List them with rough date ranges. | **CLOSED as unreconstructable** |
| C6 | A `~/.cursor` directory exists on this machine. Was Cursor, GitHub Copilot, or any IDE autocomplete used on this repository? | **RESOLVED 2026-08-13 (student)** — no. No IDE autocomplete or in-editor AI assistance was used on this repository. The `~/.cursor` directory is unrelated to this project. |
| C7 | Was any tool used for language/grammar only (Grammarly, DeepL, DeepL Write) on `doc/main_context.tex`? | **RESOLVED 2026-08-13 (student)** — **DeepL / DeepL Write** was used for rephrasing. Because rephrasing changes wording rather than only correcting errors, it is recorded as generative language assistance, not as an ordinary spell checker. Exact scope (report text and/or repository documentation) still to be pinned down — see C7a. |
| C8 | Was `doc/main_context.tex` drafted with AI assistance? | **RESOLVED 2026-08-11** — yes. **AMENDED 2026-08-13 (student):** the 2026-08-11 answer was too broad. The June report was **not** drafted from scratch by Claude. The original report text was written by the student; Claude Sonnet 4.6 assisted with revision and restructuring. The original answer is retained above rather than overwritten. |
| C8a | Which tool and model drafted the report? | **RESOLVED 2026-08-11** — Claude Code, Claude Sonnet 4.6, corroborated by the file timestamp falling inside the 2026-06-23 session window. **AMENDED 2026-08-13 (student):** the tool and model are correct, but "drafted" overstates the assistance for the June version — it was **revision and restructuring of author-written text**. The current report (rewritten 2026-08-13) is a separate matter and is documented per subsection under C8b, with Claude Opus 5. |
| C8b | Which chapters/sections, and at what level? **PARTLY RESOLVED 2026-08-13** — a per-section table has been drafted from this session's record and is awaiting the student's section-by-section review. Confirmed that all four levels apply (drafting, restructuring, language refinement, paper summarising), but not yet which applies where. The guide asks for section-level granularity ("Chapter 2.1", not "Introduction"). **How to resolve:** I go through the report's 10 sections once and mark each with the level that applies. | **OPEN** — blocks the report appendix table |
| C7a | Where exactly was DeepL / DeepL Write applied? | **RESOLVED 2026-08-13 (student)** — **report text only** (`doc/main_context.tex`), not the repository documentation. Whether this applies to the June version, the 2026-08-13 rewrite, or both is still to be confirmed — see C7b. |
| C7b | Does the DeepL rephrasing apply to the superseded June report text, the current rewritten text, or both? | **RESOLVED 2026-08-13 (student)** — **only the superseded June text**. That text was replaced in the 2026-08-13 rewrite, so no DeepL-rephrased sentence survives in the submitted document. Recorded as historical use. |
| C9 | Was `doc/bibba.bib` compiled manually or with AI assistance? | **RESOLVED 2026-08-13 (student)** — **AI-assisted formatting of BibTeX entries for references selected by the student**. The choice of literature is the student's; Claude Code (Sonnet 4.6) formatted the entries. All entries were independently verified to be real publications on 2026-08-11. Two further entries (Cohen 1988, Eden 1961) were added on 2026-08-13 with Claude Opus 5 and likewise verified. |
