# AI Documentation — Code and Repository

Documentation of generative AI use in the software part of this project, following the
faculty guide *"Guide: Tabular Documentation of Generative AI Use"*, Section 2
(Documentation for Code and Repository).

The guide requires three columns (Unit / Logical Section, Usage / Task Description,
Tool & Model). A fourth column, **Verification / Student Responsibility**, is added for my
own traceability: it records what I checked myself before accepting the result. The
scientific responsibility for every entry below is mine.

The working record this table is derived from is `AI_USAGE_LOG.md`. An entry is only moved
here once it is marked `VERIFIED` in that log.

> **Note on the development log.** `PROJECT_REBUILD_LOG.md`, referenced in places below,
> is a detailed record of the rebuild process. It is retained by the author but is not
> published with the repository, because it documents process rather than results. Every
> scientific result it refers to is published, in the report and in
> `outputs/results/RESULT_PROVENANCE.md`. It is available on request.

> **STATUS: DRAFT — NOT READY FOR SUBMISSION.**
> The rebuild ran from 2026-08-11 to 2026-08-13 and the experimental phase is now closed.
> The rows below covering the rebuild are complete, but none has been re-verified by me
> personally yet, and several historical facts about the first implementation still need
> confirmation (see the table at the end). Rows marked `NEEDS USER CONFIRMATION` must be
> resolved or removed before submission — they must not be guessed.
>
> File paths pointing into `archive/legacy_v1/` refer to first-implementation code that has
> since been archived; the AI use they document is historical and is recorded here for
> completeness.

---

## The rebuild (2026-08-11 to 2026-08-13)

Every row below is derived from `AI_USAGE_LOG.md`. The tool was Claude Code with Claude
Opus 5 (Anthropic) throughout this period. The scientific responsibility for each entry is
mine; the fourth column records what remains for me to check.

| Unit / Logical Section | Usage / Task Description | Tool & Model | Verification / Student Responsibility |
|---|---|---|---|
| `scripts/train_v2.py`, `data_v2.py`, `preprocess_v2.py`, `checks_v2.py`, `checks_preprocessing_v2.py` | Rewriting the training pipeline after the audit, with the seven documented defects corrected, and writing 66 regression tests covering crop geometry, augmentation, sampling and the learning-rate schedule. | Claude Code — Claude Opus 5 | PENDING. I must be able to explain each defect and its correction, and confirm the preprocessing geometry independently. |
| `xai/v2/gradcam_v2.py`, `methods_v2.py`, `scripts/sanity_checks_v2.py` | Reimplementing Grad-CAM, ScoreCAM and Integrated Gradients against the corrected checkpoint, and the cascading parameter-randomisation test with its acceptance criterion fixed before the run. | Claude Code — Claude Opus 5 | PENDING. I must derive the Grad-CAM and ScoreCAM formulas myself and confirm the randomisation ladder is implemented as Adebayo et al. describe. |
| `xai/v2/insertion_deletion_v2.py`, `scripts/run_insertion_deletion_v2.py` | Insertion/deletion faithfulness evaluation: protocol, per-image checkpointing, and the audit that recomputes every aggregate from the stored curves. | Claude Code — Claude Opus 5 | PENDING. I must confirm the baseline choice and the AUC computation. |
| `xai/v2/contiguous_random_v2.py`, `scripts/run_contiguous_control_v2.py` | Designing and implementing the spatially contiguous random baseline (Eden growth) that resolved the contradictory deletion result, plus its 27 engineering gates. | Claude Code — Claude Opus 5 | PENDING. I must satisfy myself that the control is a fair comparison and understand the documented centre-vs-border limitation. |
| `xai/v2/spatial_dgs_v2.py`, `scripts/run_spatial_dgs_v2.py`, `audit_phase_j.py` | Reconstructing the existing Spatial DGS definition from the first implementation and re-implementing it unchanged with support for the ego-vehicle condition; the eight-condition sensitivity analysis. | Claude Code — Claude Opus 5 | PENDING. I must check the nine metric formulas against the original implementation and confirm the pooled-standard-deviation equivalence at equal sample sizes. |
| `xai/v2/semantic_dgs_v2.py`, `scripts/run_semantic_dgs_v2.py`, `audit_semantic_dgs_v2.py` | Semantic Domain Gap Score: per-class quantities, the enrichment measure that separates class area from attribution density, the presence and stability thresholds, and the per-class analysis. | Claude Code — Claude Opus 5 | PENDING. This is the central result. I must be able to justify enrichment as the primary quantity and reproduce the per-class effect sizes. |
| `scripts/run_baseline_metrics_v2.py`, `run_fid_v2.py`, `compare_baseline_vs_dgs.py` | Conventional baselines: MMD with a permutation test, Fréchet distance on ResNet18 features, true FID on InceptionV3 pool3 features at three sample sizes, and the comparison against the attribution-based scores. | Claude Code — Claude Opus 5 | PENDING. I must confirm the feature extraction and the distinction between FID and the ResNet18 Fréchet value. |
| `scripts/run_seed_robustness_v2.py`, `figure_seed_robustness_v2.py` | Training three additional models with different seeds and analysing whether the conclusions survive training randomness. | Claude Code — Claude Opus 5 | PENDING. I must confirm that only the seed varied and interpret the instability of the scalar score myself. |
| `scripts/audit_*.py`, `final_project_audit.py`, `gantt_audit.py`, `build_results_index.py` | Audit and provenance tooling: input-identity checks, reconstruction of aggregates from per-image files, the project-wide consistency check and the generated results index. | Claude Code — Claude Opus 5 | PENDING. Verification tooling written with AI assistance cannot substitute for my own checking; I must spot-check its conclusions. |
| `scripts/archive_repository.py`, `README.md`, `docs/FINAL_RESULTS_INDEX.md`, `archive/README.md` | Repository organisation: classifying superseded material, moving it to `archive/` with a manifest, and rewriting the project documentation to describe the final methodology. | Claude Code — Claude Opus 5 | PENDING. I must confirm that nothing scientifically required was archived and that the README describes the current methodology. |
| Experiment planning and interpretation (no code) | Discussion of experimental design, choice of controls, and interpretation of results throughout the rebuild. | Claude Code — Claude Opus 5 | PENDING. All scientific decisions recorded as student decisions in `PROJECT_REBUILD_LOG.md` are mine and must be defensible by me. |

---

## Confirmed from repository evidence

The following rows rest on `Co-Authored-By` trailers in the git history or on Claude Code
session records stored locally.

| Unit / Logical Section | Usage / Task Description | Tool & Model | Verification / Student Responsibility |
|---|---|---|---|
| `archive/legacy_v1/xai/methods/multiscale_gradcam.py` | Implementing the fused Grad-CAM variant that collects layer2, layer3 and layer4 activations and gradients in a single forward/backward pass (commit `5e3f461`, 2026-05-17). | Claude Code — Claude Sonnet 4.6 (Anthropic) | PENDING. I must confirm the fusion order (ReLU → upsample → max-normalise → mean/3 → max-normalise) and justify the equal 1/3 weights. |
| `archive/legacy_v1/xai/methods/*`, `archive/legacy_v1/xai/evaluation/*` | Comment and style cleanup across the xAI files during the same re-evaluation commit (`5e3f461`); no change to the numerical behaviour according to the commit message. | Claude Code — Claude Sonnet 4.6 (Anthropic) | PENDING. I must diff the commit and confirm no numerical behaviour changed. |
| `archive/legacy_v1/xai/methods/gradcam.py` — initial version (commit `be5c010`, 2026-05-02) | First Grad-CAM implementation. **This row covers the Grad-CAM code only.** The commit also contains the training pipeline, which is not AI-generated — see the note below the table. | Claude Code — Claude Sonnet 4.6 (Anthropic) | PENDING. I must be able to derive the Grad-CAM formulation myself before relying on any result from it. |
| Repository audit (read-only, 2026-08-11) | Reconstructing the implemented pipeline from source, tracing every reported number to its generating script, and identifying defects and contradictions. No code was modified. | Claude Code — Claude Opus 5 (Anthropic) | PENDING. Each finding must be independently re-checked by me before it changes any result or report claim. |
| `AI_USAGE_LOG.md`, `AI_DOCUMENTATION.md` | Locating the faculty guideline document, extracting the official statement wording, reconstructing AI-use history from git trailers and local session logs, and drafting these two files. | Claude Code — Claude Opus 5 (Anthropic) | PENDING. I must verify the statement wording against the original PDF and answer the open confirmation questions myself. |

**Authorship of the training pipeline (C1, resolved by me on 2026-08-13).** Commit
`be5c010` carries a `Co-Authored-By` Claude trailer, but that trailer applies to the commit
as a whole and not to every file in it. The training pipeline in `scripts/` — the classifier
definition, the dataset and split handling, the training loop and the evaluation entry point
— **was implemented by me for this project and is not AI-generated scaffolding.** AI
assistance in that commit is limited to the Grad-CAM work listed above. AI was used more
extensively later, for the xAI implementation, debugging, validation and the rebuild.

This distinction matters for responsibility as well as for credit: the two defects later
found in that pipeline (the evaluation crop size and the learning-rate warm-up) are in my own
code, and are documented in `CLASSIFIER_AUDIT.md`.

## Ordinary tooling and language assistance

| Unit / Logical Section | Usage / Task Description | Tool & Model | Verification / Student Responsibility |
|---|---|---|---|
| Report text, June 2026 version of `doc/main_context.tex` | Sentence-level rephrasing of text I had written myself. Recorded as generative language assistance rather than as a spell checker, because rephrasing alters wording rather than only correcting errors. | DeepL / DeepL Write | Closed. That version of the report was superseded by the rewrite of 2026-08-13, so **no DeepL-rephrased sentence is known to survive in the current report text.** |

**IDE tooling (C6, resolved by me on 2026-08-13).** No Cursor, GitHub Copilot or other
in-editor AI autocomplete was used on this repository at any point. The `~/.cursor` directory
present on the development machine is unrelated to this project.

## Confirmed by the student (2026-08-11)

Claude Code was the primary tool for code implementation and repository changes. ChatGPT
(OpenAI) was used for project planning, scientific discussion, interpretation of results and
figures, and report guidance. It produced no code. Several model versions were used over the
project's lifetime; the specific versions could not be reconstructed from the available
conversation history, and this is recorded as a limitation of the documentation rather than
left implied (C5a, closed 2026-08-13).

The commits below carry no `Co-Authored-By` trailer, but I confirmed that AI was used and
the trailer was simply omitted.

| Unit / Logical Section | Usage / Task Description | Tool & Model | Verification / Student Responsibility |
|---|---|---|---|
| `archive/legacy_v1/xai/evaluation/*`, `archive/legacy_v1/xai/methods/*`, `archive/legacy_v1/xai/visualization/gradcam_qualitative.py` | Implementing the attribution-validation methods: Adebayo cascading randomisation, Petsiuk insertion/deletion curves, Integrated Gradients with SmoothGrad, and ScoreCAM (commit `2ea6be8`, 2026-05-02). | Claude Code — Claude Sonnet 4.6 (Anthropic) | PENDING. The insertion/deletion result is currently near-random and writes no numerical output file; I must fix and re-derive it before reporting. |
| `archive/legacy_v1/xai/analysis/*`, `archive/legacy_v1/xai/evaluation/*`, `archive/legacy_v1/xai/visualization/*` | Implementing the spatial attribution metrics, both Domain Gap Score formulations, the semantic overlap analysis against Cityscapes and GTA5 label masks, the robustness resampling, and the LaTeX table/figure generators (commit `654f5d5`, 2026-06-14). | Claude Code — Claude Sonnet 4.6 (Anthropic) | PENDING — this is the scientific core of the project. I must be able to derive Cohen's *d*, explain the stability filter, and reproduce every bar from the source CSV. Two generator scripts currently crash on a missing input file. |
| `README.md` (since rewritten), `archive/legacy_v1/experiment_log.md`, `archive/legacy_v1/PROJECT_WALKTHROUGH.md` | Drafting and repeated restructuring of the project documentation across several commits. | Claude Code — Claude Sonnet 4.6 (Anthropic) | PENDING. Commands and paths must be re-validated against the repository; several current claims are known to be stale. |

## Report writing, per subsection (C8b)

Scope: **report-writing assistance only.** Assistance with code, analysis and debugging is
documented in the technical tables above and is not repeated here.

Tool for every row below: **Claude Code — Claude Opus 5 (Anthropic)**, in the rewriting
session of 2026-08-13.

| Unit / Logical Section | Usage / Task Description | Level | Verification / Student Responsibility |
|---|---|---|---|
| Abstract | Drafting from my verified results and my agreed qualified answer. | Drafting | REVIEW PENDING |
| Section 1, Introduction | My earlier text, reorganised; research question and contributions rewritten to match the final scope. | Revision and restructuring | REVIEW PENDING |
| Section 2.1, Domain adaptation theory | My earlier text, lightly revised; one sentence added on evaluation protocol. | Revision | REVIEW PENDING |
| Section 2.2, Datasets and distribution metrics | My earlier text, revised; SYNTHIA scope limitation added. | Revision | REVIEW PENDING |
| Section 2.3, Explainable AI and the reliability of attribution | My earlier text, reorganised; summaries added for newly cited works. | Revision, restructuring, paper summarising | REVIEW PENDING |
| Section 3.1, Cityscapes | My earlier text, revised; ego-vehicle framing added. | Revision | REVIEW PENDING |
| Section 3.2, GTA5 | My earlier text, revised; shared-label-convention point added. | Revision | REVIEW PENDING |
| Section 3.3, Preprocessing | Prose drafted from the final implemented and verified V2 preprocessing methodology; the earlier description no longer represented the corrected geometry and could not be revised. | Drafting | REVIEW PENDING |
| Section 4.1, Domain classifier | Prose drafted from my implemented pipeline and its characterisation. | Drafting | REVIEW PENDING |
| Section 4.2, Attribution and target convention | Prose drafted from the implemented true-label convention. | Drafting | REVIEW PENDING |
| Section 4.3, Validating and selecting the attribution method | Prose drafted from the acceptance criteria I fixed before the runs. | Drafting | REVIEW PENDING |
| Section 4.4, A control for the deletion protocol | Prose drafted from the implemented Eden-growth control. | Drafting | REVIEW PENDING |
| Section 4.5, Spatial domain gap score | Prose drafted from the reconstructed definition; formulas transcribed from the implementation. | Drafting | REVIEW PENDING |
| Section 4.6, Semantic domain gap score | Prose drafted from the implemented enrichment definition and my declared thresholds. | Drafting | REVIEW PENDING |
| Section 4.7, Treatment of the ego vehicle | Prose drafted from my masking-rule decision of 2026-08-12. | Drafting | REVIEW PENDING |
| Section 4.8, Robustness and conventional baselines | Prose drafted from the implemented seed and baseline protocols. | Drafting | REVIEW PENDING |
| Section 5, Experimental Setup | Prose drafted from my recorded run configurations and hashes. | Drafting | REVIEW PENDING |
| Section 6.1, Domain separability and what the classifier uses | Prose drafted from `test_results_v2.json`, `validation_report_v2.json`, `shortcut_probe_v2.json`. | Drafting | REVIEW PENDING |
| Section 6.2, Validation and selection of the attribution method | Prose drafted from the sanity, insertion/deletion and control artefacts. | Drafting | REVIEW PENDING |
| Section 6.3, Spatial domain gap score | Prose drafted from `phase_j_dgs.json`. | Drafting | REVIEW PENDING |
| Section 6.4, Semantic domain gap score | Prose drafted from `semantic_dgs_v2.json` and `semantic_dgs_audit.json`. | Drafting | REVIEW PENDING |
| Section 6.5, The ego vehicle | Prose drafted from `egovehicle_probe_v2.json` and the semantic per-class results. | Drafting | REVIEW PENDING |
| Section 6.6, Sensitivity to method, layer and model | Prose drafted from `phase_j_audit.json`. | Drafting | REVIEW PENDING |
| Section 6.7, Stability across independently trained models | Prose drafted from `seed_robustness_v2.json`. | Drafting | REVIEW PENDING |
| Section 6.8, Comparison with conventional metrics | Prose drafted from `fid_v2.json` and `baseline_metrics_v2.json`. | Drafting | REVIEW PENDING |
| Section 7.1, Three claims that need separating | The scientific framing — the separation into three claims — is mine; Claude drafted the academic prose. | Drafting of prose, framing by me | REVIEW PENDING |
| Section 7.2, Why the area-versus-density distinction carries the argument | The scientific framing — this distinction as the central contribution — is mine; Claude drafted the prose. | Drafting of prose, framing by me | REVIEW PENDING |
| Section 7.3, Why the scalar score is configuration-dependent | The interpretation is mine; prose drafted from the measured sensitivity and metric-correlation results. | Drafting of prose, interpretation by me | REVIEW PENDING |
| Section 7.4, What the attribution analysis adds to FID and MMD | The framing — complementary rather than competing — is mine; Claude drafted the prose. | Drafting of prose, framing by me | REVIEW PENDING |
| Section 7.5, Limitations | Prose drafted from limitations established during the work, including those I directed be disclosed. | Drafting | REVIEW PENDING |
| Section 8, Conclusion | Prose drafted from my results and my agreed qualified answer. | Drafting | REVIEW PENDING |
| Appendix A, Use of Generative AI | Drafting of the summary of this documentation. | Drafting | REVIEW PENDING |
| Appendix B, Supporting Figures | Drafting of the captions for the six appendix figures. | Drafting | REVIEW PENDING |

**What "drafting" means in this table.** In every row marked *Drafting*, the results,
decisions and scientific positions existed and had been verified before any prose was
written. Every numerical value in Section 6 was read from a stored result artefact; none was
written from memory. What is recorded here is assistance with writing academic prose, not
with producing the scientific content. The production of that content — the implementation,
the experiments and the analysis — is documented separately in the technical tables above,
and the scientific decisions throughout are mine.

### Historical: the superseded June 2026 report

Kept separate from the submitted text. Nothing in this subsection describes the current
report.

| Unit / Logical Section | Usage / Task Description | Tool & Model | Status |
|---|---|---|---|
| June 2026 version of `doc/main_context.tex` | **Revision and restructuring of text I had written.** The original text of that version was written by me; AI assistance is established for revision and restructuring, not for drafting the document from scratch. | Claude Code — Claude Sonnet 4.6 (Anthropic) | Superseded 2026-08-13. Sections 1–3 were carried forward and revised again; the remainder was replaced. |
| June 2026 version, sentence level | Sentence-level rephrasing of my own text. | DeepL / DeepL Write | Superseded; no rephrased sentence is known to survive in the current report. |

---

## Previously unestablished, resolved by the student on 2026-08-13

| Unit / Logical Section | Usage / Task Description | Tool & Model | Verification / Student Responsibility |
|---|---|---|---|
| `archive/legacy_v1/xai/analysis/*_N100.py` (five scale-up scripts) | Scale-up of the analysis scripts to $N=100$ (2026-06-23). Confirmed AI-assisted by the student, 2026-08-13. | Claude Code — Claude Sonnet 4.6 (Anthropic) | Superseded. These scripts are archived and no result in the final report derives from them. |
| `archive/legacy_v1/` (REBUILD_AUDIT.md, result_traceability.md, TABLE_VERIFICATION.md, FIGURE_VERIFICATION.md, PROJECT_DEFENSE.md, MEETING_CHEAT_SHEET.md, FINAL_MEETING_SCRIPT.md) | Audit and meeting-preparation documents (2026-06-23). Confirmed AI-assisted by the student, 2026-08-13. | Claude Code — Claude Sonnet 4.6 (Anthropic) | Superseded. Several claims in these documents were disproved by the later rebuild; all are archived and none is cited in the final report. |
| `doc/bibba.bib` | Formatting of BibTeX entries for references I selected (2026-06-03). The choice of literature is mine. | Claude Code — Claude Sonnet 4.6 (Anthropic) | All entries verified to be real publications on 2026-08-11. Two entries added 2026-08-13 (Cohen 1988, Eden 1961) and likewise verified. |
| Claude Code session, 2026-05-27/28 | Repository review and status summary. Confirmed by the student, 2026-08-13: **no code was modified in this session.** | Claude Code — Claude Sonnet 4.6 (Anthropic) | No code impact. |

---

## Open questions

Listed in full, with reasoning, in the *"Items requiring confirmation"* section of
`AI_USAGE_LOG.md`. Summary of what is still open:

- **C8b** — per-section table drafted above; awaiting my section-by-section review

Resolved: **C2** (AI used, trailer omitted), **C2a** (Claude Sonnet 4.6 throughout May–June
2026), **C5** (ChatGPT used for planning, discussion, result interpretation, report
guidance), **C8** / **C8a** — see the amendment below.

**Amendment, 2026-08-13.** My answer of 2026-08-11 to C8/C8a was too broad. It is recorded
there as "the report was drafted with Claude Code — Claude Sonnet 4.6", and that overstates
the assistance. The June 2026 report was **not** drafted from scratch by Claude: the original
text was written by me, and Claude Sonnet 4.6 assisted with **revision and restructuring**.
The earlier answer is kept visible in `AI_USAGE_LOG.md` rather than overwritten, with the
amendment recorded beside it. Assistance on the current report is documented per subsection
in the table above.

**Bibliography checked 2026-08-11:** all 17 entries in `doc/bibba.bib` are real publications
with correct authors, venues and years. No fabricated references. One venue correction
needed: Score-CAM (Wang et al. 2020) was published at CVPR *Workshops*, not the main
conference.

---

## Scope of student responsibility

For every component above, before it is accepted into the final submission I confirm that:

1. I can explain the algorithm in my own words.
2. I understand the formulas and can derive them.
3. I know the exact inputs and outputs, including file paths and sample sizes.
4. I can trace every reported number to the file that produced it.
5. I can re-run the experiment and reproduce the number.
6. I have read the code line by line.
7. I accept the result and its limitations.

A component that fails any of these is not ready for submission, regardless of whether it
runs correctly.
