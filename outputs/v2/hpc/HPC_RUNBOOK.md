# HPC Runbook — ScoreCAM and Integrated Gradients sanity checks

Follow this file on the cluster. It assumes no knowledge of the rest of the project.

---

## 1. Purpose

Two attribution methods still need their cascading-randomization sanity check at
N = 100 per domain. Grad-CAM is already done locally and needs nothing here.

These two are slow on CPU — measured on this laptop, ScoreCAM ≈ 51 min and Integrated
Gradients ≈ 142 min — so they move to GPU. **The experiment itself is unchanged.** Same
manifest, same seed, same checkpoint, same preprocessing, same 200 integration steps, same
k = 128 channels, same randomization stages, same similarity metric, same acceptance
criterion. Only the device and the batch size differ, and batching was proven not to change
the result (§7).

---

## 2. Cluster configuration (finalised 2026-08-12)

No placeholders remain. Both `.sbatch` files carry the real values:

| Setting | Value |
|---|---|
| account | `l_iui_jschoeni_sfp-abdahmed_ss26` |
| partition | `compute` |
| GPU request | `--gres=gpu:ampere40:1` (NVIDIA A100-PCIE-40GB) |
| CPUs / host RAM | 4 / 16 G |
| wall time | ScoreCAM 2 h, Integrated Gradients 4 h |
| project directory | `/home/abdahmed/step1` |
| environment | `source /home/abdahmed/step1/.venv/bin/activate` |

The two jobs differ **only** in job name, wall time, log names, method, batch size and tag.
Verified by diffing them; the scientific configuration is identical.

---

## 3. Files to transfer

From the project root:

```
scripts/            preprocess_v2.py data_v2.py model.py config.py
                    sanity_checks_v2.py preflight_hpc.py
xai/v2/             __init__.py gradcam_v2.py methods_v2.py
outputs/v2/         best_model_v2.pt                     (44 MB — required)
outputs/v2/attributions/sample_manifest_v2.json          (defines the 200 images)
outputs/v2/hpc/     sanity_scorecam.sbatch sanity_ig.sbatch
```

Plus the image data the manifest points at:

```
leftImg8bit_trainvaltest/leftImg8bit/train/   and /val/     (Cityscapes RGB)
images/                                                     (GTA5 RGB)
```

Label masks are **not** needed for this job — the sanity check uses RGB only.

Only the 200 images named in `sample_manifest_v2.json` are actually read, so if transfer
size matters you can copy just those paths.

---

## 4. Environment requirements

- Python 3.9+
- torch (tested with 2.8.0), torchvision, numpy, scipy
- one GPU; ResNet18 at batch 128 of 224×224 needs well under 8 GB, so any modern card is
  ample. The `--mem=16G` request is host RAM, not GPU.

---

## 4b. Numerical policy on the GPU (added 2026-08-12)

Both the pre-flight and the runs now call `configure_backend()` before anything else:

- `cudnn.allow_tf32 = False`, `matmul.allow_tf32 = False`
- `cudnn.deterministic = True`, `cudnn.benchmark = False`

On the A100 (capability 8.0) PyTorch enables TF32 for convolutions by default. TF32 keeps
only 10 mantissa bits, so it is a real precision reduction we never asked for and which
cannot occur on CPU. Disabling it selects the float32 precision the experiment was validated
at. The policy is written into every summary JSON.

## 4c. Before the jobs: diagnose IG, then re-run the pre-flight

The first A100 pre-flight failed (see `PROJECT_REBUILD_LOG.md` Entry 8). Two fixes landed:
the randomization now draws on CPU and copies to the parameter, and the numerical policy
above was added. Run these two commands, in this order, before submitting anything:

```bash
cd /home/abdahmed/step1
python scripts/diagnose_ig_cuda.py --device cuda | tee logs/ig_diagnosis_cuda.txt
python scripts/preflight_hpc.py --device cuda    | tee logs/preflight_cuda.txt
```

The diagnostic reports the 2x2 design (reference | batched) x (CPU | CUDA) under four
backend configurations, including a float64 control and the drift in the rho the experiment
actually reports. On CPU the float64 control gives **exactly 0.000e+00** difference, so any
CUDA-only discrepancy is attributable to the device or its precision settings, not to the
batching itself.

**Do not submit the jobs unless the pre-flight prints `PRE-FLIGHT PASSED`.**

## 5. Submit

```bash
cd <project root on the cluster>
export PROJECT_DIR=$PWD
mkdir -p logs
sbatch outputs/v2/hpc/sanity_scorecam.sbatch
sbatch outputs/v2/hpc/sanity_ig.sbatch
```

They are independent and can run at the same time.

Each job first runs `scripts/preflight_hpc.py --device cuda`, which **aborts the job** if
anything is wrong — wrong checkpoint, degenerate maps, NaN, non-reproducible randomization,
unwritable output. `set -euo pipefail` means a failed pre-flight stops the run before any
compute is wasted.

---

## 6. Expected outputs

| File | Content |
|---|---|
| `outputs/v2/validation/sanity_v2_scorecam.csv` | one row per (image, randomization stage): rho, degenerate flag |
| `outputs/v2/validation/sanity_v2_scorecam.json` | means per stage and domain, sd, degenerate counts, verdict |
| `outputs/v2/validation/sanity_v2_ig.csv` / `.json` | the same for Integrated Gradients |
| `outputs/v2/validation/sanity_v2_*.partial.jsonl` | per-image progress; safe to delete once the run finishes |
| `outputs/v2/validation/preflight_cuda.json` | the pre-flight record |
| `logs/sanity_*_<jobid>.out/.err` | stdout and stderr |

Expected runtime on a single modern GPU: ScoreCAM well under an hour, IG one to two hours.
The wall-time requests (2 h and 4 h) are deliberately generous.

---

## 7. Why batching is allowed

Optimisation was permitted only after proving it changes nothing:

- **ScoreCAM**: batch 16 vs batch 64 gives **max difference 0.00e+00** — bit-identical.
- **Integrated Gradients**: batching changes the float32 summation order, so individual
  values shift by ~7e-4 relative on CPU. In **float64 the two agree exactly (0.000e+00)**,
  and at batch = 1 they are bit-identical, which proves the batched formulation is
  mathematically the same computation. The pre-flight asserts on the rank ordering
  (Spearman 0.99999985 on CPU) **and** on the drift in the reported sanity rho
  (8.09e-06 on CPU, criterion < 0.01), not on raw tensor values.

  On the A100 the first attempt showed a much larger gap (Spearman 0.998, raw relative
  1.4e-01). That is why §4c exists: it must be measured and explained before the runs, not
  assumed away.

Both checks are in `scripts/preflight_hpc.py` §2 and rerun automatically inside each job.

---

## 8. How to verify completion

```bash
python - <<'PY'
import json
for m in ["scorecam", "ig"]:
    d = json.load(open(f"outputs/v2/validation/sanity_v2_{m}.json"))
    print(m, "completed images:", d["n_completed_images"], "of", 2*d["n_per_domain"])
    print("  fingerprint:", d["config_fingerprint"], " device:", d["device"])
    for meth, r in d["results"].items():
        print("  verdict:", r["verdict"])
        for dom in ["real", "synthetic"]:
            x = r[dom]
            print(f"    {dom:10s} final rho {x['final_mean_rho']:+.4f}  "
                  f"sd {x['final_sd']:.3f}  degenerate {x['n_degenerate_final_step']}/{x['n']}")
PY
```

A run is complete when `n_completed_images == 200`. Check the degenerate counts: a large
number means the maps were constant and the rho values are not meaningful — that is exactly
the failure mode that invalidated an earlier ScoreCAM run, so it is now reported explicitly.

---

## 9. How to resume

Jobs checkpoint **after every image** to `sanity_v2_<tag>.partial.jsonl`. If a job is
killed, resubmit the same script — it reads the partial file, skips completed images and
continues.

Resume is protected by a **configuration fingerprint** (sha256 over methods, N, seed,
stages, IG steps, ScoreCAM k, layer, manifest seed, checkpoint sha256 and the exact image
list). Records with a different fingerprint are discarded with a printed warning, so a
partial run can never be mixed with a differently configured one.

To force a clean restart, delete the `.partial.jsonl` file.

---

## 10. Copying results back

```bash
scp -r <cluster>:<project>/outputs/v2/validation/sanity_v2_{scorecam,ig}.{csv,json} \
       outputs/v2/validation/
scp -r <cluster>:<project>/outputs/v2/validation/preflight_cuda.json outputs/v2/validation/
scp -r <cluster>:<project>/logs/sanity_*                              outputs/v2/hpc/logs/
```

---

## 11. Post-run validation checklist

Before these results are used for anything:

- [ ] `n_completed_images == 200` for both methods
- [ ] `config_fingerprint` identical between the two runs and matching a local dry run
- [ ] `checkpoint_sha` in the pre-flight record is `6d2e77d356af4795`
- [ ] `preflight_cuda.json` shows `all_passed: true`
- [ ] degenerate counts are small; if not, the rho values are not interpretable
- [ ] no NaN in the CSV
- [ ] `numerical_policy` in the summary JSON shows TF32 disabled and cuDNN deterministic
- [ ] the IG diagnosis was run and its conclusion recorded in the rebuild log
- [ ] GPU and CPU agree on a small overlapping subset (run the same 3 images with
      `--device cpu` locally and compare — expect agreement to float32 tolerance, and
      identical randomization because the generator is a CPU generator by design)
- [ ] the acceptance criterion is applied as written: mean |rho| < 0.30 after full
      randomization, **in both domains**

Only then is Phase G — the PRIMARY / SECONDARY / EXCLUDED decision for each method —
allowed to be made.
