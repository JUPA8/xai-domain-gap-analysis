#!/bin/bash
# Integrated Gradients cascading-randomization sanity check, N=100 per domain, on one A100.
#
# Scientific configuration is unchanged from the locally validated experiment:
#   same manifest (seed 42), same V2 checkpoint, same V2 preprocessing,
#   200 integration steps, zero-tensor baseline, 5 cascading randomization stages,
#   Spearman rank correlation, acceptance criterion mean |rho| < 0.30 in both domains.
# Only the device and the batch size differ, and batching was proven bit-identical
# (float64 control: exactly 0.000e+00 difference; downstream rho drift 8.09e-06 on CPU).

#SBATCH --job-name=sanity_ig
#SBATCH --account=l_iui_jschoeni_sfp-abdahmed_ss26
#SBATCH --partition=compute
#SBATCH --gres=gpu:ampere40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sanity_ig_%j.out
#SBATCH --error=logs/sanity_ig_%j.err

set -euo pipefail

PROJECT_DIR=/home/abdahmed/step1
cd "$PROJECT_DIR"
mkdir -p logs

echo "=== job ==="
echo "job id     : ${SLURM_JOB_ID:-none}"
echo "hostname   : $(hostname)"
echo "start      : $(date -Is)"
echo "project    : $PROJECT_DIR"
echo "git commit : $(git rev-parse HEAD 2>/dev/null || echo 'not a git checkout')"
echo "git dirty  : $(git status --porcelain 2>/dev/null | wc -l) modified files"

# --- environment -----------------------------------------------------------------------
source /home/abdahmed/step1/.venv/bin/activate
echo "python     : $(which python)"

echo "=== environment ==="
python - <<'PY'
import torch, numpy, scipy, platform
print(f"  python {platform.python_version()}  torch {torch.__version__}  "
      f"numpy {numpy.__version__}  scipy {scipy.__version__}")
print(f"  cuda available: {torch.cuda.is_available()}  cuda runtime: {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("no GPU visible - aborting")
p = torch.cuda.get_device_properties(0)
print(f"  gpu: {p.name}  {p.total_memory/1e9:.1f} GB  capability {p.major}.{p.minor}")
PY

echo "=== pre-flight (aborts the job on any failure) ==="
python scripts/preflight_hpc.py --device cuda --n 3

echo "=== full run: Integrated Gradients, N=100 per domain ==="
python scripts/sanity_checks_v2.py \
    --methods ig \
    --n 100 \
    --seed 42 \
    --device cuda \
    --ig-batch 50 \
    --tag ig

echo "end        : $(date -Is)"
echo "=== outputs ==="
ls -l outputs/v2/validation/sanity_v2_ig.* || true
