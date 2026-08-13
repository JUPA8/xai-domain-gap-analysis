#!/bin/bash
# Phase I - insertion/deletion, N=100 per domain, on one A100.
#
# Scientific configuration is the locally validated one and is NOT changed here:
#   same manifest (seed 42), same V2 checkpoint, same V2 preprocessing,
#   224 steps x 224 px, baseline = zeros in normalised space (ImageNet mean colour),
#   target +logit for synthetic / -logit for real by TRUE label,
#   methods: Grad-CAM (layer3), corrected ScoreCAM (layer4, k=128), random ranking.
#   Integrated Gradients is NOT evaluated - excluded in Phase G.
#
# The job first proves CPU/CUDA equivalence and aborts if it fails.

#SBATCH --job-name=insdel_phase_i
#SBATCH --account=l_iui_jschoeni_sfp-abdahmed_ss26
#SBATCH --partition=compute
#SBATCH --gres=gpu:ampere40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/insdel_phase_i_%j.out
#SBATCH --error=logs/insdel_phase_i_%j.err

set -euo pipefail

PROJECT_DIR=/home/abdahmed/step1
cd "$PROJECT_DIR"
mkdir -p logs

echo "=== job ==="
echo "job id     : ${SLURM_JOB_ID:-none}"
echo "hostname   : $(hostname)"
echo "start      : $(date -Is)"
echo "git commit : $(git rev-parse HEAD 2>/dev/null || echo 'not a git checkout')"
echo "git dirty  : $(git status --porcelain 2>/dev/null | wc -l) modified files"

source /home/abdahmed/step1/.venv/bin/activate
echo "python     : $(which python)"

echo "=== environment ==="
python - <<'PY'
import torch, numpy, scipy, platform
print(f"  python {platform.python_version()}  torch {torch.__version__}  "
      f"numpy {numpy.__version__}  scipy {scipy.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("no GPU visible - aborting")
p = torch.cuda.get_device_properties(0)
print(f"  gpu: {p.name}  {p.total_memory/1e9:.1f} GB  capability {p.major}.{p.minor}")
PY

echo "=== engineering tests (metric correctness) ==="
python scripts/test_insertion_deletion_v2.py

echo "=== CPU vs CUDA equivalence (aborts the job if it fails) ==="
python scripts/check_insdel_device_equivalence.py --n 2

echo "=== full run: N=100 per domain, Grad-CAM + ScoreCAM + random ==="
python scripts/run_insertion_deletion_v2.py \
    --n 100 \
    --device cuda \
    --batch 256 \
    --tag n100

echo "end        : $(date -Is)"
echo "=== outputs ==="
ls -l outputs/v2/validation/insdel_*n100* || true
