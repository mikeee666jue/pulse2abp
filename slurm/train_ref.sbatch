#!/bin/bash
# Stage 3: models that get each cuff reading together with the PPG recorded at that time (scripts/train_ref.py).
# DATA is the Stage 1 folder (PPG and ABP). Runs with --pair past or --ref-age also need seg.npy in it
# (scripts/add_segment_order.py).
# Usage (from the repo folder; logs/ must exist BEFORE sbatch):
#   export DATA=/data/user_data/$USER/p2a/vital
#   sbatch -p general --qos=normal --time=03:00:00 --job-name=r1_ppg slurm/train_ref.sbatch --out runs/r1_ppg
# Everything after the script name is passed to scripts/train_ref.py. Evaluate with
#   SCRIPT=evaluate_ref.py sbatch slurm/eval.sbatch --ckpt runs/r1_ppg/best.pt --out results/refcal/r1_ppg/fixed.json
#
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
# Any GPU type that the installed PyTorch (2.13.0+cu126, built for sm_50..sm_90) can run on. That leaves out
# RTX_PRO_6000 (a newer generation this build does not list); a job landing there would be expected to crash.
#SBATCH --gres=gpu:1
#SBATCH --constraint="L40S|A6000|6000Ada|L40|A100_40GB|A100_80GB|A100_80G|H100|H200"
# Small requests on purpose: the GPU sets the pace (data workers sit idle), a full run takes about 6 h on an
# L40S, and a smaller, shorter job is charged less and fits scheduling gaps more easily.
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${DATA:?set DATA=/path/to/prepared/dataset when calling sbatch}"
echo "== node: $(hostname)  job: $SLURM_JOB_ID  restarts so far: ${SLURM_RESTART_COUNT:-0}  $(date -Is)"
ls "$DATA" > /dev/null      # /data/user_data is mounted on first access; fail here with a clear error if it is not there
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python scripts/train_ref.py --data "$DATA" --workers 4 --resume "$@"
