#!/bin/bash
# Waveform shape evaluation (scripts/evaluate_shape.py) of the kept checkpoints, one after another.
# 2,400 test segments each (every third of the standard 7,200). Regression models take seconds,
# generators a few minutes. Outputs: results/shape/<name>.json and .npz.
# Safe to run again: a call whose .json exists is skipped; a missing checkpoint is reported and skipped.
#
# Usage (from the repo folder; logs/ must exist):
#   export DATA=/data/user_data/$USER/p2a/vital        # Stage 1 folder; the ECG folder is ${DATA}3 unless DATA3 is set
#   sbatch -p general --qos=normal --time=01:30:00 --job-name=evshape slurm/evalshape.sbatch
#   MORE="p1_ppg_gen p1_ppg_gen_robust" sbatch ... slurm/evalshape.sbatch     # also these Stage 3 runs, 5-minute-old reading
#
#SBATCH --job-name=p2a-evalshape
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --constraint="L40S|A6000|6000Ada|L40|A100_40GB|A100_80GB|A100_80G|H100|H200"
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${DATA:?set DATA=/path/to/the Stage 1 dataset when calling sbatch}"
DATA3="${DATA3:-${DATA}3}"
MORE="${MORE:-}"
echo "== node: $(hostname)  job: $SLURM_JOB_ID  restarts so far: ${SLURM_RESTART_COUNT:-0}  $(date -Is)"
ls "$DATA" > /dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p results/shape
DONE=""; MISSING=""

call() {    # call <name> <data folder> <run> <arguments for evaluate_shape.py ...>
  local name=$1 data=$2 run=$3 out t0=$SECONDS
  shift 3
  out="results/shape/$name.json"
  if [ -e "$out" ]; then echo "== $out exists, skipping"; DONE="$DONE $name"; return; fi
  if [ ! -e "runs/$run/best.pt" ] || [ ! -d "$data" ]; then echo "== MISSING runs/$run/best.pt or $data, skipping $name"; MISSING="$MISSING $name"; return; fi
  echo "== evaluate_shape.py $name: runs/$run/best.pt $*"
  .venv/bin/python scripts/evaluate_shape.py --data "$data" --workers 8 --ckpt "runs/$run/best.pt" "$@" --out "$out"
  echo "   took $((SECONDS - t0)) s"
  DONE="$DONE $name"
}

# PPG alone: regression, diffusion, the general model and its twin
call b1_s15k     "$DATA"  b1_s15k
call m1_s15k     "$DATA"  m1_s15k
call g1_twin     "$DATA3" g1_twin --visible ppg
call g1          "$DATA3" g1      --visible ppg
# with a reading: as numbers (diffusion, regression), and with its PPG (regression)
call m3_s15k     "$DATA"  m3_s15k --cal fixed
call r1_num      "$DATA"  r1_num  --cal fixed
call r1_ppg      "$DATA"  r1_ppg  --cal fixed
call p1_num_g30  "$DATA"  p1_num  --cal past --gap 30
call p1_ppg_g30  "$DATA"  p1_ppg  --cal past --gap 30
for run in $MORE; do
  call "${run}_g30" "$DATA" "$run" --cal past --gap 30
done
echo "EVALSHAPE_OK done:$DONE   missing:${MISSING:- none}"
