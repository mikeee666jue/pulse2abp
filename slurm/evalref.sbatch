#!/bin/bash
# Stage 3 evaluations for one or more runs, one after another (scripts/evaluate_ref.py).
# Regression models take seconds per call, so one job covers many calls.
#
#   SET=fixed (default)   the Stage 1 test: 7,200 segments, the same readings as M3
#       fixed, none, other, far, noise8                for every run
#       fixed_numbers  (--no-ref-ppg)                  runs trained with reference PPGs
#       fixed_n1, fixed_n2  (--refs 1, --refs 2)       runs trained with 3 references
#   SET=past              readings from the past by age (needs seg.npy in the data folder)
#       past_g<G>, past_g<G>_blind for G in 1 3 6 15 30 60 120 240 segments, --refs $PAST_REFS (default 1);
#       with PAST_REFS other than 1 the names end in _r<PAST_REFS>
#
# Outputs: results/refcal/<run>/<name>.json, .npz and, where a reading is given, <name>_hold.npz.
# Safe to run again: a call whose .json exists is skipped.
#
# Usage (from the repo folder; logs/ must exist):
#   export DATA=/data/user_data/$USER/p2a/vital
#   RUNS="r1_num r1_ppg" sbatch -p general --qos=normal --time=00:30:00 --job-name=evref slurm/evalref.sbatch
#   RUNS="p1_num p1_ppg" SET=past sbatch -p general --qos=normal --time=01:00:00 --job-name=evref-past slurm/evalref.sbatch
#
#SBATCH --job-name=p2a-evalref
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
: "${RUNS:?set RUNS to one or more folders under runs/, separated by spaces}"
SET="${SET:-fixed}"
PAST_REFS="${PAST_REFS:-1}"
case "$SET" in fixed|past) ;; *) echo "SET must be fixed or past"; exit 2 ;; esac
echo "== node: $(hostname)  job: $SLURM_JOB_ID  restarts so far: ${SLURM_RESTART_COUNT:-0}  $(date -Is)"
echo "== runs: $RUNS  set: $SET"
ls "$DATA" > /dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

arg() { .venv/bin/python -c "import json,sys; print(json.load(open('runs/$1/args.json'))['$2'])"; }

call() {    # call <run> <name> <arguments for evaluate_ref.py ...>
  local run=$1 name=$2 out t0=$SECONDS
  shift 2
  out="results/refcal/$run/$name.json"
  if [ -e "$out" ]; then echo "== $out exists, skipping"; return; fi
  echo "== evaluate_ref.py $run $* --out $out"
  .venv/bin/python scripts/evaluate_ref.py --data "$DATA" --workers 8 --ckpt "runs/$run/best.pt" "$@" --out "$out"
  echo "   took $((SECONDS - t0)) s"
}

for run in $RUNS; do
  ls "runs/$run/best.pt" > /dev/null
  mkdir -p "results/refcal/$run"
  if [ "$SET" = fixed ]; then
    call "$run" fixed
    call "$run" none   --cal none
    call "$run" other  --cal other
    call "$run" far    --cal far
    call "$run" noise8 --cal-noise 8
    [ "$(arg "$run" no_ref_ppg)" = True ] || call "$run" fixed_numbers --no-ref-ppg
    if [ "$(arg "$run" refs)" -ge 3 ]; then
      call "$run" fixed_n1 --refs 1
      call "$run" fixed_n2 --refs 2
    fi
  else
    suffix=""; [ "$PAST_REFS" = 1 ] || suffix="_r$PAST_REFS"
    for g in 1 3 6 15 30 60 120 240; do
      call "$run" "past_g${g}${suffix}"       --cal past --gap "$g" --refs "$PAST_REFS"
      call "$run" "past_g${g}${suffix}_blind" --cal past --gap "$g" --refs "$PAST_REFS" --blind
    done
  fi
done
echo "EVALREF_OK $RUNS $SET"
