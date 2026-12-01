#!/bin/bash
# Evaluations of the models of other groups (p2a/outside.py), one after another,
# with the same scripts, segments and checker as our own models.
# Safe to run again: a call whose output exists is skipped, so a requeued job continues where it stopped.
#
# Usage (from the repo folder; logs/ must exist):
#   export DATA=/data/user_data/$USER/p2a/vital
#   SET=unicardio sbatch --job-name=out-uc  slurm/outside_eval.sbatch     # after slurm/outside_setup.sbatch
#   SET=ppg2abp   sbatch --job-name=out-p2a slurm/outside_eval.sbatch     # after the ppg2abp training run
#   SET=unicardio FULL=1 sbatch ...     also the 7,200 segments with the 50-step sampler (hours; see the setup log)
#
# SET=unicardio, in this order (the quick ones first):
#   shape, fast sampler        results/shape/unicardio_ddim6.json            2,400 segments, 19 draws
#   level, fast sampler        results/n7200_k19_s50/unicardio_ddim6.json    7,200 segments, 19 draws
#   AAMI, subtraction          results/refcal_aami/diff_unicardio/           reading + f(PPG now) - f(PPG at the reading)
#   test, subtraction, 5 min   results/refcal/diff_unicardio/past_g30.*
#   shape, 50-step sampler     results/shape/unicardio.json                  the sampler of the authors' test script
#   level, 50-step sampler     results/n7200_k19_s50/unicardio.json          only with FULL=1
# SET=ppg2abp:
#   level                      results/n7200_k19_s50/ppg2abp_s15k.json
#   shape                      results/shape/ppg2abp_s15k.json
#   test and AAMI, subtraction results/refcal/diff_ppg2abp/  results/refcal_aami/diff_ppg2abp/
#
#SBATCH --job-name=p2a-outside-eval
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --constraint="L40S|A6000|6000Ada|L40|A100_40GB|A100_80GB|A100_80G|H100|H200"
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${DATA:?set DATA=/path/to/the Stage 1 dataset when calling sbatch}"
: "${SET:?set SET=unicardio or SET=ppg2abp}"
OUTSIDE="${OUTSIDE:-/data/user_data/$USER/p2a/outside}"
PY=.venv/bin/python
E="--n 7200 --k 19 --steps 50"
echo "== node: $(hostname)  job: $SLURM_JOB_ID  restarts so far: ${SLURM_RESTART_COUNT:-0}  SET=$SET  $(date -Is)"
ls "$DATA" > /dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p results/shape results/n7200_k19_s50
DONE=""

call() {    # call <file that marks it done> <script> <arguments ...>
  local mark=$1 script=$2 t0=$SECONDS
  shift 2
  if [ -e "$mark" ]; then echo "== $mark exists, skipping"; DONE="$DONE $mark"; return; fi
  echo "== $script $*"
  $PY "scripts/$script" --data "$DATA" --workers 8 "$@"
  echo "   took $((SECONDS - t0)) s"
  DONE="$DONE $mark"
}
like() {    # like <files ...>: those that exist, as the --like list of diff_baseline.py
  local f out=""
  for f in "$@"; do if [ -e "$f" ]; then out="$out $f"; else echo "   (not there, left out: $f)" >&2; fi; done
  echo "$out"
}

case "$SET" in
unicardio)
  FAST="$OUTSIDE/runs/unicardio_ddim6/best.pt"; SLOW="$OUTSIDE/runs/unicardio/best.pt"
  [ -e "$FAST" ] && [ -e "$SLOW" ] || { echo "no UniCardio checkpoints in $OUTSIDE/runs: run slurm/outside_setup.sbatch first"; exit 2; }
  call results/shape/unicardio_ddim6.json evaluate_shape.py --ckpt "$FAST" --out results/shape/unicardio_ddim6.json
  call results/n7200_k19_s50/unicardio_ddim6.json evaluate.py --ckpt "$FAST" $E --out results/n7200_k19_s50/unicardio_ddim6.json
  L=$(like results/refcal_aami/r1_ppg/fixed.npz results/refcal_aami/p1_ppg/past_g30.npz)
  [ -n "$L" ] && call results/refcal_aami/diff_unicardio/fixed.json diff_baseline.py --split aami --ckpt "$FAST" \
      --name diff_unicardio --results results/refcal_aami --like $L
  L=$(like results/refcal/p1_ppg/past_g30.npz)
  [ -n "$L" ] && call results/refcal/diff_unicardio/past_g30.json diff_baseline.py --ckpt "$FAST" --name diff_unicardio --like $L
  call results/shape/unicardio.json evaluate_shape.py --ckpt "$SLOW" --out results/shape/unicardio.json
  if [ "${FULL:-0}" = 1 ]; then
    call results/n7200_k19_s50/unicardio.json evaluate.py --ckpt "$SLOW" $E --out results/n7200_k19_s50/unicardio.json
  fi
  ;;
ppg2abp)
  CK="$OUTSIDE/runs/ppg2abp_s15k/best.pt"
  [ -e "$CK" ] || { echo "no $CK: train it first: scripts/train.py --mode reg --arch ppg2abp --steps 15000 --out $OUTSIDE/runs/ppg2abp_s15k"; exit 2; }
  mkdir -p runs/ppg2abp_s15k      # small text records into the repository's runs/ folder, as for every other run
  cp "$OUTSIDE/runs/ppg2abp_s15k/args.json" "$OUTSIDE/runs/ppg2abp_s15k/log.jsonl" runs/ppg2abp_s15k/
  call results/n7200_k19_s50/ppg2abp_s15k.json evaluate.py --ckpt "$CK" $E --out results/n7200_k19_s50/ppg2abp_s15k.json
  call results/shape/ppg2abp_s15k.json evaluate_shape.py --ckpt "$CK" --out results/shape/ppg2abp_s15k.json
  L=$(like results/refcal/r1_ppg/fixed.npz results/refcal/p1_ppg/past_g*.npz)
  [ -n "$L" ] && call results/refcal/diff_ppg2abp/fixed.json diff_baseline.py --ckpt "$CK" --name diff_ppg2abp --like $L
  L=$(like results/refcal_aami/r1_ppg/fixed.npz results/refcal_aami/r1_ppg/noise8.npz results/refcal_aami/p1_ppg/past_g*.npz)
  [ -n "$L" ] && call results/refcal_aami/diff_ppg2abp/fixed.json diff_baseline.py --split aami --ckpt "$CK" \
      --name diff_ppg2abp --results results/refcal_aami --like $L
  ;;
*) echo "unknown SET=$SET"; exit 2 ;;
esac
echo "OUTSIDE_EVAL_OK SET=$SET done:$DONE"
