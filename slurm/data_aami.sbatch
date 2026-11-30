#!/bin/bash
# PulseDB's AAMI test subset and its calibration subset (VitalDB only), from the same Kaggle dataset as the
# training data: VitalDB_AAMI_Test_Subset.mat (20 MB, 666 segments) and VitalDB_AAMI_Cal_Subset.mat (2.1 GB).
# Converts both into the Stage 1 data folder as splits aami_test and aami_cal, then joins them into the
# split `aami` (scripts/merge_splits.py), which is what the Stage 3 evaluation reads with --split aami.
# Nothing existing in the data folder is changed except subjects.json, which gains the new patient names.
#
# Safe to run again: finished downloads and conversions are skipped; the merge is always redone.
# With the two AAMI Info files in ext/pulsedb_info/ (VitalDB_AAMI_Test_Info.mat, VitalDB_AAMI_Cal_Info.mat)
# the job also adds the recording order to both parts before merging; without them it says so and goes on.
#
# Usage (from the repo folder; logs/ must exist):
#   sbatch -p general --qos=normal --time=01:00:00 --job-name=p2a-aami slurm/data_aami.sbatch
#
#SBATCH --job-name=p2a-aami
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=.venv/bin/python
KAGGLE=.venv/bin/kaggle
SLUG=weinanwangrutgers/pulsedb-balanced-training-and-testing
BASE="/data/user_data/$USER/p2a"
RAW="$BASE/raw"
DATA="$BASE/${DATA_NAME:-vital}"
INFO="${INFO:-ext/pulsedb_info}"
LOCAL="/scratch/$USER/p2a_unpack_$SLURM_JOB_ID"
mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/tmp/$USER-p2a_unpack_$SLURM_JOB_ID"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT

echo "== node: $(hostname)  job: $SLURM_JOB_ID  restarts so far: ${SLURM_RESTART_COUNT:-0}  $(date -Is)"
ls "$DATA/train/meta.npz" "$DATA/subjects.json" > /dev/null      # the Stage 1 data must be there
mkdir -p "$RAW/part"
df -h "$BASE" | tail -1
listed_size() { $KAGGLE datasets files "$SLUG" --csv | awk -F, -v f="$1" '$1 == f {print $2}'; }

for pair in "VitalDB_AAMI_Test_Subset.mat aami_test" "VitalDB_AAMI_Cal_Subset.mat aami_cal"; do
  set -- $pair; f=$1; split=$2
  if [ -e "$DATA/$split/meta.npz" ]; then echo "== $split already converted, skipping"; continue; fi
  if [ ! -e "$RAW/$f.zip" ] && [ ! -e "$RAW/$f" ]; then
    echo "== download $f"
    $KAGGLE datasets download "$SLUG" -f "$f" -p "$RAW/part" -q || { echo "DOWNLOAD FAILED: $f"; exit 1; }
    rm -f "$RAW/part/$f.zip.kaggle-partial"
    if [ -e "$RAW/part/$f.zip" ]; then mv "$RAW/part/$f.zip" "$RAW/$f.zip"; else mv "$RAW/part/$f" "$RAW/$f"; fi
  fi
  mat="$RAW/$f"
  if [ -e "$RAW/$f.zip" ]; then unzip -o -q "$RAW/$f.zip" -d "$LOCAL"; mat="$LOCAL/$f"; fi
  want=$(listed_size "$f"); got=$(stat -c %s "$mat")
  if [ "$want" != "$got" ]; then echo "SIZE MISMATCH for $f: listed $want bytes, got $got"; exit 1; fi
  echo "== convert $f -> $split"
  $PY scripts/prep_pulsedb.py --mat "$mat" --root "$DATA" --split "$split" --jobs 8
  rm -f "$LOCAL/$f"
done

# recording order, if the Info files are here
for pair in "VitalDB_AAMI_Test_Info.mat aami_test" "VitalDB_AAMI_Cal_Info.mat aami_cal"; do
  set -- $pair; f=$1; split=$2
  if [ -e "$DATA/$split/seg.npy" ]; then echo "== $split already has seg.npy"; continue; fi
  if [ -e "$INFO/$f" ]; then
    echo "== recording order for $split from $INFO/$f"
    $PY scripts/add_segment_order.py --info "$INFO/$f" --root "$DATA" --splits "$split" || echo "== ORDER FAILED for $split: going on without its recording order"
  else
    echo "== no $INFO/$f: $split gets no recording order (readings from the past cannot be tested yet)"
  fi
done

echo "== merge"
$PY scripts/merge_splits.py --root "$DATA" --pool aami_cal --targets aami_test --out aami --force
du -sh "$DATA"/aami* | sed 's/^/   /'
df -h "$BASE" | tail -1
echo "AAMI_DATA_OK $DATA/aami"
