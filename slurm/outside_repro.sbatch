#!/bin/bash
# UniCardio on its authors' own data, through our wrapper (scripts/outside_repro_unicardio.py).
set -euo pipefail
cd "$HOME/pulse2abp"
OUTSIDE=/data/user_data/$USER/p2a/outside
DATA=/data/user_data/$USER/p2a/vital
T=""
if [ -d /scratch ] && mkdir -p "/scratch/$USER/ucrepro" 2>/dev/null; then
  free=$(df -Pk /scratch | awk 'NR==2{print $4}')
  [ "${free:-0}" -gt 8000000 ] && T="/scratch/$USER/ucrepro"
fi
[ -z "$T" ] && { T="$OUTSIDE/tmp_ucrepro"; mkdir -p "$T"; }
echo "== node $(hostname)  job $SLURM_JOB_ID  tmp $T  $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ls "$DATA" > /dev/null
PYTHONPATH=$OUTSIDE/pylib .venv/bin/python scripts/outside_repro_unicardio.py \
  --zip "$OUTSIDE/weights/unicardio.zip" --repo "$OUTSIDE/UniCardio" --weights "$OUTSIDE/weights/no_compress799.pth" \
  --data "$DATA" --tmp "$T" --out results/outside_repro/unicardio_own_data.json
rmdir "$T" 2>/dev/null || true
echo "== done $(date -Is)"
