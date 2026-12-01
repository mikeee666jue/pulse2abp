#!/bin/bash
# Models of other groups (p2a/outside.py): fetch their code and UniCardio's released
# weights onto the data disk, run the wrapper tests against the real code, turn the weights into two
# checkpoints, and check and time them on validation segments.
# Nothing of this goes into the repository or the home directory, except three small Python packages in
# .venv if they are missing (hydra-core, omegaconf, pyyaml; MD-ViSCo's and UniCardio's code import them).
# Safe to run again: it skips what is already there.
#
# Usage (from the repo folder; logs/ must exist):
#   export DATA=/data/user_data/$USER/p2a/vital
#   sbatch slurm/outside_setup.sbatch
#   WEIGHTS=/path/to/no_compress799.pth sbatch slurm/outside_setup.sbatch     # the file fetched by hand
# Afterwards:  OUTSIDE=/data/user_data/$USER/p2a/outside   with UniCardio/  MD-ViSCo/  weights/  runs/
#
#SBATCH --job-name=p2a-outside-setup
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --constraint="L40S|A6000|6000Ada|L40|A100_40GB|A100_80GB|A100_80G|H100|H200"
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${DATA:?set DATA=/path/to/prepared/dataset when calling sbatch}"
PY=.venv/bin/python
OUTSIDE="${OUTSIDE:-/data/user_data/$USER/p2a/outside}"
# The commits the wrappers were written and tested against (2026-11-29).
UC_URL=https://github.com/thu-ml/UniCardio.git;  UC_SHA=980e63bbdadae7335dd44faa4cccd0791530a45c
MV_URL=https://github.com/fr-meyer/MD-ViSCo.git; MV_SHA=e8b3a7ef450bba84e827452c8a8b31ed71bcdb2a
# The folder linked under "Pretrained Model" in UniCardio's README, asked for as one zip file (dl=1).
W_URL='https://www.dropbox.com/scl/fo/4tnumdlwg48fcurk1bxnp/AMrluHHcl3xuLrgoriJfAu8?rlkey=nn9z0t7l5j8254uze4o53xnte&st=qvetpwvu&dl=1'
W_NAME=no_compress799.pth

echo "== node: $(hostname)  job: $SLURM_JOB_ID  $(date -Is)"
ls "$DATA" > /dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$OUTSIDE/weights" "$OUTSIDE/runs"
df -h "$OUTSIDE" | tail -1

fetch() {    # fetch <url> <commit> <folder>: exactly that commit, nothing else
  local url=$1 sha=$2 dir=$3
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" != "$sha" ]; then
    mkdir -p "$dir"
    git -C "$dir" init -q
    git -C "$dir" remote add origin "$url" 2>/dev/null || git -C "$dir" remote set-url origin "$url"
    git -C "$dir" fetch -q --depth 1 origin "$sha"
    git -C "$dir" checkout -q FETCH_HEAD
  fi
  echo "$dir  $(git -C "$dir" log -1 --format='%H  %cd')  $(du -sh "$dir" | cut -f1)"
}
echo "== code of the two other groups"
fetch "$UC_URL" "$UC_SHA" "$OUTSIDE/UniCardio"
fetch "$MV_URL" "$MV_SHA" "$OUTSIDE/MD-ViSCo"

echo "== packages their code imports"
$PY -c "import hydra, omegaconf, yaml" 2>/dev/null || $PY -m pip install -q hydra-core omegaconf pyyaml
$PY -c "import hydra, omegaconf, yaml; print('hydra-core', hydra.__version__, ' omegaconf', omegaconf.__version__, ' pyyaml', yaml.__version__)"

echo "== UniCardio's released weights"
W="$OUTSIDE/weights/$W_NAME"
if [ -n "${WEIGHTS:-}" ]; then
  cp -n "$WEIGHTS" "$W"
elif [ ! -s "$W" ]; then
  if curl -fsSL -o "$OUTSIDE/weights/unicardio.zip.part" "$W_URL"; then
    mv "$OUTSIDE/weights/unicardio.zip.part" "$OUTSIDE/weights/unicardio.zip"
    ls -la "$OUTSIDE/weights/unicardio.zip"
    $PY - "$OUTSIDE/weights/unicardio.zip" "$OUTSIDE/weights" "$W_NAME" <<'EOF'
import sys, zipfile
from pathlib import Path
src, dst, want = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
with zipfile.ZipFile(src) as z:
    names = [n for n in z.namelist() if not n.endswith("/")]
    print("in the zip:", names)
    hit = [n for n in names if Path(n).name == want]
    if len(hit) != 1:
        raise SystemExit(f"expected exactly one {want} in the zip")
    (dst / want).write_bytes(z.read(hit[0]))        # only this file, written under a fixed name
EOF
  else
    echo "download failed"
  fi
fi
if [ ! -s "$W" ]; then
  echo "WEIGHTS_MISSING: could not get $W_NAME. Open the 'Pretrained Model' link in $OUTSIDE/UniCardio/README.md in a"
  echo "browser, download $W_NAME, copy it to the cluster and run this job again with WEIGHTS=/path/to/$W_NAME"
  exit 3
fi
ls -la "$W"

echo "== wrapper tests with the real code (random weights, CPU)"
UNICARDIO_REPO="$OUTSIDE/UniCardio" MDVISCO_REPO="$OUTSIDE/MD-ViSCo" $PY -m pytest tests/test_outside.py -q -rs

echo "== checkpoints, check and timing"
$PY scripts/outside_setup.py --repo "$OUTSIDE/UniCardio" --weights "$W" --out "$OUTSIDE/runs" --data "$DATA"
# small text records into the repository's runs/ folder, as for every other run
for name in unicardio unicardio_ddim6; do
  mkdir -p "runs/$name" && cp "$OUTSIDE/runs/$name/args.json" "runs/$name/args.json"
done
du -sh "$OUTSIDE"/* | sed 's/^/   /'
echo "OUTSIDE_SETUP_OK"
