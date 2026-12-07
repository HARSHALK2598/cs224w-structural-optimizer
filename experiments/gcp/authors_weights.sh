#!/usr/bin/env bash
# VM startup script: score the authors' released model on one task.
# Runs their code (cy623/Structural_Optimizer_RDL at AUTHORS_COMMIT, unmodified,
# not part of this repository) with their released weights: `main.py --mode
# prepare` builds their graph, `--mode predict` writes test probabilities, and
# experiments/benchmarks/score_authors_predictions.py scores them on RelBench's
# test labels. Prints the result to the log, then powers the VM off.
# The task is the VM's metadata value `task` ("<dataset> <task>").
# Usage: see experiments/gcp/README.md.  WHEEL=cpu TASK=... runs it locally.
set -uo pipefail
WHEEL="${WHEEL:-cu126}"
WORK="${WORK:-/opt/authors}"
AUTHORS_COMMIT=030b07ccf2b2eb43236a32e900e0f676448fe8f2
WEIGHTS=https://github.com/cy623/Structural_Optimizer_RDL/releases/download/model_weight/structural_optimizer_rdl_weights.zip
[ -f "$WORK/done" ] && exit 0
mkdir -p "$WORK" && cd "$WORK"
exec > >(tee -a "$WORK/log.txt") 2>&1
step() { echo "=== AUTHORS $* ==="; }
meta() {
  curl -sf -H 'Metadata-Flavor: Google' \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"
}
TASK="${TASK:-$(meta task || echo 'rel-stack user-engagement')}"
read -r DATASET NAME <<< "$TASK"

step "start $(date -u) | $DATASET $NAME"
GPU=cpu
if [ "$WHEEL" != cpu ]; then
  for _ in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
  nvidia-smi --query-gpu=name --format=csv,noheader && GPU=0
fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh \
  | env UV_INSTALL_DIR=/usr/local/bin sh

git clone -q https://github.com/cy623/Structural_Optimizer_RDL authors
git -C authors checkout -q "$AUTHORS_COMMIT"
git clone -q --depth 1 \
  https://github.com/HARSHALK2598/cs224w-structural-optimizer project

# Their environment (as their install.sh, with uv): torch 2.7.1 + PyG wheels.
cd authors
uv venv -q .venv --python 3.12
PIP="uv pip install -q --python .venv/bin/python"
$PIP torch==2.7.1 --index-url "https://download.pytorch.org/whl/$WHEEL"
$PIP "pyg-lib==0.4.0+pt27$WHEEL" "torch-scatter==2.1.2+pt27$WHEEL" \
  "torch-sparse==0.6.18+pt27$WHEEL" \
  --find-links "https://data.pyg.org/whl/torch-2.7.0+$WHEEL.html"
$PIP -r requirements.txt
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
curl -sSL -o /tmp/weights.zip "$WEIGHTS"
.venv/bin/python -c "import zipfile; zipfile.ZipFile('/tmp/weights.zip').extractall('outputs')"

for mode in prepare predict; do
  step "$mode $(date -u)"
  .venv/bin/python main.py --mode "$mode" --dataset "$DATASET" --task "$NAME" \
    --gpu "$GPU" 2>&1 | grep -v 'it/s]'
  echo "$mode exit code: ${PIPESTATUS[0]}"
done

step "score $(date -u)"
cd ../project
uv venv -q .score --python 3.12
uv pip install -q --python .score/bin/python pandas pyarrow scikit-learn pyyaml
.score/bin/python experiments/benchmarks/score_authors_predictions.py \
  --predictions ../authors/outputs/predictions \
  --data_root ../authors/data/raw --out "$WORK/results.csv"
echo "=== FILE authors_weights/results_${DATASET}_${NAME}.csv ==="
sed 's/^/| /' "$WORK/results.csv"; echo
echo "=== END authors_weights/results_${DATASET}_${NAME}.csv ==="

step "end $(date -u)"
touch "$WORK/done"
[ "$WHEEL" != cpu ] && shutdown -h now
