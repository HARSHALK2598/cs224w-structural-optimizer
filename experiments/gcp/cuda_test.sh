#!/usr/bin/env bash
# VM startup script: run the contrib tests and a short training run on a GPU,
# print the results to the serial console, then power the VM off.
# Usage: see experiments/gcp/README.md.  WHEEL=cpu runs the same steps without a GPU.
set -uo pipefail
WHEEL="${WHEEL:-cu126}"
WORK="${WORK:-/opt/cuda_test}"
[ -f "$WORK/done" ] && exit 0                     # run once, not on every boot
mkdir -p "$WORK" && cd "$WORK"
exec > >(tee -a "$WORK/log.txt") 2>&1
step() { echo "=== CUDA_TEST $* ==="; }

step "start $(date -u)"
if [ "$WHEEL" != cpu ]; then
  for _ in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
  nvidia-smi
fi
command -v git >/dev/null || (apt-get update -q && apt-get install -yq git)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

git clone -q --depth 1 https://github.com/HARSHALK2598/cs224w-structural-optimizer project
git clone -q --depth 1 -b contrib/structural-optimizer \
  https://github.com/HARSHALK2598/pytorch_geometric project/pytorch_geometric
cd project
uv venv -q .venv --python 3.12 && source .venv/bin/activate
uv pip install -q torch==2.12.0 --index-url "https://download.pytorch.org/whl/$WHEEL"
uv pip install -q pyg_lib -f "https://data.pyg.org/whl/torch-2.12.0+$WHEEL.html"
uv pip install -q -e "./pytorch_geometric[test]" relbench pytorch-frame pytest \
  sentence-transformers
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

step "tests"
(cd pytorch_geometric && python -m pytest test/contrib -q -rs -p no:cacheprovider)
echo "pytest exit code: $?"
(cd pytorch_geometric && python -m pytest -q -p no:cacheprovider -v \
  test/contrib/nn/models/test_structural_optimizer.py -k device)

step "training"
python scripts/download_data.py --dataset rel-f1 >/dev/null
python experiments/train.py --task driver-top3 --smoke
echo "train exit code: $?"

step "end $(date -u)"
touch "$WORK/done"
[ "$WHEEL" != cpu ] && shutdown -h now
