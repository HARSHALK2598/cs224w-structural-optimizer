#!/usr/bin/env bash
# VM startup script: run sweep configs on a GPU and print each sweep's
# results.csv, summary.csv and env.json to the log, then power the VM off.
# The sweeps are the VM's metadata value `sweeps` (space-separated YAML paths)
# and the project branch its value `branch` (default main).
# Usage: see experiments/gcp/README.md.  WHEEL=cpu SWEEPS=... runs it locally.
set -uo pipefail
WHEEL="${WHEEL:-cu126}"
WORK="${WORK:-/opt/sweeps}"
[ -f "$WORK/done" ] && exit 0                     # run once, not on every boot
mkdir -p "$WORK" && cd "$WORK"
exec > >(tee -a "$WORK/log.txt") 2>&1
step() { echo "=== SWEEPS $* ==="; }
meta() {
  curl -sf -H 'Metadata-Flavor: Google' \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"
}
SWEEPS="${SWEEPS:-$(meta sweeps)}"; SWEEPS="${SWEEPS//,/ }"
BRANCH="${BRANCH:-$(meta branch || echo main)}"

step "start $(date -u) | branch $BRANCH | $SWEEPS"
if [ "$WHEEL" != cpu ]; then
  for _ in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
  nvidia-smi --query-gpu=name,memory.total --format=csv
fi
free -g | head -2
command -v git >/dev/null || (apt-get update -q && apt-get install -yq git)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh \
  | env UV_INSTALL_DIR=/usr/local/bin sh

git clone -q --depth 1 -b "$BRANCH" \
  https://github.com/HARSHALK2598/cs224w-structural-optimizer project
git clone -q --depth 1 -b contrib/structural-optimizer \
  https://github.com/HARSHALK2598/pytorch_geometric project/pytorch_geometric
cd project
uv venv -q .venv --python 3.12 && source .venv/bin/activate
uv pip install -q torch==2.12.0 --index-url "https://download.pytorch.org/whl/$WHEEL"
uv pip install -q pyg_lib -f "https://data.pyg.org/whl/torch-2.12.0+$WHEEL.html"
uv pip install -q -e ./pytorch_geometric relbench pytorch-frame pyyaml \
  sentence-transformers
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# Every 10 minutes: the newest training log line, to follow the run.
( while sleep 600; do
    f=$(ls -t experiments/results/sweeps/*/logs/*.log 2>/dev/null | head -1)
    [ -n "$f" ] && echo "PROGRESS $(date -u +%H:%M) $f: $(tail -n 1 "$f")"
    free -g | awk '/Mem/ {print "PROGRESS memory used " $3 " of " $2 " GB"}'
  done ) &

for cfg in $SWEEPS; do
  name=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$cfg")
  step "sweep $name $(date -u)"
  python experiments/sweep.py "$cfg" ${SWEEP_ARGS:-}
  echo "sweep exit code: $?"
  for f in results.csv summary.csv env.json failures.log; do
    p="experiments/results/sweeps/$name/$f"
    [ -f "$p" ] || continue
    echo "=== FILE $p ==="
    sed 's/^/| /' "$p"; echo
    echo "=== END $p ==="
  done
done

step "end $(date -u)"
touch "$WORK/done"
[ "$WHEEL" != cpu ] && shutdown -h now
