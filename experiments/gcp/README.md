# GPU check on Google Cloud

`cuda_test.sh` is a VM startup script. It installs CUDA torch and the PyG fork,
runs `test/contrib` (the device test then also runs on `cuda:0`) and one
`train.py --smoke` run, prints everything to the serial console, and powers the VM off.
A T4 VM (`n1-standard-4`) costs about $0.50 per hour; the script itself runs for a few minutes.

Run in Cloud Shell:

```bash
gcloud config set project cs224w-structural-optimizer
gcloud services enable compute.googleapis.com
curl -sLO https://raw.githubusercontent.com/HARSHALK2598/cs224w-structural-optimizer/main/experiments/gcp/cuda_test.sh
FAMILY=$(gcloud compute images list --project=deeplearning-platform-release \
  --filter="family~^common-cu12" --sort-by=~creationTimestamp --limit=1 \
  --format="value(family)")
gcloud compute instances create cuda-test --zone=us-central1-a \
  --machine-type=n1-standard-4 --accelerator=type=nvidia-tesla-t4,count=1 \
  --maintenance-policy=TERMINATE --boot-disk-size=100GB \
  --image-project=deeplearning-platform-release --image-family="$FAMILY" \
  --metadata=install-nvidia-driver=True \
  --metadata-from-file=startup-script=cuda_test.sh
```

If the zone has no T4 free, use `us-central1-b`, `us-west1-b` or `us-east1-c` in this
command and the ones below.

Follow the run, then delete the VM:

```bash
gcloud compute instances get-serial-port-output cuda-test --zone=us-central1-a \
  | grep -E "CUDA_TEST|passed|failed|exit code|cuda True|smoke|PASSED|FAILED|Error"
gcloud compute instances delete cuda-test --zone=us-central1-a --quiet
```

## Result (2026-12-07, `g2-standard-4`, NVIDIA L4, us-central1-c)

`torch 2.12.0+cu126`, CUDA available. `test/contrib`: 94 passed, 10 skipped
(`test_structural_optimizer_device` passed on `cpu` and `cuda:0`).
`train.py --task driver-top3 --smoke` on the GPU: exit code 0. The script ran for
2 minutes. No T4 was free in any of more than a dozen zones tried that day; the L4 command is the T4 one with
`--machine-type=g2-standard-4 --accelerator=type=nvidia-l4,count=1`.
The script's output is in Cloud Logging once the VM is off:
`gcloud logging read 'resource.type="gce_instance" AND "startup-script:"'
--freshness=3h --format="value(jsonPayload.message)"`.

## Sweeps on a GPU (`run_sweeps.sh`)

Runs the sweep configs named in the VM's `sweeps` metadata (comma-separated), from the
project branch in `branch`, then prints each sweep's `results.csv`, `summary.csv` and
`env.json` to the log and powers the VM off. An L4 with 64 GB RAM (`g2-standard-16`) costs
about $1.20 per hour; `--max-run-duration` stops the VM after 12 hours whatever happens.
`^;^` makes `;` the separator between metadata keys, so `sweeps` can hold commas.

```bash
curl -sLO https://raw.githubusercontent.com/HARSHALK2598/cs224w-structural-optimizer/step/gpu-runs/experiments/gcp/run_sweeps.sh
gcloud compute instances create sweeps --zone=us-central1-c \
  --machine-type=g2-standard-16 --accelerator=type=nvidia-l4,count=1 \
  --maintenance-policy=TERMINATE --boot-disk-size=200GB \
  --max-run-duration=12h --instance-termination-action=STOP \
  --image-project=deeplearning-platform-release --image-family="$FAMILY" \
  --metadata="^;^install-nvidia-driver=True;branch=step/gpu-runs;sweeps=experiments/sweeps/gpu_driver-top3.yaml,experiments/sweeps/gpu_driver-dnf.yaml,experiments/sweeps/released_rel-stack_user-engagement.yaml" \
  --metadata-from-file=startup-script=run_sweeps.sh
```

Progress (every 10 minutes) and the result files, from Cloud Logging:

```bash
gcloud logging read 'labels."compute.googleapis.com/resource_name"="sweeps" AND "startup-script:"' \
  --freshness=1d --limit=5000 --format="value(jsonPayload.message)" | tac \
  | sed 's/^startup-script: //' | grep -E "^(===|\| |\[|PROGRESS|sweep exit|torch|Traceback)"
```
