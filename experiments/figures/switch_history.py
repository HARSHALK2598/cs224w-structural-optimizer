r"""Every switch's probability sigmoid(logit) after each training epoch, for
one structural-optimizer run with the released driver-top3 settings
(blog Figure 2).

    python experiments/figures/switch_history.py  # writes switch_history.json
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'results/switch_history'
ARGV = [  # The full model of sweeps/gpu_driver-top3.yaml (released settings).
    '--model', 'filter', '--seed', '0', '--epochs', '50', '--lr', '0.003',
    '--weight-decay', '0.0', '--batch-size', '256', '--num-neighbors', '16',
    '--channels', '64', '--num-layers', '1', '--temporal-strategy', 'last',
    '--dedup-encoder', '--nan-safe-numerical', '--full-db', '--strict-time',
    '--gate-init', '2.0', '--gate-temperature', '1.0',
    '--gate-temperature-end', '0.5', '--gate-warmup-epochs', '10',
    '--column-switches', 'channel', '--lambda-col', '0.1',
    '--lambda-table', '0.0001', '--inject', 'temporal,twohop,knn,behavioral',
    '--template-gates', '--lambda-template', '0.001', '--beta-vib', '0.001',
    '--knn-n', '25', '--temporal-m', '3', '--behavioral-threshold', '0.95'
]


def sigmoids(model):
    s = model.gate_summary()
    out = {f'table/{t}': v['sigmoid'] for t, v in s['tables'].items()}
    out.update({f'column/{t}/{c}': v['sigmoid']
                for t, cols in s['columns'].items() for c, v in cols.items()})
    out.update({f'edge/{e}': v['sigmoid']
                for e, v in s['templates'].items()})
    return out


def main():
    args = train.parse_args(ARGV)
    train.seed_everything(args.seed)
    device = torch.device('cpu')
    dataset = train.load_dataset(args.dataset)
    task = dataset.load_task(args.task)
    data, col_stats = train.load_graph(dataset, task, args.text_embedder,
                                       device, args.full_db,
                                       not args.all_rows_col_stats)
    data = train.prepare_graph(data, args)
    spec = train.task_spec(task)
    loaders = train.make_loaders(data, task, args)
    model = train.build_model(args, data, col_stats, spec.out_channels,
                              task.entity_table)
    optimizer = train.make_optimizer(model, args)
    history = [dict(epoch=0, **sigmoids(model))]
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        for gate in train.gates_of(model):  # The schedule, as in train.fit.
            gate.temperature = train.gate_temperature(args, epoch)
        train.train_epoch(model, loaders['train'], optimizer, spec,
                          task.entity_table, device,
                          args.max_steps_per_epoch)
        history.append(dict(epoch=epoch, **sigmoids(model)))
        lowest = min(list(history[-1].values())[1:])
        print(f'epoch {epoch:02d}  min {lowest:.3f}'
              f'  ({time.time() - start:.0f} s)', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'switch_history.json').write_text(
        json.dumps(dict(argv=ARGV, history=history), indent=1))


if __name__ == '__main__':
    main()
