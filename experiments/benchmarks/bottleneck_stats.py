r"""What the trained bottleneck keeps, per table: for every row v entering the
bottleneck, mu_v and sigma_v (per channel), summarized as the median sigma,
the median |mu|, their ratio |mu| / sigma (signal to noise) and the KL per row.

    python experiments/benchmarks/bottleneck_stats.py <checkpoint.pt> [split]
"""
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sweep  # noqa: E402
import train  # noqa: E402


def main():
    path, split = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'val')
    ck = torch.load(path, weights_only=False)
    skip = {'config', 'smoke', 'results'}
    args = train.parse_args(
        sweep.to_argv({k: v for k, v in ck['args'].items() if k not in skip}))
    dataset = train.load_dataset(args.dataset)
    task = dataset.load_task(args.task)
    data, col_stats = train.load_graph(dataset, task, args.text_embedder,
                                       torch.device('cpu'), args.full_db,
                                       not args.all_rows_col_stats)
    data = train.prepare_graph(data, args)
    model = train.build_model(args, data, col_stats, 1, task.entity_table)
    model.load_state_dict(ck['model'])
    if ck.get('gate_threshold') is not None:
        train.set_gate_threshold(model, ck['gate_threshold'])
    model.eval()
    vib = model.vib
    seen = defaultdict(lambda: defaultdict(list))

    def capture(module, inputs):
        for node_type, x in inputs[0].items():
            if node_type not in vib.mu or x.size(0) == 0:
                continue
            mu = vib.mu[node_type](x)
            logvar = vib.logvar[node_type](x).clamp(-10, 10)
            sigma = (0.5 * logvar).exp()
            kl = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1).sum(-1)
            s = seen[node_type]
            s['sigma'].append(sigma.flatten())
            s['mu'].append(mu.abs().flatten())
            s['ratio'].append((mu.abs() / sigma).flatten())
            s['kl'].append(kl)
            s['h'].append(x.abs().flatten())

    vib.register_forward_pre_hook(capture)
    with torch.no_grad():
        for batch in train.make_loaders(data, task, args)[split]:
            model(batch, task.entity_table)

    print(f'{args.task}, {split} split, beta_vib {args.beta_vib}: medians '
          f'over rows and channels')
    print(f"{'table':24s} {'rows':>8s} {'|h| in':>7s} {'sigma':>7s} "
          f"{'|mu|':>7s} {'|mu|/sigma':>10s} {'KL/row':>8s}")
    for node_type, s in sorted(seen.items()):
        cat = {k: torch.cat(v) for k, v in s.items()}
        print(f"{node_type:24s} {cat['kl'].numel():8d} "
              f"{cat['h'].median():7.3f} {cat['sigma'].median():7.3f} "
              f"{cat['mu'].median():7.3f} {cat['ratio'].median():10.3f} "
              f"{cat['kl'].median():8.2f}")


if __name__ == '__main__':
    main()
