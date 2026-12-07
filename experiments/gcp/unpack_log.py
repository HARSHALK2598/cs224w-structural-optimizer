"""Rebuild the result files that `run_sweeps.sh` printed to the VM's log.

Reads the output of the README's `gcloud logging read ...` command (a text
file, possibly with long lines broken by the terminal), joins broken lines,
writes every `=== FILE <path> ===` block to <path> under --root, and checks
each results.csv: every row has as many fields as the header, and the mean
test score per setting matches the printed summary.csv.

Usage: python experiments/gcp/unpack_log.py log.txt [--root .]
"""
import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path
from statistics import mean

STARTS = ('| ', '|\t', '=== ', '[', 'PROGRESS', 'sweep exit', 'torch')


def join_lines(text: str):
    lines = []
    for line in text.splitlines():
        if line in ('|', '') or line.startswith(STARTS) or not lines:
            lines.append(line)
        else:  # The terminal broke a long line here.
            lines[-1] += line
    return lines


def blocks(lines):
    path, body = None, []
    for line in lines:
        if line.startswith('=== FILE '):
            path, body = line[9:-4], []
        elif line.startswith('=== END ') and path:
            yield path, body
            path = None
        elif path is not None and line.startswith('|'):
            body.append(line[2:])


def check(files):
    for path, text in files.items():
        if not path.endswith('results.csv'):
            continue
        rows = list(csv.reader(io.StringIO(text)))
        header, rows = rows[0], [r for r in rows[1:] if r]
        bad = [r[0] for r in rows if len(r) != len(header)]
        assert not bad, f'{path}: wrong field count in {bad}'
        test = defaultdict(list)
        for row in map(lambda r: dict(zip(header, r)), rows):
            setting = row['run_id'].rsplit('_seed', 1)[0]
            test[setting].append(float(row['test_roc_auc']))
        summary = files.get(path.replace('results.csv', 'summary.csv'), '')
        for row in csv.DictReader(io.StringIO(summary)):
            got = round(mean(test[row['setting']]), 4)
            assert abs(got - float(row['test_mean'])) < 1e-4, (path, row)
        print(f'{path}: {len(rows)} rows, means match summary.csv')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('log')
    parser.add_argument('--root', default='.')
    args = parser.parse_args()
    files = {
        path: '\n'.join(body).rstrip('\n') + '\n'
        for path, body in blocks(join_lines(Path(args.log).read_text()))
    }
    check(files)
    for path, text in files.items():
        out = Path(args.root) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print('wrote', out)


if __name__ == '__main__':
    main()
