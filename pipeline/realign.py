"""
Rebuild labels from the saved graphs and traces of a batch run, after a change
in align.py. No analysis and no test suite is run again; the old work
directory is only read.

    python pipeline/realign.py --work ~/dl_work --out ~/dl_work/v2
    python pipeline/dataset.py --data ~/dl_work/v2/data --out ~/dl_work/v2/dataset --folds 5

``--out`` becomes a work directory of its own: ``data/`` (complete) and
``repos``, a link to the old one's. It must not exist.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from align import align, load_traces, write_outputs
from dataset import ok_projects


def realign(src: Path, dst: Path) -> dict:
    """One project directory of ``data/``; everything collect.py knew is kept."""
    dst.mkdir(parents=True)
    shutil.copy2(src / 'graph.json', dst)
    shutil.copytree(src / 'traces', dst / 'traces')
    old = json.loads((src / 'stats.json').read_text(encoding='utf-8'))
    headers, records = load_traces(dst / 'traces')
    rows, edges, stats = align(json.loads((dst / 'graph.json').read_text(encoding='utf-8')), records,
                               test_roots=tuple(old['test_roots']))
    stats |= {k: old[k] for k in ('project', 'ltb', 'test_roots', 'pytest_exit_code')}
    stats['trace_headers'] = headers
    write_outputs(dst, rows, edges, stats)
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='batch.py work directory')
    ap.add_argument('--out', required=True, type=Path, help='new work directory')
    args = ap.parse_args(argv)
    work, out = args.work.expanduser().resolve(), args.out.expanduser()
    out.mkdir(parents=True)
    names = ok_projects(work / 'data')
    for n in names:
        s = realign(work / 'data' / n, out / 'data' / n)
        print(n, s['dataset']['rows'], s['headroom']['non_test']['site_recall'])
    # which projects are in the dataset; its per-project `summary` is the old alignment's
    shutil.copy2(work / 'data' / 'runs.jsonl', out / 'data')
    (out / 'repos').symlink_to(work / 'repos')
    print(f'{len(names)} projects\n{out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
