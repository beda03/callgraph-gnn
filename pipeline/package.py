"""
Make the data package that is shared next to this repository.

    python pipeline/package.py --work ~/dl_work/v2 --out ~/dl_work/share/callgraph-gnn-data

LTB is not public, so the graphs it made are shared instead. The package is a
work directory: every script that takes ``--work`` runs on it, except the ones
that need the projects' source code (embed.py, pycg_run.py) or LTB
(collect.py, batch.py). ``reproduce.py`` recomputes the paper's main results
from it.

Left out or changed, because no experiment reads it:
  graph.json    docstrings, decorators and default values; ``callee_obj`` is cut
                to ``MAX_TEXT`` characters (some held whole functions)
  labels.jsonl  ``callee_obj`` cut in the same way
  everywhere    local addresses (where LTB was installed from, where a project lay)
What remains of the projects' code: names, signatures and the text of the call
expressions. Each project's licence files are copied to ``licences/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import runs

ROOT = Path(__file__).resolve().parent.parent
MAX_TEXT = 200
RUNS = {                                # run → files; a manifest always goes along
    'step1-pycg': ('*.json', '*.jsonl'),
    'step1-candidates': ('*.json', '*.jsonl', 'report.md'),
    'step2-baselines-r2': ('*.json', '*.jsonl', 'report.md'),
    'step3-embeddings': ('*.json', '*.npy'),
    'step4-models-cpu': ('*.json', '*.jsonl', '*.pt', 'report.md'),
    'step5-edges': ('*.json', 'report.md'),
    'step6-ablations': ('*.json', '*.jsonl', 'report.md'),
    'step6-ablations-extra': ('*.json', '*.jsonl', 'report.md', 'candidates-pycg_free/*'),
}


def slim_graph(graph: dict) -> dict:
    nodes = []
    for n in graph['nodes']:
        n = {k: v for k, v in n.items() if k not in ('docstring', 'decorators')}
        if n.get('parameters'):
            n['parameters'] = [{k: v for k, v in p.items() if k != 'default'} for p in n['parameters']]
        nodes.append(n)
    return {**graph, 'nodes': nodes, 'call_sites': [cut(s) for s in graph['call_sites']]}


def cut(site: dict) -> dict:
    return {**site, 'callee_obj': site['callee_obj'] and site['callee_obj'][:MAX_TEXT]}


def without_local_addresses(x, home: str = str(Path.home())):
    if isinstance(x, dict):
        return {k: without_local_addresses(v, home) for k, v in x.items()
                if not (isinstance(v, str) and v.startswith(('file://', home)))}
    return [without_local_addresses(v, home) for v in x] if isinstance(x, list) else x


def check_no_personal_paths(folder: Path, home: str) -> None:
    bad = [p for p in sorted(folder.rglob('*')) if p.is_file() and home.encode() in p.read_bytes()]
    if bad:
        raise RuntimeError(f'{home} appears in: ' + ', '.join(str(p.relative_to(folder)) for p in bad))


def _lines(src: Path, dst: Path, change) -> None:
    with open(src, encoding='utf-8') as f, open(dst, 'w', encoding='utf-8') as g:
        for line in f:
            g.write(json.dumps(change(json.loads(line))) + '\n')


def _json(src: Path, dst: Path, change) -> None:
    dst.write_text(json.dumps(change(json.loads(src.read_text(encoding='utf-8')))) + '\n', encoding='utf-8')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='work directory (data/, dataset/, repos/, runs/)')
    ap.add_argument('--out', required=True, type=Path, help='new directory')
    args = ap.parse_args(argv)
    work, out = args.work.expanduser(), args.out.expanduser()
    out.mkdir(parents=True)

    names = sorted(p.parent.name for p in (work / 'data').glob('*/graph.json'))
    for name in names:
        src, dst = work / 'data' / name, out / 'data' / name
        dst.mkdir(parents=True)
        _json(src / 'graph.json', dst / 'graph.json', slim_graph)
        _json(src / 'stats.json', dst / 'stats.json', without_local_addresses)
        _lines(src / 'labels.jsonl', dst / 'labels.jsonl', cut)
        shutil.copy(src / 'runtime_edges.jsonl', dst)
        licences = [f for f in (work / 'repos' / name).iterdir()
                    if f.is_file() and f.name.lower().startswith(('licen', 'copying', 'notice'))]
        if not licences:
            raise RuntimeError(f'{name}: no licence file')
        (out / 'licences' / name).mkdir(parents=True)
        for f in licences:
            shutil.copy(f, out / 'licences' / name)
    _lines(work / 'data' / 'runs.jsonl', out / 'data' / 'runs.jsonl', without_local_addresses)
    shutil.copytree(work / 'dataset', out / 'dataset')

    for run, patterns in RUNS.items():
        src, = (work / 'runs').glob(f'????-??-??-{run}')
        for f in sorted({f for p in patterns for f in src.glob(p)}):
            dst = out / 'runs' / src.name / f.relative_to(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if f.name == 'manifest.json':
                _json(f, dst, without_local_addresses)
            else:
                shutil.copy(f, dst)

    listed = {p['name']: p for p in json.loads((ROOT / 'pipeline' / 'projects.json').read_text())['projects']}
    table = ''.join(f'| {n} | https://github.com/{listed[n]["repo"]} | {listed[n]["license"]} | `{listed[n]["commit"]}` |\n'
                    for n in names)
    (out / 'README.md').write_text(f'''# Data of callgraph-gnn

Call graphs, runtime labels, candidates, embeddings, models and predictions for
{len(names)} Python projects. How to use it, and what the files mean: the README of
https://github.com/beda03/callgraph-gnn, "Reproduce the paper's results".

The graphs were made by LTB, a static analyser that is not public. The projects'
source files are not included. The graphs and labels do contain names,
signatures and the text of call expressions from the projects, under the
projects' own licences (`licences/`). `SHA256SUMS` lists every file.

| project | repository | licence | commit |
|---|---|---|---|
{table}''')
    check_no_personal_paths(out, str(Path.home()))
    files = sorted(p for p in out.rglob('*') if p.is_file())
    (out / 'SHA256SUMS').write_text(''.join(f'{runs.sha256(p)}  {p.relative_to(out)}\n' for p in files))
    print(f'{len(names)} projects, {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
