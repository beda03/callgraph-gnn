"""
Where static resolution gets stuck, and what kind of sites the rankers get wrong.

    python pipeline/errors.py --work ~/dl_work/v2 --candidates <run> --baselines <run> --models <run> --name step7-errors

Reads saved predictions; nothing is trained. Three parts:
  forms    every executed src site that reached a project function, by the
           syntax of the call: how often LTB resolves it right, and what PyCG,
           the rule (d) and the models do with the ones LTB leaves unresolved
  types    the wrong answers of (d) and the models by a fixed list of rules,
           the first that fits (``error_type``)
  sample   60 random wrong answers of the GNN to read by hand (``sample.md``)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import candidates
import evaluate
import features
import runs
from align import is_test_path
from train import saved

FORMS = ('self.m()', 'super().m()', 'self.x.m()', 'parameter.m()', 'imported.m()', 'other variable.m()',
         'expression.m()', 'imported name: f()', 'parameter: f()', 'other name: f()', 'called result or getattr')
TYPES = ('target is no candidate', 'targets only in test code', 'constructor', 'indirect call',
         'same name, same class family', 'same name, unrelated owner', 'a candidate with another name')
METHODS = ('pycg', 'pycg+name', 'text', 'gnn')
SAMPLE, SEED = 60, 13
_DOTTED = re.compile(r'[^\W\d]\w*(\.[^\W\d]\w*)*')


def call_form(site: dict) -> str:
    """From the syntax alone (and how the file binds the name)."""
    kind, binding, obj = site['callee_kind'], site['callee_binding'], site['callee_obj']
    if kind in ('self', 'super'):
        return f'{"self" if kind == "self" else "super()"}.m()'
    if kind == 'name':
        return {'import': 'imported name: f()', 'param': 'parameter: f()'}.get(binding, 'other name: f()')
    if kind != 'attribute':
        return 'called result or getattr'
    if not _DOTTED.fullmatch(obj or ''):
        return 'expression.m()'
    if obj.startswith('self.'):
        return 'self.x.m()'
    return {'import': 'imported.m()', 'param': 'parameter.m()'}.get(binding, 'other variable.m()')


class Owners:
    """Names, classes and test files of one project's functions."""

    def __init__(self, graph: dict, test_roots: tuple[str, ...]):
        self.graph = features.ProjectGraph(graph)
        self.node = {n['id']: n for n in self.graph.nodes}
        self.test_roots = test_roots

    def in_tests(self, i: str) -> bool:
        return is_test_path(self.node[i]['path'], self.test_roots)

    def family(self, i: str) -> set[int]:
        """The function's class and all its superclasses in the project."""
        out: set[int] = set()
        todo = [self.graph.class_of[self.graph.index[i]]]
        while todo:
            c = todo.pop()
            if c is not None and c not in out:
                out.add(c)
                todo += self.graph.bases.get(c, ())
        return out


def error_type(owners: Owners, name: str | None, right: list[str], chosen: str | None, cands: list[str]) -> str:
    """The first rule that fits a wrong answer. ``name``: what the call site calls."""
    found = [i for i in right if i in cands]
    if not found:
        return TYPES[0]
    if all(owners.in_tests(i) for i in right):
        return TYPES[1]
    names = {owners.node[i]['name'] for i in found}
    if '__init__' in names and name != '__init__':
        return TYPES[2]
    if name not in names:
        return TYPES[3]
    if chosen is None or owners.node[chosen]['name'] != name:
        return TYPES[6]
    mine = owners.family(chosen)
    return TYPES[4] if any(mine & owners.family(i) for i in found if owners.node[i]['name'] == name) else TYPES[5]


def sample(errors: list[dict], n: int = SAMPLE) -> list[dict]:
    """Random wrong answers whose target is a candidate and not just a test fake."""
    return random.Random(SEED).sample([e for e in errors if e['type'] not in TYPES[:2]], n)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


# ── report ────────────────────────────────────────────────────────────────

def analyse(work: Path, candidates_run: Path, baselines: Path, models: Path) -> dict:
    fold_of, k = evaluate.load_folds(work)
    with open(work / 'dataset' / 'cv_examples.jsonl', encoding='utf-8') as f:
        examples = [e for e in map(json.loads, f) if not e['is_test_code']]
    rows, arity = candidates.load_rows(candidates_run)
    row_of = {evaluate.key(r): r for r in rows}
    runs_of = {m: baselines if m.startswith('pycg') else models for m in METHODS}
    tested = {m: saved(run, m, k) for m, run in runs_of.items()}
    owners = {}
    for n in fold_of:
        d = work / 'data' / n
        owners[n] = Owners(json.loads((d / 'graph.json').read_text(encoding='utf-8')),
                           tuple(json.loads((d / 'stats.json').read_text(encoding='utf-8')).get('test_roots', ())))

    forms: dict[str, Counter] = {f: Counter() for f in FORMS}
    errors: dict[str, list[dict]] = defaultdict(list)
    for e in examples:
        c = forms[call_form(e)]
        c['sites'] += 1
        if e['site_class'] != 'main':
            c['ltb_right'] += bool(e['ltb_correct'])
            continue
        c['unresolved'] += 1
        key, labels = evaluate.key(e), set(e['labels'])
        r = row_of[key]
        cands = list(r['candidates']) or arity[e['project']][r['arity_key']]
        c['pycg_contains'] += any('pycg' in r['candidates'].get(i, ()) for i in labels)
        ranked = {m: tested[m](e['fold'])[key]['ranked'] for m in METHODS}
        right = {m: bool(x) and x[0] in labels for m, x in ranked.items()}
        for m in METHODS:
            c[m] += right[m]
            if m == 'pycg' or right[m]:
                continue
            chosen = ranked[m][0] if ranked[m] else None
            errors[m].append({
                'project': key[0], 'site_id': key[1], 'form': call_form(e),
                'type': error_type(owners[key[0]], e['callee_name'], e['labels'], chosen, cands),
                'chosen': chosen, 'labels': e['labels'], 'candidates': len(cands),
                'in_first_5': bool(labels & set(ranked[m][:5])),
                'right_elsewhere': [x for x in METHODS if right[x]]})
    return {'forms': {f: dict(c) for f, c in forms.items()}, 'errors': dict(errors), 'owners': owners}


def markdown(r: dict) -> str:
    def pct(a: int, b: int) -> str:
        return f'{a / b:.1%}' if b else '-'
    total = sum((Counter(c) for c in r['forms'].values()), Counter())
    out = ['# Where static resolution and the rankers fail', '',
           'Executed src sites that reached a project function, by the form of the call. The last five columns are '
           'shares of the sites LTB leaves unresolved.', '',
           '| form | sites | LTB right | unresolved | share of all unresolved | PyCG has the target | (c) PyCG Top-1 | '
           '(d) Top-1 | text Top-1 | gnn Top-1 |', '|---' * 10 + '|']
    for name, c in [*r['forms'].items(), ('all', total)]:
        c, u = Counter(c), c.get('unresolved', 0)
        out.append(f'| {name} | {c["sites"]} | {pct(c["ltb_right"], c["sites"])} | {u} | '
                   f'{pct(u, total["unresolved"])} | {pct(c["pycg_contains"], u)} | '
                   + ' | '.join(pct(c[m], u) for m in METHODS) + ' |')
    ms = list(r['errors'])
    out += ['', 'Wrong answers by type (the first rule that fits):', '',
            '| type | ' + ' | '.join(ms) + ' |', '|---' * (len(ms) + 1) + '|']
    n = {m: Counter(e['type'] for e in r['errors'][m]) for m in ms}
    for t in TYPES:
        out.append(f'| {t} | ' + ' | '.join(f'{n[m][t]} ({pct(n[m][t], len(r["errors"][m]))})' for m in ms) + ' |')
    out.append('| all | ' + ' | '.join(str(len(r['errors'][m])) for m in ms) + ' |')
    gnn = r['errors']['gnn']
    out += ['', f'Of the {len(gnn)} wrong answers of gnn: {sum(e["in_first_5"] for e in gnn)} have a right target among '
            f'the first five, {sum(bool(e["right_elsewhere"]) for e in gnn)} are answered right by another method '
            f'({sum("pycg+name" in e["right_elsewhere"] for e in gnn)} by (d)).', '',
            'Projects with the most wrong answers of gnn:', '',
            '| project | wrong | ' + ' | '.join(TYPES) + ' |', '|---' * (len(TYPES) + 2) + '|']
    by_project = defaultdict(Counter)
    for e in gnn:
        by_project[e['project']][e['type']] += 1
    for p, c in sorted(by_project.items(), key=lambda x: (-sum(x[1].values()), x[0]))[:10]:
        out.append(f'| {p} | {sum(c.values())} | ' + ' | '.join(str(c[t]) for t in TYPES) + ' |')
    return '\n'.join(out) + '\n'


def sample_markdown(work: Path, errors: list[dict], owners: dict[str, Owners], context: int = 12) -> str:
    """The sampled sites with their code, for reading by hand."""
    out = []
    for i, e in enumerate(errors, 1):
        o = owners[e['project']]
        s = o.graph.sites[e['site_id']]
        lines = (work / 'repos' / e['project'] / s['path']).read_text(encoding='utf-8', errors='replace').split('\n')
        first, last = max(1, s['line'] - context), min(len(lines), s['end_line'] + 4)

        def name(x: str) -> str:
            n = o.node[x]
            return f'{n["path"]}:{n["line_start"]} {n["qualname"]}'
        out += [f'## {i}. {e["project"]} {s["path"]}:{s["line"]} ({e["site_id"]})', '',
                f'{e["form"]} | {e["type"]} | candidates {e["candidates"]} | right elsewhere: {e["right_elsewhere"]}', '',
                *(f'- right: {name(x)}' for x in e['labels'][:6]), f'- chosen: {name(e["chosen"])}', '', '```python',
                *(f'{k:5d}{">" if s["line"] <= k <= s["end_line"] else " "} {lines[k - 1]}' for k in range(first, last + 1)),
                '```', '']
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='work directory (data/, dataset/, repos/)')
    ap.add_argument('--candidates', required=True, type=Path, help='run directory of candidates.py')
    ap.add_argument('--baselines', required=True, type=Path, help='run directory of baselines.py')
    ap.add_argument('--models', required=True, type=Path, help='run directory of train.py')
    ap.add_argument('--name', default='step7-errors')
    args = ap.parse_args(argv)
    work, cand, base, models = (getattr(args, x).expanduser() for x in ('work', 'candidates', 'baselines', 'models'))
    r = analyse(work, cand, base, models)
    owners = r.pop('owners')
    picked = sample(r['errors']['gnn'])
    inputs = {f'candidates/{f}': cand / f for f in ('candidates.jsonl', 'arity.json')}
    inputs |= {f'{m} predictions': (base if m.startswith('pycg') else models) / f'predictions-{m}.jsonl' for m in METHODS}
    out = runs.create(work, args.name, {'runs': [cand.name, base.name, models.name], 'sample': SAMPLE}, inputs, SEED)
    (out / 'report.json').write_text(json.dumps({**r, 'sample': picked}, indent=1) + '\n')
    (out / 'report.md').write_text(markdown(r))
    (out / 'sample.md').write_text(sample_markdown(work, picked, owners))
    print(markdown(r))
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
