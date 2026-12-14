"""
Assemble the cross-project dataset: project-level splits + one example per site.

    python pipeline/dataset.py --data <work>/data --out <work>/dataset [--seed 13]

Projects are those with status ``ok`` in ``<data>/runs.jsonl`` (batch.py).
Splits are **by project** (no leakage), size-stratified: projects are sorted
by their number of evaluation sites and cut into blocks; each block gives one
project to val, one to test, the rest to train (≈ 70/15/15).

Every executed site whose runtime callees include a project function becomes
an example with a ``role``:

  role            split       LTB status   site in    used for
  main            train       unresolved   src        training (always)
  test_code       train       unresolved   test code  training (ablation: ±)
  resolved_edge   train       resolved     any        training (ablation: ±; proposal §7 fallback)
  eval            val / test  unresolved   src        model selection / final numbers

Held-out projects contribute *only* ``eval`` rows: their test code and their
resolved sites are never trained on. The label is always the runtime callee
set, also for ``resolved_edge`` (LTB's own target is kept for reference).
When a ``resolved_edge`` example is used, drop the CALLS edge whose
``call_site`` is ``mask_call_site`` from that project's graph, or the answer
is in the input.

Training configurations for the ablation (eval set fixed):
  A  main                         B  main + test_code   (default)
  C  main + resolved_edge         D  main + test_code + resolved_edge

Cross-validation (``--folds K``, e.g. 5): every project lands in exactly one
fold (size-stratified the same way). Rotation f: test = fold f, val = fold
f+1 (mod K), train = the other K-2 folds (≈ 60/20/20), so every project is
tested once. Writes ``cv_examples.jsonl`` (each site once, with the
project's ``fold`` and its ``site_class`` = main | test_code | resolved_edge)
and ``cv_folds.json``; ``select(examples, meta, f, config)`` turns them into
train / val / test with the roles above. Report the micro average over all
test sites (each tested once) and mean ± sd over folds (``cv_summary``).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROLES = ('main', 'test_code', 'resolved_edge', 'eval')
CONFIGS = {
    'A': ('main',),
    'B': ('main', 'test_code'),
    'C': ('main', 'resolved_edge'),
    'D': ('main', 'test_code', 'resolved_edge'),
}
DEV_PROJECTS = {'ltb'}   # development set only — never split into train/val/test


def ok_projects(data: Path) -> list[str]:
    latest: dict[str, dict] = {}
    for line in (data / 'runs.jsonl').read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r['project']] = r
    names = sorted(n for n, r in latest.items() if r['status'] == 'ok')
    bad = DEV_PROJECTS & set(names)
    if bad:
        raise SystemExit(f'{sorted(bad)} is the development set, not an evaluation project')
    return names


def load_rows(project_dir: Path) -> list[dict]:
    with open(project_dir / 'labels.jsonl', encoding='utf-8') as f:
        return [r for r in map(json.loads, f) if r['label_kind'] == 'project']


def is_unresolved(r: dict) -> bool:
    return r['ltb_status'] in ('external', 'dynamic')


def split_projects(sizes: dict[str, int], seed: int, held_share: float = 0.15) -> dict[str, str]:
    """Size-stratified project split: blocks of similar size, one val and one
    test project drawn from each block."""
    rng = random.Random(seed)
    names = sorted(sizes, key=lambda n: (-sizes[n], n))
    n_blocks = max(1, round(len(names) * held_share))
    if len(names) < 3 * n_blocks:
        raise SystemExit(f'need >= {3 * n_blocks} projects for {n_blocks} val + test, have {len(names)}')
    out = {}
    for b in range(n_blocks):
        block = names[b * len(names) // n_blocks:(b + 1) * len(names) // n_blocks]
        picked = rng.sample(block, 2)
        for n in block:
            out[n] = 'val' if n == picked[0] else 'test' if n == picked[1] else 'train'
    return out


def site_class(r: dict) -> str:
    """The role a site takes when its project is in train."""
    if not is_unresolved(r):
        return 'resolved_edge'
    return 'test_code' if r['is_test_code'] else 'main'


def role(split: str, r: dict) -> str | None:
    c = site_class(r)
    if split == 'train':
        return c
    return 'eval' if c == 'main' else None     # held out: unresolved src sites only


def example(project: str, split: str, rl: str, r: dict) -> dict:
    return {
        'project': project, 'split': split, 'role': rl,
        'site_id': r['site_id'], 'path': r['path'],
        'line': r['line'], 'col': r['col'], 'end_line': r['end_line'], 'end_col': r['end_col'],
        'caller': r['caller'], 'text': r['text'],
        'callee_name': r['callee_name'], 'callee_obj': r['callee_obj'],
        'callee_kind': r['callee_kind'], 'callee_binding': r['callee_binding'],
        'is_test_code': r['is_test_code'],
        'ltb_status': r['ltb_status'], 'ltb_target': r['ltb_target'],
        'ltb_correct': r['ltb_correct'],
        'labels': r['runtime_callees'], 'label_qualnames': r['runtime_callee_qualnames'],
        'polymorphic': len(r['runtime_callees']) > 1,
        # a project class was instantiated here: a static `Cls()` → CLASS rule
        # would get it, so report eval with and without this stratum
        'instantiation': bool(r.get('instantiated_classes')),
        'observations': r['observations'],
        'mask_call_site': None if is_unresolved(r) else r['site_id'],
    }


def build(data: Path, seed: int) -> tuple[list[dict], dict]:
    names = ok_projects(data)
    rows = {n: load_rows(data / n) for n in names}
    eval_sizes = {n: sum(is_unresolved(r) and not r['is_test_code'] for r in rs)
                  for n, rs in rows.items()}
    splits = split_projects(eval_sizes, seed)
    examples, per_project = [], {}
    for n in names:
        c: Counter = Counter()
        for r in rows[n]:
            rl = role(splits[n], r)
            c[rl or 'heldout_unused'] += 1
            if rl:
                examples.append(example(n, splits[n], rl, r))
        per_project[n] = {'split': splits[n], 'graph': f'{n}/graph.json', **dict(c)}
    meta = {
        'seed': seed, 'projects': per_project,
        'splits': {s: sorted(n for n in names if splits[n] == s) for s in ('train', 'val', 'test')},
        'configs': {k: list(v) for k, v in CONFIGS.items()},
    }
    return examples, meta


def summary(examples: list[dict]) -> dict:
    out: dict = {}
    by = Counter((e['split'], e['role']) for e in examples)
    out['rows'] = {f'{s}/{r}': n for (s, r), n in sorted(by.items())}
    train = [e for e in examples if e['split'] == 'train']
    out['train_size'] = {k: sum(e['role'] in v for e in train) for k, v in CONFIGS.items()}
    for s in ('val', 'test'):
        ev = [e for e in examples if e['split'] == s]
        out[s] = {'eval': len(ev),
                  'eval_excl_instantiation': sum(not e['instantiation'] for e in ev),
                  'polymorphic': sum(e['polymorphic'] for e in ev)}
    return out


# ── k-fold cross-validation by project ────────────────────────────────────

def assign_folds(sizes: dict[str, int], k: int, seed: int) -> dict[str, int]:
    """Size-stratified: projects sorted by size, cut into blocks of k, each
    block spread over the folds in a random order."""
    if len(sizes) < 3 * k:
        raise SystemExit(f'need >= {3 * k} projects for {k} folds, have {len(sizes)}')
    rng = random.Random(seed)
    names = sorted(sizes, key=lambda n: (-sizes[n], n))
    load = [0] * k
    out = {}
    for b in range(0, len(names), k):
        block = names[b:b + k]
        # a short last block goes to the folds with the fewest projects so far
        free = sorted(range(k), key=lambda f: (load[f], rng.random()))[:len(block)]
        rng.shuffle(free)
        for n, f in zip(block, free):
            out[n] = f
            load[f] += 1
    return out


def fold_split(fold_of: dict[str, int], f: int, k: int) -> dict[str, str]:
    return {n: 'test' if g == f else 'val' if g == (f + 1) % k else 'train'
            for n, g in fold_of.items()}


def build_cv(data: Path, k: int, seed: int) -> tuple[list[dict], dict]:
    names = ok_projects(data)
    rows = {n: load_rows(data / n) for n in names}
    eval_sizes = {n: sum(site_class(r) == 'main' for r in rs) for n, rs in rows.items()}
    fold_of = assign_folds(eval_sizes, k, seed)
    examples = []
    for n in names:
        for r in rows[n]:
            e = example(n, '', site_class(r), r)
            del e['split']
            e['site_class'] = e.pop('role')
            e['fold'] = fold_of[n]
            examples.append(e)
    meta = {'seed': seed, 'k': k,
            'folds': {str(f): sorted(n for n in names if fold_of[n] == f) for f in range(k)},
            'projects': {n: {'fold': fold_of[n], 'graph': f'{n}/graph.json',
                             **dict(Counter(site_class(r) for r in rows[n]))} for n in names},
            'configs': {c: list(v) for c, v in CONFIGS.items()}}
    meta['rotations'] = [cv_sizes(examples, meta, f) for f in range(k)]
    return examples, meta


def select(examples: list[dict], meta: dict, f: int, config: str = 'B') -> dict[str, list[dict]]:
    """Rotation f of a CV run: {'train': [...], 'val': [...], 'test': [...]},
    each example tagged with its ``role`` (train uses ``config``'s classes)."""
    split = fold_split({n: p['fold'] for n, p in meta['projects'].items()}, f, meta['k'])
    keep = set(CONFIGS[config])
    out: dict[str, list[dict]] = {'train': [], 'val': [], 'test': []}
    for e in examples:
        s = split[e['project']]
        if s == 'train':
            if e['site_class'] in keep:
                out['train'].append({**e, 'role': e['site_class']})
        elif e['site_class'] == 'main':
            out[s].append({**e, 'role': 'eval'})
    return out


def cv_sizes(examples: list[dict], meta: dict, f: int) -> dict:
    split = fold_split({n: p['fold'] for n, p in meta['projects'].items()}, f, meta['k'])
    sel = {c: select(examples, meta, f, c) for c in CONFIGS}
    b = sel['B']
    return {'rotation': f, 'test_projects': sorted(n for n, s in split.items() if s == 'test'),
            'val_projects': sorted(n for n, s in split.items() if s == 'val'),
            'train_projects': sum(s == 'train' for s in split.values()),
            'train_size': {c: len(v['train']) for c, v in sel.items()},
            'val': len(b['val']), 'test': len(b['test']),
            'test_excl_instantiation': sum(not e['instantiation'] for e in b['test'])}


def cv_summary(correct_by_fold: dict[int, list[bool]]) -> dict:
    """Per-site correctness of each rotation's test set → micro average over
    all test sites (each project tested once) and mean / sd over folds."""
    import statistics
    accs = [sum(v) / len(v) for v in correct_by_fold.values() if v]
    allv = [x for v in correct_by_fold.values() for x in v]
    return {'micro': sum(allv) / len(allv) if allv else None,
            'fold_mean': statistics.mean(accs) if accs else None,
            'fold_sd': statistics.stdev(accs) if len(accs) > 1 else None,
            'per_fold': accs, 'n': len(allv)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').split('\n\n')[0])
    ap.add_argument('--data', required=True, type=Path, help='batch.py <work>/data')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seed', type=int, default=13)
    ap.add_argument('--folds', type=int, default=0,
                    help='K > 0: K-fold CV by project (cv_examples.jsonl, cv_folds.json)')
    args = ap.parse_args(argv)

    if args.folds:
        examples, meta = build_cv(args.data, args.folds, args.seed)
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / 'cv_examples.jsonl', 'w', encoding='utf-8') as f:
            for e in examples:
                f.write(json.dumps(e, ensure_ascii=False) + '\n')
        (args.out / 'cv_folds.json').write_text(json.dumps(meta, indent=1) + '\n')
        for r in meta['rotations']:
            print(json.dumps(r))
        return 0

    examples, meta = build(args.data, args.seed)
    meta['summary'] = summary(examples)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / 'examples.jsonl', 'w', encoding='utf-8') as f:
        for e in examples:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    (args.out / 'splits.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(json.dumps({'splits': {k: len(v) for k, v in meta['splits'].items()},
                      **meta['summary']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
