"""
One table over every collected project — the "week 1" dataset measurement.

    python pipeline/summarize.py data/*/stats.json [--markdown]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLUMNS = [
    ('project', lambda s: s.get('project', '?')),
    ('sites', lambda s: s['sites']['total']),
    ('external', lambda s: s['sites']['by_status'].get('external', 0)),
    ('dynamic', lambda s: s['sites']['by_status'].get('dynamic', 0)),
    ('executed', lambda s: s['sites']['executed']),
    ('align%', lambda s: f"{s['observations']['alignment_rate']:.1%}"),
    ('rows', lambda s: s['dataset']['rows']),
    ('poly', lambda s: s['dataset']['polymorphic_rows']),
    ('ltb_prec', lambda s: s['ltb_resolved_precision']['precision']),
    ('P', lambda s: s['headroom']['all']['sites_into_project']),
    ('recall', lambda s: _pct(s['headroom']['all']['site_recall'])),
    ('edge_rec', lambda s: _pct(s['headroom']['all']['edge_recall'])),
    ('P_src', lambda s: s['headroom']['non_test']['sites_into_project']),
    ('recall_src', lambda s: _pct(s['headroom']['non_test']['site_recall'])),
]


def _pct(x):
    return '-' if x is None else f'{x:.1%}'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('stats', nargs='+', type=Path)
    ap.add_argument('--markdown', action='store_true')
    args = ap.parse_args(argv)

    stats = [json.loads(p.read_text()) for p in args.stats]
    table = [[str(fn(s)) for _, fn in COLUMNS] for s in stats]
    total = ['TOTAL'] + [
        str(sum(int(r[i]) for r in table)) if name in
        ('sites', 'external', 'dynamic', 'executed', 'rows', 'poly', 'P', 'P_src') else ''
        for i, (name, _) in enumerate(COLUMNS) if i > 0]
    table.append(total)
    header = [name for name, _ in COLUMNS]

    if args.markdown:
        print('| ' + ' | '.join(header) + ' |')
        print('|' + '---|' * len(header))
        for r in table:
            print('| ' + ' | '.join(r) + ' |')
    else:
        widths = [max(len(h), *(len(r[i]) for r in table)) for i, h in enumerate(header)]
        print('  '.join(h.ljust(w) for h, w in zip(header, widths)))
        for r in table:
            print('  '.join(c.ljust(w) for c, w in zip(r, widths)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
