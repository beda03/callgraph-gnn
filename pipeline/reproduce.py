"""
Recompute the paper's main results from the data package; no LTB, no training.

    python pipeline/reproduce.py --work <the unpacked data package>

The rules are run again on the candidates, and the 30 saved models predict their
test folds again (Table I). The rules without PyCG are run again too; the
retrained models of the ablations are scored from their saved predictions
(Table II, Fig. 2). Every number is compared with the paper's; the exit code is
1 if one differs after rounding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import baselines
import evaluate
import torch
import train
from model import Ranker

OUTSIDE = evaluate.COMPARED[1]
# Top-1 (%), MRR, Recall@5 (%), Top-1 at the sites with a target outside test code (%)
TABLE_1 = {'name': (51.0, .608, 73.0, 56.3), 'pycg': (70.1, .748, 80.1, 76.6), 'pycg+name': (79.9, .867, 94.8, 87.1),
           'text': (81.8, .881, 95.5, 88.6), 'gnn': (81.7, .880, 95.6, 88.9)}
TOP_1 = {'strong': 82.1, 'control': 81.0, 'graph_only': 81.5, 'no_inherits': 81.2, 'no_pycg': 74.6, 'pycg_free': 63.3,
         'pycg+name without PyCG': 56.1, 'strong without PyCG': 63.7}


def scores(sites: list[dict], preds: evaluate.Predictions) -> tuple[float, float, float, float]:
    r = evaluate.ranking(sites, preds)
    outside = evaluate.ranking([s for s in sites if OUTSIDE in s['groups']], preds)
    return round(100 * r['top1'], 1), round(r['mrr'], 3), round(100 * r['recall@5'], 1), round(100 * outside['top1'], 1)


def model_predictions(work: Path, cand: Path, emb: Path, models: Path) -> dict[str, evaluate.Predictions]:
    """Each rotation's test fold, from the saved models; probabilities averaged over the seeds."""
    fold_of, k = evaluate.load_folds(work)
    data = train.load(work, cand, emb, 'cpu')
    first = next(iter(data.values()))
    tuning = json.loads((models / 'tuning.json').read_text())
    out: dict[str, evaluate.Predictions] = {m: {} for m in train.MODELS}
    for m in train.MODELS:
        for f in range(k):
            test, several, setting = train.split(data, fold_of, k, f)['test'], [], tuning[m][f]['setting']
            for seed in train.SEEDS:
                net = Ranker(first.text.shape[1], first.numbers.shape[1], setting['layers'], setting['dropout'])
                net.load_state_dict(torch.load(models / f'model-{m}-rotation{f}-seed{seed}.pt'))
                several.append(train.predict(net, test, library=False))
            out[m] |= train.predictions(data, train.average(several))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='the data package (data/, dataset/, runs/)')
    work = ap.parse_args(argv).work.expanduser()

    def run(name: str) -> Path:
        found, = (work / 'runs').glob(f'????-??-??-{name}')
        return found
    cand, extra = run('step1-candidates'), run('step6-ablations-extra')
    _, k = evaluate.load_folds(work)

    def project_sites(candidates_run: Path) -> list[dict]:
        return [s for s in evaluate.load_sites(work, candidates_run) if not s['library']]
    sites, free = project_sites(cand), project_sites(extra / 'candidates-pycg_free')
    preds = baselines.all_answers(work, cand, sites)
    preds |= {f'{m} without PyCG': p for m, p in
              baselines.all_answers(work, extra / 'candidates-pycg_free', free).items()}
    preds |= model_predictions(work, cand, run('step3-embeddings'), run('step4-models-cpu'))
    for folder, trials in ((run('step6-ablations'), ('graph_only', 'no_inherits', 'no_pycg')),
                           (extra, ('control', 'pycg_free'))):
        for t in trials:
            of = train.saved(folder, t, k)
            preds[t] = {evaluate.key(s): of(s['fold'])[evaluate.key(s)] for s in sites}

    differ = 0
    print(f'{len(sites)} sites\n{"":26}Top-1    MRR    R@5  Top-1 outside tests')
    for m in (*TABLE_1, *TOP_1):
        got = scores(sites, preds[m])
        same = got == TABLE_1[m] if m in TABLE_1 else got[0] == TOP_1[m]
        differ += not same
        print(f'{m:26}{got[0]:5.1f}  {got[1]:.3f}  {got[2]:5.1f}  {got[3]:5.1f}   {"as in the paper" if same else "DIFFERS"}')
    return int(differ > 0)


if __name__ == '__main__':
    raise SystemExit(main())
