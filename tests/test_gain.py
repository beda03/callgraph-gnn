"""Stage 1 (pipeline/gain.py): the reading rules, the linear ranker, memorisation."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pipeline'))

import gain  # noqa: E402  # pyright: ignore[reportMissingImports]
from features import PAIR_FEATURES  # noqa: E402  # pyright: ignore[reportMissingImports]

N = len(PAIR_FEATURES)


def _diff(all_, outside):
    """A difference as ablate.differences gives it: (difference, low) per group, in points."""
    return {g: {'difference': d / 100, 'low': lo / 100} for g, (d, lo) in
            zip(('all', 'a target outside test code'), (all_, outside))}


# ── reading ───────────────────────────────────────────────────────────────

def test_a_model_beats_the_rule_only_if_both_intervals_lie_above_zero():
    assert gain.beats(_diff((2, .1), (2, .1)))
    assert not gain.beats(_diff((2, .1), (2, 0)))
    assert not gain.beats(_diff((2, -.1), (2, .1)))


@pytest.mark.parametrize('all_, outside, adds', [
    ((1.5, .1), (1.5, .1), True), ((1.4, .1), (2, .1), False), ((2, .1), (1.4, .1), False),
    ((3, 0), (3, .1), False), ((3, .1), (3, -.1), False)])
def test_the_graph_adds_something_only_above_zero_and_by_the_margin_in_both_groups(all_, outside, adds):
    assert gain.graph_adds(_diff(all_, outside)) is adds


def test_the_outcome_is_a_row_of_the_plan():
    assert gain.outcome(False, False).startswith('neither')
    assert gain.outcome(True, False).startswith('only the text model')
    assert gain.outcome(False, True) == 'the GNN beats the strong rule'
    assert gain.outcome(True, True) == 'the GNN beats the strong rule (the text model too)'


# ── the linear ranker ─────────────────────────────────────────────────────

def _site(form, right_feature, n=3, cls='main'):
    """``n`` candidates; the right one is the only one with feature ``right_feature`` set."""
    x = np.zeros((n, len(gain.FORMS), N), dtype=np.float32)
    x[0, gain.FORMS.index(form), right_feature] = 1
    x[1:, gain.FORMS.index(form), (right_feature + 1) % N] = 1
    return {'x': x.reshape(n, -1), 'right': np.array([True] + [False] * (n - 1)),
            'ids': [f'c{i}' for i in range(n)], 'class': cls}


def test_linear_ranker_learns_a_weight_per_form():
    # for self calls feature 0 marks the right candidate, for calls on objects feature 1 does
    w = gain.fit_linear([_site('self', 0)] * 5 + [_site('object', 1)] * 5)
    by_form = w.reshape(len(gain.FORMS), N)
    assert by_form[gain.FORMS.index('self'), 0] > 0 > by_form[gain.FORMS.index('self'), 1]
    assert by_form[gain.FORMS.index('object'), 1] > 0 > by_form[gain.FORMS.index('object'), 2]
    assert not by_form[gain.FORMS.index('super')].any()       # no super call seen: its weights stay 0


def test_sites_without_a_right_candidate_are_left_out_of_the_loss():
    lost = {**_site('self', 0), 'right': np.zeros(3, dtype=bool)}
    assert np.allclose(gain.fit_linear([_site('self', 0)]), gain.fit_linear([_site('self', 0), lost]))


def test_linear_ranking_by_score_then_the_order_of_d():
    s = _site('self', 0)
    w = np.zeros(len(gain.FORMS) * N)
    assert gain.rank_linear(w, s, ['c2', 'c0', 'c1']) == ['c2', 'c0', 'c1']     # all equal: (d)'s order
    w[gain.FORMS.index('self') * N + 0] = 1
    assert gain.rank_linear(w, s, ['c2', 'c1', 'c0']) == ['c0', 'c2', 'c1']


def test_each_rotation_learns_from_its_training_folds_only_and_predicts_its_test_fold():
    fold_of = {f'p{f}': f for f in range(5)}
    # in the training folds of rotation 0 (2, 3, 4) feature 0 marks the right candidate; elsewhere feature 1
    inputs = {(p, 's'): _site('other', 0 if f >= 2 else 1) for p, f in fold_of.items()}
    inputs |= {(p, 't'): _site('other', 0, cls='test_code') for p in fold_of}
    d = {k: {'ranked': ['c2', 'c1', 'c0']} for k in inputs}
    preds, weights = gain.linear_predictions(inputs, d, fold_of, 5)
    assert set(preds) == {(p, 's') for p in fold_of}                         # main sites only, each once
    assert preds['p0', 's']['ranked'][0] != 'c0'      # p0's right one has feature 1; rotation 0 learned feature 0
    assert len(weights) == 5


# ── memorisation and the saved predictions ────────────────────────────────

class _Data:
    site_ids = ['a', 'b', 'c']
    kind = np.array(['main', 'test_code', 'main'])
    ptr = np.array([0, 2, 4, 6])
    right = np.array([False, True, True, False, True, False])


def test_memorisation_counts_main_sites_and_the_first_of_ties():
    probs = {'p': {'a': np.array([.5, .5]), 'b': np.array([.9, .1]), 'c': np.array([.6, .3])}}
    assert gain.memorised({'p': _Data()}, probs) == (1, 2)     # a: tie → first (wrong); b: test code; c: right


def test_differences_from_the_saved_predictions():
    saved = {('p', 'a'): {'ranked': ['x'], 'confidence': .5}, ('p', 'b'): {'ranked': ['x'], 'confidence': .5}}
    mine = {('p', 'a'): {'ranked': ['x', 'y'], 'confidence': .5}, ('p', 'b'): {'ranked': ['x'], 'confidence': .4}}
    assert gain.same_as_saved(mine, saved, mine) == [('p', 'b')]
