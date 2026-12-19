"""
The two models that rank a call site's candidates.

Both score every (site, candidate) pair with the same MLP, from the caller's
vector, the candidate's, the site's and what is known of the pair; a second,
small MLP scores "none of these". They differ in one thing:

  layers = 0   "text": a node's vector is its own text embedding and numbers
  layers = 2   "gnn":  that vector then goes through GraphSAGE over the
               project's graph, with separate weights per edge type and direction

Loss: listwise, -log of the probability the softmax over a site's candidates
(and "none") gives to its right answers. Runtime labels appear only there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from features import NODE_FEATURES, PAIR_FEATURES, SITE_FEATURES
from torch import nn
from torch_geometric.nn import SAGEConv

EDGE_TYPES = ('CALLS', 'CLASS_CONTAINS', 'CONTAINS', 'IMPORTS', 'INHERITS', 'USES_TYPE')
WIDTH = 128


@dataclass
class ProjectData:
    """One project. Candidates of site i: ``candidates[ptr[i]:ptr[i + 1]]`` (node rows)."""
    name: str
    site_ids: list[str]
    node_ids: list[str]
    text: torch.Tensor              # [nodes, 768]
    numbers: torch.Tensor           # [nodes, NODE_FEATURES]
    edges: dict[str, torch.Tensor]  # edge type → [2, edges]
    site_text: torch.Tensor         # [sites, 768]
    site_features: torch.Tensor     # [sites, SITE_FEATURES]
    caller: np.ndarray              # [sites]
    ptr: np.ndarray                 # [sites + 1]
    candidates: np.ndarray          # [pairs]
    pairs: np.ndarray               # [pairs, PAIR_FEATURES]
    right: np.ndarray               # [pairs]: a runtime target (only the loss reads it)
    kind: np.ndarray                # [sites]: main, test_code or library

    def trainable(self) -> np.ndarray:
        """Test-code sites need a right candidate: the "none" option is not used there."""
        found = np.array([self.right[a:b].any() for a, b in zip(self.ptr, self.ptr[1:])], dtype=bool)
        return np.flatnonzero((self.kind != 'test_code') | found)


@dataclass
class Batch:
    """Some sites of one project, their candidates one after another."""
    sites: torch.Tensor         # [sites]: rows of the project's site tensors
    caller: torch.Tensor        # [sites]
    owner: torch.Tensor         # [pairs]: which site of the batch
    candidates: torch.Tensor    # [pairs]
    pairs: torch.Tensor         # [pairs, PAIR_FEATURES]
    shift: torch.Tensor         # [pairs]: log of how many candidates this one stands for
    right: torch.Tensor         # [pairs]
    with_none: torch.Tensor     # [sites]: "none of these" is an option (not in test code)


def batch(p: ProjectData, sites: np.ndarray, limit: int | None = None,
          rng: np.random.Generator | None = None) -> Batch:
    """``limit``: sample wrong candidates of longer lists down to this many in all."""
    at, shift = [], []
    for i in sites:
        mine = np.arange(p.ptr[i], p.ptr[i + 1])
        weight = np.zeros(len(mine), dtype=np.float32)
        if limit is not None and len(mine) > limit:
            right, wrong = mine[p.right[mine]], mine[~p.right[mine]]
            n = max(limit - len(right), 1)
            mine = np.concatenate([right, rng.choice(wrong, n, replace=False)])
            weight = np.repeat(np.float32([0, np.log(len(wrong) / n)]), [len(right), n])
        at.append(mine)
        shift.append(weight)
    owner = np.repeat(np.arange(len(sites)), [len(x) for x in at])
    at = np.concatenate(at)
    device = p.text.device
    return Batch(*(torch.as_tensor(x).to(device) for x in (
        sites, p.caller[sites], owner, p.candidates[at], p.pairs[at].astype(np.float32),
        np.concatenate(shift), p.right[at], p.kind[sites] != 'test_code')))


def _log_sum(values: torch.Tensor, owner: torch.Tensor, n: int) -> torch.Tensor:
    """log of the summed exp of each owner's values."""
    top = torch.full((n,), -1e9, device=values.device).scatter_reduce(0, owner, values.detach(), 'amax')
    return torch.zeros(n, device=values.device).index_add(0, owner, (values - top[owner]).exp()).log() + top


def listwise_loss(scores: torch.Tensor, none: torch.Tensor, b: Batch) -> torch.Tensor:
    n = len(b.sites)
    found = torch.zeros(n, device=scores.device).index_add(0, b.owner, b.right.float()) > 0
    sites = torch.arange(n, device=scores.device)
    # one list: the candidates, then the "none" of every site that has it
    values = torch.cat([scores + b.shift, none[b.with_none]])
    owner = torch.cat([b.owner, sites[b.with_none]])
    right = torch.cat([b.right, ~found[b.with_none]])
    learns = found | b.with_none
    loss = _log_sum(values, owner, n)[learns] - _log_sum(values[right], owner[right], n)[learns]
    return loss.mean()


class Ranker(nn.Module):
    def __init__(self, text: int = 768, numbers: int = len(NODE_FEATURES), layers: int = 0, dropout: float = .2):
        super().__init__()
        self.text_norm, self.site_norm = nn.LayerNorm(text), nn.LayerNorm(text)
        self.node = nn.Sequential(nn.Linear(text + numbers, WIDTH), nn.ReLU(), nn.Dropout(dropout))
        self.site = nn.Sequential(nn.Linear(text + len(SITE_FEATURES), WIDTH), nn.ReLU(), nn.Dropout(dropout))
        self.score = nn.Sequential(nn.Linear(5 * WIDTH + len(PAIR_FEATURES) + len(SITE_FEATURES), WIDTH), nn.ReLU(),
                                   nn.Dropout(dropout), nn.Linear(WIDTH, 1))
        self.none = nn.Sequential(nn.Linear(2 * WIDTH + len(SITE_FEATURES), WIDTH), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(WIDTH, 1))
        self.graph = nn.ModuleList(nn.ModuleDict({
            f'{t}_{way}': SAGEConv(WIDTH, WIDTH, aggr='mean', root_weight=False, bias=False)
            for t in EDGE_TYPES for way in ('forward', 'backward')}) for _ in range(layers))
        self.graph_norm = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)

    def nodes(self, p: ProjectData) -> torch.Tensor:
        """[nodes, WIDTH]"""
        h = self.node(torch.cat([self.text_norm(p.text), p.numbers], dim=1))
        for convs, norm in zip(self.graph, self.graph_norm):
            x = norm(h)
            heard = sum(convs[f'{t}_{way}'](x, e) for t, edge in p.edges.items()
                        for way, e in (('forward', edge), ('backward', edge.flip(0))))
            h = h + self.dropout(torch.relu(heard))
        return h

    def forward(self, p: ProjectData, h: torch.Tensor, b: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores of the pairs, and of "none" for each site. ``h`` = ``nodes(p)``."""
        known = p.site_features[b.sites]
        site = self.site(torch.cat([self.site_norm(p.site_text[b.sites]), known], dim=1))
        caller = h[b.caller]
        c, s, k = caller[b.owner], site[b.owner], h[b.candidates]
        pair = torch.cat([c, k, s, c * k, s * k, b.pairs, known[b.owner]], dim=1)
        return self.score(pair).squeeze(1), self.none(torch.cat([caller, site, known], dim=1)).squeeze(1)


@torch.no_grad()
def probabilities(net: Ranker, p: ProjectData, sites: np.ndarray, budget: int = 100_000) -> list[np.ndarray]:
    """Per site the probability of each of its candidates; what is missing to 1 is "none"."""
    net.eval()
    h, out = net.nodes(p), []
    sizes = p.ptr[sites + 1] - p.ptr[sites]
    group = np.cumsum(sizes) // budget               # whole sites, about ``budget`` pairs at a time
    for g in np.unique(group):
        mine = sites[group == g]
        b = batch(p, mine)
        scores, none = net(p, h, b)
        n = len(mine)
        total = _log_sum(torch.cat([scores, none]), torch.cat([b.owner, torch.arange(n, device=none.device)]), n)
        probs = (scores - total[b.owner]).exp().cpu().numpy()
        out += np.split(probs, np.cumsum(sizes[group == g])[:-1])
    return out
