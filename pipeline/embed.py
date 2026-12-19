"""
Frozen UniXcoder embeddings of every node and call site, computed once.

    python pipeline/embed.py --work ~/dl_work/v2 --candidates <run dir of candidates.py> --name step3-embeddings

The texts come from features.py. The model is used as its authors do for code
search: ``<encoder-only>`` mode, mean over all tokens, at most 512 of them.
It is pinned to one revision and not trained here.

Output, in the run directory: ``embeddings.npy`` (one float16 row per distinct
text), ``rows.json`` (project → ``nodes`` / ``sites`` → id → row) and the
manifest (model, revision, weights' SHA-256, library versions, device).
``load()`` reads them back.
"""

from __future__ import annotations

import argparse
import json
import time
from importlib import metadata
from pathlib import Path

import features
import numpy as np
import runs
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

MODEL = 'microsoft/unixcoder-base'
REVISION = '5604afdc964f6c53782a6813140ade5216b99006'
MAX_TOKENS = 512
Rows = dict[str, dict[str, dict[str, int]]]


def unique(texts: dict[str, dict[str, dict[str, str]]]) -> tuple[list[str], Rows]:
    """Distinct texts in order of first use, and project → group → id → row."""
    row_of: dict[str, int] = {}
    rows = {p: {group: {i: row_of.setdefault(t, len(row_of)) for i, t in ts.items()} for group, ts in groups.items()}
            for p, groups in texts.items()}
    return list(row_of), rows


def padded(length: int) -> int:
    """Batch widths are multiples of 32: fewer distinct shapes for the GPU."""
    return -(-length // 32) * 32


def batches(lengths: list[int], budget: int) -> list[list[int]]:
    """Texts of similar length together, at most ``budget`` tokens with padding."""
    out: list[list[int]] = []
    for i in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        # sorted longest first, so the first text of a batch sets its width
        if out and (len(out[-1]) + 1) * padded(lengths[out[-1][0]]) <= budget:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1)


class Encoder:
    def __init__(self, device: str):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32,
                                               add_pooling_layer=False).to(device).eval()

    def tokens(self, text: str) -> tuple[list[int], bool]:
        """Token ids in encoder-only mode, and whether the text was cut."""
        t = self.tokenizer
        ids = t.convert_tokens_to_ids(t.tokenize(text))
        head = t.convert_tokens_to_ids([t.cls_token, '<encoder-only>', t.sep_token])
        return [*head, *ids[:MAX_TOKENS - 4], t.sep_token_id], len(ids) > MAX_TOKENS - 4

    @torch.no_grad()
    def encode(self, token_ids: list[list[int]], budget: int = 16_384, progress: bool = False) -> np.ndarray:
        out = np.zeros((len(token_ids), self.model.config.hidden_size), dtype=np.float32)
        plan = batches([len(t) for t in token_ids], budget)
        start = time.monotonic()
        for k, batch in enumerate(plan):
            width = padded(len(token_ids[batch[0]]))
            ids = torch.full((len(batch), width), self.tokenizer.pad_token_id)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for r, i in enumerate(batch):
                ids[r, :len(token_ids[i])] = torch.tensor(token_ids[i])
                mask[r, :len(token_ids[i])] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            out[batch] = mean_pool(self.model(ids, attention_mask=mask).last_hidden_state, mask).cpu().numpy()
            if progress and k % 100 == 0:
                print(f'batch {k}/{len(plan)}, {time.monotonic() - start:.0f} s', flush=True)
        return out


def load(run: Path) -> tuple[np.ndarray, Rows]:
    return np.load(run / 'embeddings.npy'), json.loads((run / 'rows.json').read_text(encoding='utf-8'))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    ap.add_argument('--work', required=True, type=Path, help='work directory (data/, repos/)')
    ap.add_argument('--candidates', required=True, type=Path, help='run directory of candidates.py')
    ap.add_argument('--name', default='step3-embeddings')
    ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    args = ap.parse_args(argv)
    work, cand = args.work.expanduser(), args.candidates.expanduser()

    weights = Path(hf_hub_download(MODEL, 'pytorch_model.bin', revision=REVISION))
    inputs = {f'candidates/{f}': cand / f for f in ('candidates.jsonl', 'arity.json')} | {'model weights': weights}
    out = runs.create(work, args.name, {
        'model': MODEL, 'revision': REVISION, 'mode': '<encoder-only>', 'pooling': 'mean over all tokens',
        'max_tokens': MAX_TOKENS, 'context_lines': features.CONTEXT, 'dtype': 'computed float32, stored float16',
        'device': args.device, 'candidates_run': cand.name,
        'versions': {p: metadata.version(p) for p in ('torch', 'transformers', 'tokenizers', 'numpy')}}, inputs)

    texts, rows = unique({p.name: features.project_texts(work, p) for p in features.projects(work, cand)})
    encoder = Encoder(args.device)
    tokens, cut = zip(*(encoder.tokens(t) for t in texts))
    start = time.monotonic()
    vectors = encoder.encode(list(tokens), progress=True)
    if not np.isfinite(vectors).all():
        raise SystemExit('non-finite embedding')
    np.save(out / 'embeddings.npy', vectors.astype(np.float16))
    (out / 'rows.json').write_text(json.dumps(rows) + '\n')

    def count(group: str) -> dict:
        used = [r for p in rows.values() for r in p[group].values()]
        return {'n': len(used), 'cut_at_512_tokens': sum(cut[r] for r in used)}

    report = {'distinct_texts': len(texts), 'tokens': sum(map(len, tokens)), 'nodes': count('nodes'),
              'sites': count('sites'), 'encode_seconds': round(time.monotonic() - start)}
    (out / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report))
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
