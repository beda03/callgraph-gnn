"""
One directory per experiment run, never overwritten, with a ``manifest.json``
that says what produced it: code, LTB, dataset, parameters.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

import ltb

ROOT = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(['git', *args], cwd=ROOT, text=True, capture_output=True, check=True).stdout


def create(work: Path, name: str, params: dict, inputs: dict[str, Path] | None = None,
           seed: int | None = None) -> Path:
    """Make ``<work>/runs/<date>-<name>/`` (an error if it exists) and its manifest."""
    out = work / 'runs' / f'{datetime.now():%Y-%m-%d}-{name}'
    out.mkdir(parents=True)
    dataset = {f: work / 'dataset' / f for f in ('cv_examples.jsonl', 'cv_folds.json')}
    manifest = {
        'created': datetime.now().isoformat(timespec='seconds'),
        'git_sha': _git('rev-parse', 'HEAD').strip(),
        'git_dirty': _git('status', '--porcelain').splitlines(),
        # the working tree may be uncommitted: the code itself, by content
        'code_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / 'pipeline').rglob('*.py'))},
        'ltb': ltb.provenance(),
        'pycg': metadata.version('pycg'),
        'python': platform.python_version(),
        'inputs_sha256': {k: sha256(p) for k, p in {**dataset, **(inputs or {})}.items()},
        'params': params,
        'seed': seed,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    return out
