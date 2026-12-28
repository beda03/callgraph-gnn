"""
LTB, the static analyser, as an external tool.

LTB is not public and no dependency of this repository; only collect.py needs
it (README, "LTB"). It is called only through its CLI
(``ltb analyze <dir> --output graph.json``); the graph format, including
``call_sites[]``, is the contract (LTB's docs/CALL_SITES.md). Every dataset
records which LTB produced it (``provenance()``), because LTB's resolver
changes the labels: an unresolved site today may be resolved tomorrow.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path


def executable() -> str:
    """The ``ltb`` command: $LTB_BIN, else the one next to this interpreter, else PATH."""
    override = os.environ.get('LTB_BIN')
    if override:
        return override
    local = Path(sys.executable).parent / 'ltb'
    if local.exists():
        return str(local)
    found = shutil.which('ltb')
    if not found:
        raise RuntimeError('ltb not found. LTB is not public; only building new graphs needs it, the shared '
                           'data does not (README, "LTB"). If you have it, install it here or set LTB_BIN')
    return found


def provenance() -> dict:
    """Version and source commit of the installed LTB (from its install metadata)."""
    info: dict = {'version': None, 'commit': None, 'url': None}
    try:
        dist = metadata.distribution('ltb')
    except metadata.PackageNotFoundError:
        return info
    info['version'] = dist.version
    raw = dist.read_text('direct_url.json')
    if raw:
        d = json.loads(raw)
        info['url'] = d.get('url')
        info['commit'] = (d.get('vcs_info') or {}).get('commit_id')
    return info


def analyze(project: Path, graph_path: Path) -> dict:
    """Run ``ltb analyze`` on a local directory and return the graph it wrote."""
    cmd = [executable(), 'analyze', str(project), '--output', str(graph_path)]
    # The caller may carry the analysed project's PYTHONPATH; a project with a
    # top-level `src` package would then shadow LTB's own `src` package.
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    proc = subprocess.run(cmd, env=env, cwd=graph_path.parent, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not graph_path.is_file():
        raise RuntimeError(f'ltb analyze exited {proc.returncode}:\n{proc.stdout[-3000:]}')
    return json.loads(graph_path.read_text(encoding='utf-8'))
