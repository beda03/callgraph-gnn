# callgraph-gnn — completing static call graphs with runtime supervision

Code for *Completing Static Call Graphs with Runtime-Supervised Graph Neural
Networks* (Deep Learning course project 2026; proposal:
`proposals/p1_call_graph_completion.tex`). It produces, per project, the call
sites a static analyser (LTB) leaves unresolved, labelled with the callees
observed at runtime.

```
static   LTB graph + call_sites[]         ltb analyze (pinned dependency, pipeline/ltb.py)
dynamic  test suite under ltb_trace       pipeline/tracer/ltb_trace.py
align    labels, runtime edges, stats     pipeline/align.py
```

## LTB dependency

LTB is a separate, independent analyser and the system under test. This
repository pins one LTB commit in `pyproject.toml` (`[tool.uv.sources]`) and
calls it only through its CLI (`ltb analyze <dir> --output graph.json`); the
graph's `call_sites[]` format is the contract (LTB: `docs/CALL_SITES.md`).
Every `stats.json` and `runs.jsonl` record carries `ltb.version` and
`ltb.commit`. To move to a newer LTB: change `rev`, `uv sync`, and rebuild
the dataset — LTB's resolver decides which sites are unresolved, so labels
from two LTB commits must not be mixed. `LTB_BIN` overrides the command.

```bash
uv sync                 # Python 3.12 env with the pinned LTB
uv run pytest           # tracer, alignment, dataset tests
```

## Run

From this repository's root:

```bash
python pipeline/collect.py \
    --project /path/to/project \
    --out data/<project> \
    --python /path/to/project/.venv/bin/python \   # the project's interpreter
    --pytest-args "tests"                           # optional

python pipeline/summarize.py data/*/stats.json --markdown   # week-1 table
```

`collect.py` runs the three steps; `align.py` re-runs alignment alone
(`--graph`, `--traces`, `--out`). The tracer is injected via `PYTHONPATH`
(`pytest -p ltb_trace`) and needs nothing installed in the project's
environment. Test failures are fine (the code still ran); exit codes other
than 0/1 are reported.

## Many projects (`batch.py`)

```bash
uv run python pipeline/batch.py --work ~/dl_work --jobs 4        # all of projects.json
uv run python pipeline/headroom.py --data ~/dl_work/data --scope src --pooled-only
uv run python pipeline/dataset.py --data ~/dl_work/data --out ~/dl_work/dataset --folds 5
```

`projects.json` is DyPyBench's 50-project list with licences: 46 permissive,
4 excluded (GPL ×3, no licence ×1). Each project gets **one hour for
everything** (clone, install, tests, align). Over budget, the process group
is killed and the project dropped. Install attempts per project:
dependencies as of the pin date (2023-01-18; build tools and pytest exempt,
they do not run on 3.12), then latest, then requirements with pins removed,
then the repository on `PYTHONPATH`. The first attempt whose
`pytest --collect-only` is clean wins. Drop rules, all recorded in
`data/runs.jsonl` with stage and reason:

- no attempt collects a test (e.g. needs `ffmpeg`/`libvips`, or the code
  uses `imp`, removed in 3.12);
- pytest exit code not 0/1;
- fewer than half the tests pass (the environment is broken, not the
  project);
- no executed site reaches project code;
- no commit before the pin date (history rewritten).

Per-project fixes are explicit in `projects.json` (`extra_requirements`,
with a `note`). pytest always runs with `--assert=plain`: pytest < 8's assert
rewriting gives calls inside `assert` the statement's span, which broke exact
site alignment (funcy: 67 % → 90 % project-callee alignment).

## Dataset, splits, ablation (`dataset.py`)

Splits are by project, ≈70/15/15, size-stratified (each block of similar-
sized projects gives one to val, one to test; `--seed`). Roles:

| role | split | LTB | site in | use |
|---|---|---|---|---|
| `main` | train | unresolved | src | always trained on |
| `test_code` | train | unresolved | test code | ablation ± |
| `resolved_edge` | train | resolved | any | ablation ± (proposal §7 fallback) |
| `eval` | val/test | unresolved | src | model selection / reported numbers |

Evaluation is **only** on unresolved non-test sites of held-out projects; a
held-out project's test code and resolved sites are never trained on.
Training configs: A = main, B = main + test_code (default), C = main +
resolved_edge, D = all three. `resolved_edge` examples carry
`mask_call_site`: remove that CALLS edge from the input graph, or the label
leaks. Labels are always the runtime callee set. Report eval twice, with and
without `instantiation` sites (a `Cls()` → CLASS static rule gets those).

**5-fold CV** (`--folds 5`, recommended for the reported numbers: a single
split tests only ~6 projects / ~900 sites, ±3 pt on Top-1). Projects are
spread over 5 size-stratified folds; rotation f tests fold f, validates on
fold f+1, trains on the other three (≈ 60/20/20), so every project is
tested exactly once. Output: `cv_examples.jsonl` (each site once, with
`fold` and `site_class`), `cv_folds.json` (folds, per-rotation sizes).
In code: `dataset.select(examples, meta, f, config)` → train/val/test with
roles; `dataset.cv_summary({f: [correct, ...]})` → micro average over all
test sites + mean ± sd over folds. Report both.

## Tracer backends

| | `monitoring` (Python ≥ 3.12, default) | `setprofile` (3.11 fallback) |
|---|---|---|
| callee | the callable object at the CALL instruction | the frame that gets entered |
| `Cls()` | the `__init__` the MRO picks (+ `__new__`/metaclass as aux) | whatever frame is entered |
| decorated function | wrapper **and** `__wrapped__` target | wrapper only |
| callback run by C (`sorted(key=f)`) | never attributed (no CALL event at the site) | dropped by builtin-function guard; **not** for C types (`list(map(f, xs))`) |
| tests that call `sys.setprofile` | unaffected | re-armed before/after each test, counted |

Use 3.12+ for the dataset. Both backends are tested
(`tests/test_tracer_align.py`); every trace file's header records the
backend, Python version and diagnostics.

## Outputs (`--out`)

- `graph.json` — LTB graph incl. `call_sites[]` (see `docs/CALL_SITES.md`).
- `traces/trace.<pid>.jsonl` — aggregated runtime calls (header + one row per
  distinct caller-position-callee, with a count).
- `labels.jsonl` — one row per LTB call site that ran. Key fields:
  - `dataset_row` — LTB left it unresolved (`external`/`dynamic`) **and** it
    reached a project function: a training/evaluation example.
  - `runtime_callees` — the label: a set of LTB node ids
    (`runtime_callee_qualnames` alongside). ≥2 → polymorphic.
  - `ltb_status`, `ltb_target`, `ltb_rule`, `ltb_correct` — for resolved sites,
    whether LTB's target is among the runtime callees (precision).
  - `label_kind` — `project` · `library` (only stdlib / third-party / C:
    LTB was right to abstain) · `unmapped` (lambda, comprehension) · `aux_only`.
- `runtime_edges.jsonl` — function-level runtime call graph (node ids, with
  decorated functions unwrapped) — the reference for edge-level recall, the
  only level at which PyCG/JARVIS can be compared.
- `stats.json` — alignment, coverage and label statistics (below).

## What to report from `stats.json`

- `observations.project_callee_alignment_rate` — share of runtime calls into
  project code that found their static call site. The rest
  (`dropped.no_site_project_callee`, examples in
  `lost_project_call_examples`) are implicit calls with no syntactic site:
  decorator application, `with` → `__exit__`, class bodies. Calls whose callee
  is not project code and has no site (`no_site_other_callee`) are expected
  and harmless.
- `sites.executed / sites.total` — test coverage of call sites (selection bias).
- `dataset.rows`, `polymorphic_rows`, `by_callee_kind`, `by_callee_binding`.
- `ltb_resolved_precision` — sanity check of the static baseline.

### Data sets

- **Evaluation projects**: permissively licensed DyPyBench projects, pinned
  like DyPyBench does (last commit before 2023-01-18), tests run with
  Python 3.12 (`monitoring` backend).
- **LTB is a development / validation set only**, never one of the 20
  projects: it is unpublished, it is the analyser under test, and its
  resolver was tuned on its own code (weighted recall 98.7 % vs ~37 %
  elsewhere — it would inflate every LTB number).

### Headroom (`headroom.py`)

`python pipeline/headroom.py data/<p1> data/<p2> ... [--scope src]`

P = executed sites that reached ≥ 1 project function; recall = LTB resolved
them right / |P|; headroom = 1 − recall; `src` = call sites outside test code.

> **Outdated.** The numbers below (run of 2026-11-17) were measured with an
> LTB that did not resolve Python relative imports (`from .mod import x`;
> fixed in LTB `217a814`). They overstate the headroom; that run's data is
> gone. Rebuild with the pinned LTB before quoting any of them.

Run of 2026-11-17 — DyPyBench, 37 of 46 permissive projects (9 dropped, see
`runs.jsonl`), pooled:

| scope | P | recall | headroom | unresolved | instantiation | name-cand recall | unique & right | no name cand |
|---|---|---|---|---|---|---|---|---|
| all | 61 605 | 34.3 % | 65.7 % | 39 950 | 5 382 | 91.0 % | 34.8 % | 6.4 % |
| **src** | 16 506 | **53.0 %** | **47.0 %** | 7 520 | 504 | 85.0 % | 37.3 % | 11.1 % |

Per project (src, P ≥ 30, n = 34): recall median 53 %, IQR 41–61 %,
range 22–84 %. LTB precision on executed resolved sites: 97.1 % pooled
(629 / 22 017 wrong), median 98.8 %. Low outlier python-decouple (38 %): a
test parameter `config` (a fixture value) shadows the fixture *function*
`config`, and the `name` rule binds to the function. Name-candidate columns
are over unresolved, non-instantiation sites. LTB (dev only): src recall 82 %.

Dataset (`dataset.py`, seed 13): 25 / 6 / 6 projects; train A 5 506,
B 32 114, C 23 114, D 49 722 examples; eval val 1 139 / test 875 sites
(987 / 854 without instantiation).
5-fold CV (seed 13): 21–23 train projects per rotation; test sites per
fold 1 021 / 1 911 / 1 651 / 1 408 / 1 529 (7 520 in all = every unresolved
src site); train B 21–26 k, A 4.0–5.0 k examples.

## Matching rules

- callee → node: `(path, co_firstlineno) == (path, decorated_line_start)`,
  confirmed by `co_qualname == qualname`; fallback: unique `(path, qualname)`.
- call → site: exact `(path, line, end_line, col, end_col)` from
  `co_positions()` of the CALL instruction. On 3.11 `f_lasti` points into the
  CALL's inline cache; the tracer walks back to the CALL opcode.

## Limitations

- Labels exist only for executed code (tests), and only for project callees.
- LTB treats the test files as ordinary project code; filter on `path` if
  test-to-library calls should be excluded.
- Decorator application (`@deco`) has no call site in LTB and is lost (counted).
