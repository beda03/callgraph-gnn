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
uv run python pipeline/headroom.py --data ~/dl_work/v2/data --scope src --pooled-only
uv run python pipeline/dataset.py --data ~/dl_work/v2/data --out ~/dl_work/v2/dataset --folds 5
```

Every number in this README is from `~/dl_work/v2`, the 2026-12-14 run with
corrected labels; `~/dl_work/data` and `~/dl_work/dataset` hold the old ones.
After a change in `align.py`, `realign.py --work ~/dl_work --out ~/dl_work/v2`
rebuilds the labels from the saved graphs and traces into a new work
directory (seconds; no test suite runs, the old one is only read). Give that
directory as `--work` / `--data` from then on.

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

## Candidates (`pycg_run.py`, `candidates.py`, `candidates_report.py`)

```bash
uv run python pipeline/pycg_run.py --work ~/dl_work/v2 --name step1-pycg
uv run python pipeline/candidates.py --work ~/dl_work/v2 --pycg ~/dl_work/v2/runs/<date>-step1-pycg
uv run python pipeline/candidates_report.py --work ~/dl_work/v2 --candidates ~/dl_work/v2/runs/<date>-step1-candidates
```

Each run gets its own `runs/<date>-<name>/` with a `manifest.json` and is
never overwritten. Candidates of a site, Python functions only, each with the
sources that gave it: `name` (same-named function), `class` (the called name
is a project class: its own or inherited `__init__`), `pycg` (a target PyCG
1.0.0 reports at exactly this position), and, only if these give nothing,
`arity` (every function that accepts the call's arguments). The candidates
come from `graph.json` and PyCG's output alone. `candidates.py` uses the
labels only to choose which sites to write: the examples, plus the executed
unresolved src sites that reached only library code.

Run of 2026-12-19 (corrected labels, `~/dl_work/v2`), share of the 6 743
evaluation sites with a right target among the candidates (a site without one
counts as a miss in every metric):

| sources | ceiling |
|---|---|
| name | 77.0 % |
| PyCG | 80.4 % |
| name + PyCG | 96.0 % |
| name + class + PyCG | 96.4 % |
| + arity where those are empty (157 sites) | 98.4 % |

Candidates per site: median 2, p90 16, max 6 338 (an arity site).

## Evaluation and rule baselines (`evaluate.py`, `baselines.py`)

```bash
uv run python pipeline/baselines.py --work ~/dl_work/v2 --candidates ~/dl_work/v2/runs/<date>-step1-candidates
```

`evaluate.py` defines the metrics for the baselines and the models alike (see
its docstring): 6 743 sites in every denominator; precision and coverage also
count the 30 392 executed src sites that reached only library code, where any
answer is wrong. Predictions per site are saved in the run directory.

| method (run of 2026-12-19) | Top-1 | MRR | Recall@5 | Top-1 over folds | resolved at the 90 % target |
|---|---|---|---|---|---|
| (a) LTB as is | 0 % | 0 | 0 % | 0 % | 0 % |
| (b) same name, nearest import first | 51.0 % | 0.608 | 73.0 % | 51.7 ± 12.1 % | 0 % |
| (c) PyCG | 70.1 % | 0.748 | 80.1 % | 69.5 ± 11.8 % | 18.1 % (precision 83.7 %) |
| (d) PyCG, then name / class / arity | 79.9 % | 0.867 | 94.8 % | 79.8 ± 12.3 % | 18.0 % (precision 84.0 %) |

The threshold is picked on the validation fold; on the test folds no method
keeps 90 % precision.

`report.md` also gives Top-1 minus (d) on the same sites, with a 95 % interval
from resampling projects: (c) −9.8 points (−14.1 to −5.9). The ± over folds
says how much the folds differ, not how sure a difference is. 737 sites have
all their targets in test code (fakes defined by the tests); on the other
6 006, (d) reaches 87.1 %.

Import order and one project: at the 1 249 sites where PyCG gives several
targets, a random pick among them would be right more often (expected 671
against 537; (d) 81.9 %, computed after the run). That comes from the test
fakes in supervisor. Without supervisor import order is better (461 against
416), as it is over the 6 006 sites (497 against 443).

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
  decorated functions unwrapped) — the reference for edge-level recall. PyCG
  1.0.0 also reports line and column per call, so it can be compared at
  call-site level too.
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

Run of 2026-12-14 — LTB `c8c661f` (pinned), DyPyBench, 38 of 46 permissive
projects; 8 dropped (install ×5: thefuck, python-future, graphene,
elasticsearch-dsl-py, pyvips; broken suite ×2: uvicorn, black; no commit
before the pin date ×1: akshare — see `runs.jsonl`). Labels rebuilt on
2026-12-19 without the hidden `__exit__` calls (see "Matching rules"); pooled:

| scope | P | recall | headroom | unresolved | instantiation | name-cand recall | unique & right | no name cand |
|---|---|---|---|---|---|---|---|---|
| all | 62 131 | 37.8 % | 62.2 % | 38 148 | 5 383 | 90.6 % | 31.4 % | 6.8 % |
| **src** | 16 685 | **58.1 %** | **41.9 %** | 6 743 | 510 | 83.3 % | 30.1 % | 12.6 % |

Per project (src, P ≥ 30, n = 35): recall median 60 %, IQR 44–70 %,
range 31–89 %. LTB precision on executed resolved sites: 97.4 % pooled
(641 / 24 349 wrong), median 99.1 %. Name-candidate columns are over
unresolved, non-instantiation sites.

The run of 2026-11-17 (37 projects, LTB without relative-import resolution)
gave src recall 53.0 % / headroom 47.0 % (7 520 unresolved src sites); the
fix in LTB `217a814` resolves ≈ 770 of them. That run's data is gone.

5-fold CV (`dataset.py --folds 5`, seed 13): 22–24 train projects per
rotation; test sites per fold 895 / 1 733 / 1 533 / 1 231 / 1 351 (6 743 in
all = every unresolved src site; 6 233 without instantiation); train
A 3.5–4.5 k, B 19–29 k, C 16–20 k, D 32–44 k examples.

## Matching rules

- callee → node: `(path, co_firstlineno) == (path, decorated_line_start)`,
  confirmed by `co_qualname == qualname`; fallback: unique `(path, qualname)`.
- call → site: exact `(path, line, end_line, col, end_col)` from
  `co_positions()` of the CALL instruction. On 3.11 `f_lasti` points into the
  CALL's inline cache; the tracer walks back to the CALL opcode.
- The `__exit__` call that ends `with f():` has the position of `f()` in
  CPython. It is not taken as a callee of `f()` (recognised by name:
  `__exit__`, `__aexit__`); it stays in `runtime_edges.jsonl`.

## Limitations

- Labels exist only for executed code (tests), and only for project callees.
- LTB treats the test files as ordinary project code; filter on `path` if
  test-to-library calls should be excluded.
- Decorator application (`@deco`) has no call site in LTB and is lost (counted).
