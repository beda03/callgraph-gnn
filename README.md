# callgraph-gnn — completing static call graphs with runtime supervision

Code for *Completing Static Call Graphs with Runtime-Supervised Graph Neural
Networks* (Deep Learning course project 2026;
`proposals/p1_call_graph_completion.tex` is an early draft of the proposal, not
the version that was submitted). It produces, per project, the call
sites a static analyser (LTB) leaves unresolved, labelled with the callees
observed at runtime.

```
static   LTB graph + call_sites[]         ltb analyze (not public, pipeline/ltb.py)
dynamic  test suite under ltb_trace       pipeline/tracer/ltb_trace.py
align    labels, runtime edges, stats     pipeline/align.py
```

## Reproduce the paper's results

No LTB, no training and no source code of the projects is needed, only this
repository and the data package (graphs, labels, candidates, embeddings, saved
models and predictions):

```bash
uv sync                 # Python 3.12 environment
uv run pytest
uv run python pipeline/reproduce.py --work <the unpacked data package>
```

`reproduce.py` runs the rules again, lets the 30 saved models predict their test
folds again, scores the saved predictions of the ablations, and compares Table I
and the Top-1 values of Table II and Fig. 2 with the paper. The package is a work directory:
the commands below run on it too (`--work <package>`), training included. The
exceptions need the projects' source code (`pycg_run.py`, `embed.py`) or LTB
(`collect.py`, `batch.py`); their outputs are in the package.

The package (302 MB, 740 MB unpacked) is attached to the release
[data-v1](https://github.com/beda03/callgraph-gnn/releases/tag/data-v1):

```bash
curl -LO https://github.com/beda03/callgraph-gnn/releases/download/data-v1/callgraph-gnn-data.tar.gz
tar xzf callgraph-gnn-data.tar.gz      # makes callgraph-gnn-data/
```

`package.py` makes it. The projects' source files are not in it. Names,
signatures and the text of call expressions are, under the projects' own
licences, which are included. Docstrings, decorators and default values are
removed from the graphs; no experiment reads them. `projects.json` gives the
repository, licence and commit of every project.

## LTB

LTB is a separate, independent analyser and the system under test. **It is not
public, so the dataset cannot be rebuilt from scratch without it**; the graphs it
made are shared instead. It is called only through its CLI
(`ltb analyze <dir> --output graph.json`), and only by `collect.py`; the graph's
`call_sites[]` format is the contract. Every `stats.json` and `runs.jsonl` record
carries `ltb.version` and `ltb.commit`. All results here are from LTB `c8c661f`:
its resolver decides which sites are unresolved, so labels from two LTB commits
must not be mixed.

With access to LTB, install that commit into this environment and keep `uv sync`
from removing it, so that the records show which LTB was used:

```bash
uv pip install "ltb @ git+file:///path/to/LTB@c8c661fbec037bf2dcdbc805a9385f70d90187a7"
uv run --no-sync python pipeline/batch.py --work <dir>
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

## Model inputs (`features.py`, `embed.py`)

```bash
uv run python pipeline/embed.py --work ~/dl_work/v2 --candidates ~/dl_work/v2/runs/<date>-step1-candidates
```

`features.py` reads `graph.json`, the candidates and the source code; it never
opens a file with runtime data. Of a call site it keeps a fixed list of
fields, without LTB's own answer (`status`, `target`, `rule`).

| input | what |
|---|---|
| graph | Python nodes and the externals they call; all edge types (methods tied to their class by line range) |
| node (17 numbers) | kind, arity, in a class, number of its bases and subclasses, fan-in/out |
| site × candidate (12) | source (name, class, PyCG, arity), accepts the arguments, same class / superclass / subclass of the caller, import proximity as in baseline (d) |
| site (4) | PyCG's status: project target, outside, unresolved, unmatched |
| text | frozen UniXcoder embedding (768) of every node and every call site |

Fan-in/out are computed on request from the CALLS edges the model may see,
after masking, and never stored. Texts: a function is its source; a class or
file is its source with each definition inside cut to its first line; a call
site is the whole call expression, then the code from 3 lines before to 3
lines after. `embed.py` encodes each distinct text once with
`microsoft/unixcoder-base`, pinned to one revision (encoder-only mode, mean
over all tokens, at most 512), and records model, weights and library
versions in the run's `manifest.json`.

Run of 2026-12-19: 59 349 nodes and 92 523 call sites, 143 854 distinct texts,
25 minutes on an Apple M5; 2 295 nodes and 84 sites are cut at 512 tokens.

## Models (`model.py`, `train.py`)

```bash
uv run python pipeline/train.py --work ~/dl_work/v2 --candidates ~/dl_work/v2/runs/<date>-step1-candidates \
    --embeddings ~/dl_work/v2/runs/<date>-step3-embeddings --baselines ~/dl_work/v2/runs/<date>-step2-baselines-r2
```

Two rankers with the same inputs and the same MLP over (site, candidate)
pairs. `text` uses each node's own embedding and numbers; `gnn` first sends
them through two GraphSAGE layers with separate weights per edge type and
direction. Their difference is what message passing adds. Both also score
"none of these", so that library-only sites of the training projects can teach
them when not to answer; the confidence is the probability of the first
candidate. Listwise loss, training configuration B.

Per rotation, the learning rate, dropout and epoch are picked on the
validation fold; the chosen setting is trained with three seeds and their
probabilities are averaged. Test folds are predicted once, after all tuning.

Run of 2026-12-19 (CPU, 63 minutes, 2 to 5.5 GB), 6 743 sites:

| method | Top-1 | MRR | Recall@5 | Top-1 over folds | PyCG misses (1 322) | a target outside test code (6 006) |
|---|---|---|---|---|---|---|
| (d) PyCG, then name / class / arity | 79.9 % | 0.867 | 94.8 % | 79.8 ± 12.3 % | 50.0 % | 87.1 % |
| `text` | 81.8 % | 0.881 | 95.5 % | 82.0 ± 11.4 % | 56.0 % | 88.6 % |
| `gnn` | 81.7 % | 0.880 | 95.6 % | 81.9 ± 12.4 % | 56.6 % | 88.9 % |

Differences in Top-1, points, with the 95 % interval over projects. The
criterion, fixed before the run, asks for an interval above 0 on both groups:

| | all 6 743 | 6 006 | criterion |
|---|---|---|---|
| `text` − (d) | +2.0 (−0.1 to +4.5) | +1.4 (−0.5 to +4.1) | not met |
| `gnn` − (d) | +1.9 (+0.0 to +4.5) | +1.7 (−0.3 to +4.7) | not met |
| `gnn` − `text` | −0.1 (−1.3 to +0.9) | +0.3 (−0.7 to +1.1) | not met |

So neither model is shown to beat (d), and message passing adds nothing
measurable to the same model without it. 75 of the 125 net sites `gnn` gains
are in one project, pyfilesystem2. With the threshold picked for 90 % precision
on validation, `gnn` reaches 78.0 % on test and resolves 34.2 % of the sites
((d): 84.0 % and 18.0 %).

Training on several CPU threads is not bit-for-bit repeatable, even with the
same seed: a second run gives slightly different models. The numbers above come
from the 30 saved ones, which reproduce the saved predictions exactly.

## Ablations (`ablate.py`)

```bash
uv run python pipeline/ablate.py --work ~/dl_work/v2 --candidates ~/dl_work/v2/runs/<date>-step1-candidates \
    --embeddings ~/dl_work/v2/runs/<date>-step3-embeddings --baselines ~/dl_work/v2/runs/<date>-step2-baselines-r2 \
    --models ~/dl_work/v2/runs/<date>-step4-models-cpu
```

Retrains `gnn` with one kind of input set to 0: `no_pycg` (what PyCG said; its
targets stay candidates), `graph_only` (no UniXcoder embeddings), `no_inherits`
(no INHERITS edges, nor the numbers that come from them). Learning rate and
dropout are those chosen for the full `gnn`; one CPU thread.

With `--first <that run>` it trains two more: `pycg_free` (PyCG's targets are no
candidates either; a list left empty gets the arity rule, ceiling 95.5 %) and
`control` (the full `gnn` again, to see how much retraining alone changes). An
input has an effect if the interval of the difference to step 4's `gnn`
excludes 0, that difference is larger than the control's, and the interval of
the difference to the control excludes 0 too.

Runs of 2026-12-19 (88 and 54 minutes, one thread), Top-1 at 6 743 sites and
difference in points:

| trial | Top-1 | − `gnn` of step 4 | − `control` | effect |
|---|---|---|---|---|
| `control` | 81.0 % | −0.7 (−1.3 to −0.1) | | |
| `graph_only` | 81.5 % | −0.2 (−1.0 to +0.7) | +0.5 (−0.4 to +1.5) | not shown |
| `no_inherits` | 81.2 % | −0.5 (−1.4 to +0.1) | +0.2 (−0.5 to +0.7) | not shown |
| `no_pycg` | 74.6 % | −7.2 (−8.9 to −5.8) | −6.5 (−8.2 to −4.9) | yes |
| `pycg_free` | 63.3 % | −18.4 (−23.6 to −13.5) | −17.7 (−23.1 to −12.6) | yes |

The 6 006 sites with a target outside test code give the same four verdicts.
Training the same model again already moves Top-1 by 0.7 points, with an
interval that excludes 0: the intervals cover the choice of projects, not the
randomness of training. The six `gnn` of that setting (step 4 and `control`),
averaged three against three, differ by 0.1 to 1.2 points, and 3 of the 10 splits
have an interval that excludes 0. Read nothing into a difference below about 1.5
points.

Only PyCG's output has an effect that shows: about 60 % of the gain of `gnn` over
(b), 18.4 of 30.7 points, depends on it. The inputs were removed one at a time, so
one may stand in for another; `graph_only` keeps the PyCG and pair features, and
in `no_inherits` the `class` candidates still follow INHERITS.

`pycg_free` is 12.3 points (8.3 to 18.8) above (b) and 16.6 (9.6 to 22.8) below
(d), but neither sees the same candidates. The order of (d) on the candidates of
`pycg_free` reaches 56.1 %; `pycg_free` is 7.2 points (4.8 to 10.9) above it, and
7.7 (5.1 to 11.7) at the 6 006 sites. This comparison was added after the results
were seen. Whether that gain comes from the graph or the text is unknown: there
is no `text` model without PyCG.

## Edge level (`edges.py`)

```bash
uv run python pipeline/edges.py --work ~/dl_work/v2 --pycg ~/dl_work/v2/runs/<date>-step1-pycg \
    --baselines ~/dl_work/v2/runs/<date>-step2-baselines-r2 --models ~/dl_work/v2/runs/<date>-step4-models-cpu
```

Reference: the 16 814 runtime edges (of 50 955) whose caller is outside test
code. A completed graph is LTB's plus a method's first answer at each executed
unresolved src site. Precision covers the edges an executed src site gives; a
right target the tests never reached counts as wrong. Run of 2026-12-19:

| graph | recall | over folds | precision |
|---|---|---|---|
| LTB | 46.4 % | 46.2 ± 6.7 % | 94.8 % |
| PyCG | 85.2 % | 85.4 ± 5.7 % | 73.6 % |
| LTB + PyCG | 86.1 % | 86.3 ± 6.3 % | 73.3 % |
| LTB + (d), every site answered | 73.8 % | 73.7 ± 1.5 % | 45.2 % |
| LTB + `text`, every site answered | 74.8 % | 74.7 ± 1.0 % | 42.1 % |
| LTB + `gnn`, every site answered | 74.7 % | 74.6 ± 1.0 % | 42.6 % |
| LTB + (d), threshold for 80 % | 70.0 % | 70.0 ± 0.9 % | 88.8 % |
| LTB + `text`, threshold for 80 % | 70.3 % | 70.1 ± 3.7 % | 88.2 % |
| LTB + `gnn`, threshold for 80 % | 70.1 % | 69.8 ± 4.0 % | 87.9 % |
| ceiling: LTB + every right target of those sites | 92.1 % | 92.1 ± 3.7 % | 97.3 % |

PyCG alone finds more of the runtime graph than any completed LTB graph, with
lower precision than the thresholded ones. A completed graph gets one answer
per site and keeps LTB's own answers; PyCG lists several targets per call. Of
the 2 587 edges only LTB + PyCG has, against LTB + `gnn`: 941 are further
targets of a site answered right, 828 are at sites LTB had resolved, 644 at
sites the model got wrong, 174 have no explicit call site. The `gnn` graph has
669 edges the other lacks. `report.md` also has the 90 % thresholds.

## Error analysis (`errors.py`)

```bash
uv run python pipeline/errors.py --work ~/dl_work/v2 --candidates ~/dl_work/v2/runs/<date>-step1-candidates \
    --baselines ~/dl_work/v2/runs/<date>-step2-baselines-r2 --models ~/dl_work/v2/runs/<date>-step4-models-cpu
```

Nothing is trained; it reads saved predictions. Run of 2026-12-19.

Where LTB stops, by the form of the call (executed src sites that reached a
project function; the last three columns are shares of the unresolved ones):

| call | sites | LTB right | unresolved | PyCG has the target | (d) Top-1 | `gnn` Top-1 |
|---|---|---|---|---|---|---|
| `self.m()` | 4 816 | 80.1 % | 795 | 87.2 % | 89.4 % | 91.9 % |
| `super().m()` | 317 | 0 % | 317 | 96.5 % | 96.5 % | 97.2 % |
| `self.x.m()` | 1 159 | 0 % | 1 157 | 78.8 % | 62.7 % | 66.2 % |
| `parameter.m()` | 765 | 0 % | 763 | 60.2 % | 79.9 % | 83.7 % |
| `imported.m()` | 891 | 9.2 % | 807 | 92.2 % | 97.1 % | 96.4 % |
| `other_variable.m()` | 1 625 | 7.0 % | 1 500 | 76.3 % | 74.3 % | 79.1 % |
| `expression.m()` | 212 | 0 % | 212 | 61.8 % | 75.0 % | 73.1 % |
| `f()`, imported name | 2 333 | 90.8 % | 179 | 93.3 % | 95.5 % | 90.5 % |
| `f()`, parameter | 166 | 7.8 % | 149 | 83.9 % | 74.5 % | 67.1 % |
| `f()`, other name | 4 328 | 81.1 % | 791 | 88.6 % | 83.1 % | 82.7 % |
| called result, `getattr` | 73 | 0 % | 73 | 53.4 % | 50.7 % | 43.8 % |

The 1 232 wrong answers of `gnn`, by the first rule that fits: the targets are
only in test code 520 (390 of them in supervisor), same name in an unrelated
class 191, same name in the same class family 212, indirect call 149, target is
no candidate 105, constructor 51, another name chosen 4. 936 have a right
target among the first five.
Without supervisor, 130 of 829 (16 %) have their targets only in test code,
not 42 %.

Sixty random wrong answers out of the 607 whose target is a candidate and not
only a test fake, read by hand: what would have given the right answer?
(95 % Wilson intervals)

| | sites | share |
|---|---|---|
| A: the type or function value is written in the same function, class or file | 5 | 8 % (4-18) |
| B: it comes from elsewhere in the src code, and only one target is possible | 16 | 27 % (17-39) |
| C: several targets are valid; input, configuration or a registry decides | 36 | 60 % (47-71) |
| D: PyCG already gave one target, the right one | 3 | 5 % (2-14) |

Better type information could reach A + B: 35 % (24-48), or 27 % if every
doubtful label is counted as C. That is about 210 of the 607 sites, at most
some 3 points of Top-1 (2-4). An AI assistant labelled the
sites; a second one, blind to those labels, agreed on 57 of 60 (Cohen's kappa
0.91) and got 19 sites for A + B. No person has checked them yet. Some sites
come from the same few lines of one project, so the intervals are optimistic.
The analysis looks at test-fold errors: a model designed from it needs new
projects for a clean test.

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

- `graph.json` — LTB graph incl. `call_sites[]`.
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
  like DyPyBench does (last commit up to 2023-01-18; the exact ones are in `projects.json`), tests run with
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
