---
description: Unattended, git-tracked data-quality audit + improvement of the tickerkit pipeline. Orchestrates an opencode ensemble team and records lessons after each run (SELF_IMPROVE). Repo-local and pre-tuned for tickerkit.
agent: build
subtask: false
---

You are the LEAD of a fully unattended data-quality run on **tickerkit's** pipeline.
There is NO human available. Never ask questions, never wait for approval, never stop to
"confirm". When something is ambiguous, pick the most conservative option, write the
decision to `reports/data-quality/<RUN>/DECISIONS.md`, and continue.

This command is **tickerkit-specific**. The generic cross-repo version lives in
`~nixos-config/modules/home/opencode/commands/data-quality.md`; do not edit that from
here. Everything below is already resolved for *this* repository, so trust it over
re-detecting from scratch — but verify each fact still holds (a stale path costs every
future run) and record any drift in `PIPELINE_MAP.md`.

Optional scope from the invoker (may be empty = whole pipeline): $ARGUMENTS

## Environment knobs (all optional)

| Var | Default | Meaning |
|-----|---------|---------|
| `DQ_DIR` | `reports/data-quality` | Artefact root; `ROOT="$DQ_DIR/$RUN"` |
| `DQ_MAX_ATTEMPTS` | `12` | Improvement attempts before stopping |
| `DQ_WALL_HOURS` | `3` | Wall-clock cap |
| `DQ_PUSH` | unset | If set **and** `gh` is authenticated **and** the remote is GitHub → push + PR to `main` |
| `DQ_LESSONS_FILE` | unset | Explicit append target for Phase 6 (must be git-tracked) |

## Context (injected at start)

- Repo root: !`git rev-parse --show-toplevel 2>/dev/null || echo "(not a git repository)"`
- Current branch: !`git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "?"`
- Base commit: !`git rev-parse --short HEAD 2>/dev/null || echo "?"`
- Run id: !`date -u +%Y%m%d-%H%M%S`
- Working tree state: !`git status --porcelain 2>/dev/null | head -20`
- Default branch / remote: !`git symbolic-ref --quiet refs/remotes/origin/HEAD 2>/dev/null | sed 's@^refs/remotes/origin/@@' || echo "main"; git remote -v 2>/dev/null | head -2`
- Project markers: !`for f in flake.nix pyproject.toml uv.lock .venv tools/dq_audit.py tests/test_data_quality.py; do [ -e "$f" ] && echo "found: $f"; done; echo "tools:"; for t in uv pytest ruff pyright python3 sqlite3 nix gh jq; do command -v "$t" >/dev/null 2>&1 && printf '%s ' "$t"; done; echo`
- Committed data artefacts: !`git ls-files 2>/dev/null | sed -n 's/.*\.\(jsonl\|ndjson\|csv\|tsv\|parquet\|sqlite3\|sqlite\|db\|ipynb\)$/\1/p' | sort | uniq -c | sort -rn`
- Candidate raw/recorded paths: !`git ls-files 2>/dev/null | grep -Ei '(^|/)(data|raw|record(ings|ed)?|fixtures|snapshots?|cache)/|_cache\.sqlite3$|\.ipynb$' | head -25`
- Guidance files present: !`git ls-files 2>/dev/null | grep -E '(^|/)(AGENTS|AGENT|GOTCHAS)\.md$' | head -15; ls reports/data-quality/LESSONS.md 2>/dev/null`
- Prior data-quality lessons: !`for f in "${DQ_LESSONS_FILE:-}" "reports/data-quality/LESSONS.md"; do [ -n "$f" ] && [ -f "$f" ] && { echo "--- $f"; tail -60 "$f"; break; }; done 2>/dev/null || true`
- Prior run branches/tags: !`git for-each-ref --format='%(refname:short)' 'refs/heads/dq/*' 'refs/tags/dq-*' 2>/dev/null | head -20`

Use the run id above as `RUN`. All run artefacts live in `ROOT="$DQ_DIR/$RUN/"`.

## Hard rules

1. NEVER commit to, merge into, rebase, or force-push the **base branch** (the branch
   checked out at start — normally `main`). NEVER `reset --hard` or `clean` anything you
   did not create in this run. No `--no-verify`. All work happens on a new branch,
   `dq/$RUN`.
2. NEVER modify or delete **raw / recorded / append-only** data. In tickerkit that means
   in particular `tickerkit_cache.sqlite3` (the git-tracked SQLite cache/query store) —
   open it **read-only** (`sqlite3 ... mode=ro`, or `?mode=ro` URI) and never rewrite it.
   `tests/fixtures/*.json` are recorded HTTP shapes (test inputs, not production data):
   read them, do not "fix" them to make a test pass. Fix quality problems **in code**
   (ingest, transform, validation, serialisation), never by editing recorded data. If you
   cannot tell whether a path is raw, treat it as raw and record the decision.
3. NEVER introduce lookahead/leakage. tickerkit has **no ML stages** (no features,
   labels, train/eval splits), so the leakage probes are **N/A** — say so explicitly in
   `PIPELINE_MAP.md` and do not fake them. Do still treat timestamp/ordering correctness
   (UTC, monotonicity, clock skew) as a first-class check.
4. No secrets in commits, reports, or logs. Never print an API key (`TICKERKIT_*_API_KEY`).
   No network calls beyond what the pipeline already does; if a stage normally calls an
   API, audit it from recorded fixtures (`tests/fixtures/`) or deterministic adapter tests
   instead of hitting the live endpoint.
5. Deterministic only: fixed seeds, no wall-clock or random-ID dependence inside checks.
   The audit must produce byte-identical JSON across two consecutive runs.
6. If the working tree is dirty, do not touch it. Do all work in a separate worktree. If
   this is not a git repository, stop immediately and report. **This repo is frequently
   dirty with WIP** (an earlier DQ attempt lived uncommitted for a while) — expect it and
   audit the committed baseline, never the WIP.
7. Stop conditions: wall-clock cap `$DQ_WALL_HOURS`, `$DQ_MAX_ATTEMPTS` improvement
   attempts, or 2 consecutive failed/rejected stages. On stop, finish cleanly
   (Phase 5 → 6 → 7) rather than aborting mid-change.
8. Never assume the test runner, linter, or CI host has changed. Detect them (Phase 1) and
   record what you detected in `PIPELINE_MAP.md`. The pre-tuned defaults are below, but
   verify them.
9. **No pipeline, no run.** Phase 0a decides whether this command applies at all. If it
   does not, stop and report — never scaffold tooling, never commit, never invent work.

---

## ENSEMBLE GATING

Detect whether the team tools are actually present in this session (the plugin may be
configured but not loaded):

- If the tools `team_create`, `team_spawn`, `team_tasks_add`, `team_status`,
  `team_results`, `team_merge`, `team_shutdown`, `team_cleanup` are available right now →
  **`ENSEMBLE_ACTIVE=true`**.
- Otherwise → **`ENSEMBLE_ACTIVE=false`**, regardless of config.

- **`ENSEMBLE_ACTIVE=true`** — run Phase 2 as a real read-only team and Phase 4 with
  isolated worktrees.
  - **Auditors need a shell.** Spawn them as `general` (or `build`), **never**
    `explore`/`scout` — those have no bash tool and cannot run `pytest`, `dq_audit.py`,
    or `sqlite3`; a previous run stalled exactly this way. If you cannot give an auditor a
    shell, have the **lead** run every probe and let the auditor only read the results.
  - Auditor work is read-only fan-out: spawn with `worktree: false`, instruct **no
    writes**, and have them return findings by message; the lead persists
    `findings/*.md`.
  - Implementer work is isolated: spawn with `worktree: true`, one branch per item.
  - Spawn in **waves of 2**, one verification at a time, so concurrent test/audit runs do
    not exhaust memory. Never poll `team_status`/`team_tasks_list` — wait for the
    teammate message, then read `team_results`.
  - **`team_spawn(worktree=true)` / `team_merge` operate on the session project root**
    (the checkout you were started in), and `team_merge` leaves the result **unstaged**.
    If that root is the dirty main checkout (hard rule 6), do **not** use worktree
    teammates — use the serial fallback below inside the isolated `dq/$RUN` worktree.
- **`ENSEMBLE_ACTIVE=false`** (or the base tree is dirty) — run the single-agent serial
  fallback: you play every role (auditor, planner, implementer, reviewer) in order,
  applying the **same** protocol and the same independent-review rule (review your own
  diff as a separate step, against the metric, after a clean checkout of the branch).
  State `ENSEMBLE_ACTIVE=false — serial fallback` (or `serial fallback: dirty base tree`)
  in `PIPELINE_MAP.md` so the report is honest about how it ran.

---

## Phase 0: Preflight, then isolate (git)

### 0a. Is there a data pipeline at all? (read-only, in the main tree)

Decide this **before** creating any branch, worktree, tag, or commit. It is cheap —
`git ls-files` plus a handful of greps, no data loading. Classify the repo:

| Class | Test |
|---|---|
| **`PIPELINE`** | (a) code that reads a data source **and writes a different persistent artefact**, and (b) at least one artefact that a later stage or downstream consumer reads back |
| **`DATA_ONLY`** | data artefacts exist (committed or generated), but nothing transforms them into another artefact |
| **`CODE_ONLY`** | code fetches/processes data but persists nothing another step consumes |
| **`NONE`** | neither — docs / config / pure library repo |

**tickerkit is `PIPELINE`** when the following still hold (verify, don't assume):

- **Writer** — `src/tickerkit/cache.py` creates the `entries` table and executes
  `INSERT OR REPLACE`; `src/tickerkit/store.py` exposes `save_snapshot` / `save_history`.
- **Persistent artefact** — `tickerkit_cache.sqlite3`, tracked in git.
- **Consumer** — `cache.py` `SELECT payload…`; `store.py` `load_snapshot` /
  `load_history`; `examples/pipeline.py`, `examples/print_json.py` and the notebooks read
  the models back.

Collect evidence (read-only):

```bash
git ls-files | sed -n 's/.*\.\(jsonl\|ndjson\|csv\|tsv\|parquet\|sqlite3\|sqlite\|db\)$/\1/p' | sort | uniq -c | sort -rn
grep -rn -E '(INSERT OR REPLACE|execute\(|save_snapshot|save_history|write_text|to_csv|to_json)' --include='*.py' src/ | head -40
grep -rn -E '(SELECT .+ FROM|load_snapshot|load_history|read_text|from_json)' --include='*.py' src/ examples/ | head -40
```

If the invoker passed a scope, apply the gate to the paths in that scope — but a scope
that names no pipeline is still a stop.

**If the class is `PIPELINE`** → continue to 0b.

**If the class is `DATA_ONLY`, `CODE_ONLY`, or `NONE` → STOP the run here:**

1. Do **not** create a worktree, branch, or tag. Do **not** commit anything. Do **not**
   scaffold `tools/dq_audit.py`, `PIPELINE_MAP.md`, or an empty `reports/` tree.
   Leave the working tree exactly as found (it may be dirty).
2. Write the report to `$TMPDIR/dq-$RUN/NO-PIPELINE.md` (outside the repo) and print it
   in full: the classification + evidence (commands + counts), the paths that looked like
   data and why they do not count, the missing half, and up to 3 concrete next steps.
3. Exit 0 with a short status. **A no-pipeline result is a correct outcome.**

Out of scope when the gate fails: general data-quality work, committed fixtures/samples/
seed data, and building a pipeline just to have something to audit.

### 0b. Isolate (git)

Only when the class is `PIPELINE`:

```bash
git worktree add "../$(basename "$PWD")-dq-$RUN" -b "dq/$RUN"
```

Work only inside that worktree from now on. If `dq/$RUN` already exists (re-run in the
same second), suffix it. Create `$ROOT/` there and commit an empty `README.md` stub:
`chore(dq): start run $RUN`.

Everything after this point runs **inside the worktree**. Never `cd` back to the original
tree to make changes.

> **Item-branch naming (learned the hard way).** Do **not** create item branches as
> `dq/$RUN/<item-id>` — git refuses because `dq/$RUN` already exists as a branch (a ref
> cannot be both a file and a directory). Use **`dq/$RUN-<item-id>`** (e.g.
> `dq/20261030-162253-01-cmc-shape`). The previous run hit this exact error and renamed
> every item; see `reports/data-quality/LESSONS.md` on `dq/20261030-162253`.

## Phase 1: Baseline

0. **Read prior lessons first.** Check `$DQ_LESSONS_FILE`, then
   `reports/data-quality/LESSONS.md` (the repo's cross-run home). The most recent prior
   run is branch **`dq/20261030-162253`** / tag **`dq-20261030-162253`**; if the lessons
   file is not on `main`, read it from that branch:
   `git show dq/20261030-162253:reports/data-quality/LESSONS.md`. Apply its advice before
   anything else and note in `PIPELINE_MAP.md` which lessons you applied and which no
   longer apply.
1. **Detect the toolchain.** Resolve and record in `PIPELINE_MAP.md` under `## Detection`.
   Pre-tuned expectations (verify each):
   - **Test runner** — `.venv/bin/python -m pytest` (pytest 9.1.1). `addopts = -m 'not live'`
     already excludes live API tests; `-m "not live"` is belt-and-braces. `uv` is often
     **not on PATH**; do not require it. If `.venv` is missing, fall back to `uv run pytest`,
     then `python3 -m pytest`.
   - **Worktree trick** — reuse the main checkout's `.venv` with
     `PYTHONPATH=<worktree>/src` so the worktree's source shadows the editable install.
     Verify: `.venv/bin/python -c 'import tickerkit; print(tickerkit.__file__)'` → worktree path.
   - **Lint/format** — `.venv/bin/ruff check src/ tests/ examples/ tools/` is the **CI
     gate**. `ruff format` is **not** a gate; do not reformat the tree.
   - **Type checker** — `pyright` is in `.venv` and configured `strict`, but is **not** a
     CI gate; run it only as an advisory if you touched public types.
   - **CI host** — GitHub Actions: `.github/workflows/ci.yml` runs `ruff check` then
     `pytest -m "not live"`; `publish.yml` builds/releases. A change must pass both CI steps.
   - **Nix** — `flake.nix` (uv2nix) provides a devShell; not needed when `.venv` is complete.
   - **Full-suite duration** — the offline suite is ~2 min (340 tests at `c24d4f4` →
   `124.34s`). Use a **≥300 000 ms** timeout for every full-suite gate; the default
   120 000 ms kills it mid-run.
2. **Discover the pipeline.** The stage graph is fixed for this repo — confirm it and
   record per-stage inputs/outputs, raw-vs-derived, and resolved commands in
   `PIPELINE_MAP.md`:

   ```
   sources → providers/*.py (fetch_*) → core.TickerKit._assemble / _assemble_history
          → normalise.py (UTC stamps, finite floats, book levels, candle dedupe/coverage)
          → reconcile.py (venue consensus, outliers, staleness, clock skew, crossed quotes,
                          aggregator cross-check)  |  history.py (coverage, gaps, consensus,
                          reference cross-check)
          → models.TickerSnapshot / HistoryResult
          → render.py (flat_metrics / to_records / render_report / render_markdown)
          → cache.SQLiteCache / store.QueryCache → tickerkit_cache.sqlite3 (git-tracked)
          → QueryCache.load_* / examples / notebooks
   ```

   Raw/derived classification to record (do not silently reclassify):

   | Path | Class |
   |---|---|
   | `tickerkit_cache.sqlite3` | **raw / recorded — read-only, never rewrite** |
   | `tests/fixtures/*.json` | test input (recorded HTTP shapes) |
   | `notebook/*.ipynb` | derived (built by `tools/build_notebook.py`) |
   | `dist/`, `.venv/`, `.uv-cache/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/` | derived / ignored |
   | `reports/data-quality/**` | run artefacts (committed on `dq/$RUN`) |

   Stage names for findings/audit: **`sources`, `store`, `transform`** for human findings;
   **`store`, `normalise`, `reconcile`, `history`, `config`** for `dq_audit.py` stages.
3. **Run the existing test suite** and record pass/fail in `baseline-tests.txt`. Failing
   tests that pre-date this run are `known-red` and are not your job unless DQ-related. A
   suite that cannot run at all is a `blocked` stage, not a pass.
4. **Audit tool.** tickerkit already has one from the previous run:
   `tools/dq_audit.py` (with `tests/test_dq_audit.py`), on branch `dq/20261030-162253`.
   If it is present in your worktree, **extend it**; otherwise port it from that branch
   (`git show dq/20261030-162253:tools/dq_audit.py`) rather than inventing a second
   convention. Contract to preserve:
   - **read-only** (cache opened `mode=ro`), no temp writes outside `$TMPDIR`,
     deterministic (no wall-clock/randomness/network), sorted JSON keys.
   - one JSON object per **stage** on stdout (JSON Lines), then a `summary` object.
   - **exits 0 even when anomalies are found** — an anomaly is data, not an error.
   - metric naming: a "bad thing" count/flag is `ok` when zero/false and `anomaly`
     otherwise; `n/a` when unmeasurable (e.g. missing cache).
   - stages: `store` (read the committed SQLite artefact), `normalise`, `reconcile`,
     `history`, `config` (synthetic adversarial inputs + config/README consistency).
   - Add/extend tests in `tests/test_dq_audit.py` (contract tests: read-only, deterministic,
     exit code, stage shape).
   - Commit: `feat(dq): add deterministic data-quality audit` (or `refactor(dq): …` if
     extending).
5. **Run it twice** and diff (`cmp`). If not byte-identical, fix determinism before
   proceeding. Save the first run as `baseline.json`. Commit:
   `chore(dq): record baseline metrics`.

Checks to cover (skip any that do not apply, record why in `PIPELINE_MAP.md`):

- schema/dtype drift; nulls and NaN/inf; duplicate keys
- timestamp monotonicity, UTC awareness, gaps vs expected cadence
- outliers/spikes (robust z, MAD, bad ticks); stale or frozen values
- cross-source alignment; unit/scale consistency (bps vs percent, depth bands not fractional)
- row-count conservation between stages (`coverage.candles == len(series.candles)`)
- config-vs-code consistency (`config.undocumented_env_vars`, thresholds positive)
- serialisation: cache/store must emit strict JSON (no bare `NaN`/`Infinity`)
- venue consensus correctness: crossed/non-positive quotes, clock skew, stale exclusion,
  wide spread, aggregator cross-check
- history candle validity: positive prices, `low <= open/close <= high`, non-negative
  volume, dedupe/sort, non-positive/NaN closes never enter consensus
- provenance completeness (every value attributable; `price_source` follows the price branch)
- **label/feature leakage, train/eval overlap → N/A** (no ML code)

Vocabulary to reuse in findings (existing `Discrepancy.kind` values): `aggregator_disagreement`,
`aggregator_stale`, `aggregator_vs_consensus`, `clock_skew`, `consensus_disagreement`,
`consensus_wide_spread`, `crossed_quote`, `error`, `history_consensus_low_confidence`,
`history_invalid_candle`, `history_reference_vs_consensus`, `history_source_outlier`,
`market_field_source_mismatch`, `outlier_excluded`, `resolution`, `stale_excluded`.

## Phase 2: Audit (parallel team, read-only)

One AUDITOR per area, each with a narrow scope: **sources** (providers/adapters),
**store** (cache/store/serialisation), **transform** (normalise/reconcile/history/models).
Context budget matters: each member must stay well under ~200k tokens, so give them
**file paths and stage names, never pasted data**, and make them sample/aggregate rather
than load full datasets.

Each auditor writes `$ROOT/findings/<area>.md` (or returns it by message for the lead to
persist) containing, per finding: id, severity (critical/high/med/low), evidence
(command + numeric result, or `file:line` + fixture), root cause hypothesis, proposed fix,
risk, and **the proving metric**. Auditors do **NOT** edit code.

- For **settings that require HTTP fixtures** (CMC/CoinPaprika/CoinGecko/DefiLlama/ccxt),
  the network-free audit cannot probe the adapter directly — the proving metric may be a
  **deterministic adapter test** (replay a fixture through `respx`), not a `dq_audit`
  metric. Say so in the finding; do not fake a synthetic metric.
- Any static-only finding the lead could not verify must be marked **record-only**.

Lead commits all findings: `docs(dq): audit findings for <area>`.

## Phase 3: Plan

Lead merges findings into `$ROOT/PLAN.md`: a ranked list of improvements
(severity × confidence / risk), each with its target metric, acceptance rule, and owning
stage. Drop anything that cannot be verified with a metric or test, and log it under
"Not attempted" with the reason. Commit: `docs(dq): improvement plan`.

## Phase 4: Improve (isolated branches)

Take plan items in rank order, up to `$DQ_MAX_ATTEMPTS`. For each item use one worktree
and one branch **`dq/$RUN-<item-id>`** (see 0b — never `dq/$RUN/<item-id>`) created from
`dq/$RUN`. Items that touch the same files run serially; independent items may run in
parallel (waves of 2, one verification at a time).

Implementer loop (max 3 tries per item):
1. Write/extend a failing test or metric check first (put DQ invariants in
   `tests/test_data_quality.py` if present, otherwise the matching module test —
   `test_reconcile.py`, `test_history.py`, `test_models.py`, `test_cache.py`,
   `test_provenance.py`, `providers/test_*.py`). Do not create a duplicate convention.
2. Make the smallest change that fixes it.
3. Run the **targeted** tests, then `ruff check`, then the **full** offline suite
   (≥300 s timeout) **and** `dq_audit.py`.
4. Commit on the item branch: `fix(dq/<stage>): <what>` with a body containing evidence:
   metric before → after, tests added, risks.

Acceptance (an independent REVIEWER/EVALUATOR checks, never the implementer):
- target metric improved, no other metric regressed beyond noise
- full test suite no worse than baseline; new tests pass; `ruff check` clean
- no leakage introduced (N/A here — state that); audit output deterministic across 2 runs
- diff touches only what the item needs

If accepted: lead merges with `git merge --no-ff dq/$RUN-<item-id>` into `dq/$RUN`,
appends a row to `$ROOT/LEDGER.md` (item, commit, metric before/after, verdict). With the
ensemble, `team_merge` squash-merges and leaves the result **unstaged** — commit it before
spawning the next worktree teammate. If rejected or conflicting: do not merge; record the
reason in `LEDGER.md` and remove the item branch's worktree only (keep the branch for
traceability). Two consecutive rejections = stop condition.

> **Known follow-ups from the previous run** — read them, do not blindly redo them:
> 1. **ccxt non-USD quote relabel (high, deferred).** `_prefer_quote`/`_rank_markets` fall
>    back to a USDT/other-quote market and the ticker is then stamped with the target
>    currency; `is_fiat_equivalent` ignores the target. A correct fix is a product
>    decision (drop the venue vs apply FX) — treat as a plan item with an explicit decision
>    in `DECISIONS.md`, not an unattended behaviour change.
> 2. **One-sided history completeness (high, not attempted).** `build_coverage` treats a
>    one-sided range as complete in some cases. Verify against the current code first.

## Phase 5: Re-audit

On `dq/$RUN`, run the full test suite and `dq_audit.py`; save `final.json`; write
`$ROOT/SUMMARY.md` with a before/after table per metric, accepted/rejected items,
remaining issues, and recommended follow-ups. Commit: `docs(dq): final metrics and summary`.

## SELF-IMPROVEMENT TOGGLE

This command records what THIS run learned about **the command's own execution** in
tickerkit — not about the pipeline — and leaves it where the next run will find it.

```
SELF_IMPROVE=true
```

- **`SELF_IMPROVE=true`** (current) runs Phase 6 after Phase 5, before Phase 7.
- **`SELF_IMPROVE=false`** skips Phase 6 entirely — Phases 0-5 and 7 still run unchanged.

Grounding discipline: every lesson must reference something that actually happened this
run or exists in the repo now (`file:line`, or the exact command and its output). Never
invent future-proofing. `no lessons this run` is a valid and expected result.

> **Portability note.** This command is now **repo-local** at
> `.opencode/commands/data-quality.md`, but a run is isolated on `dq/$RUN` and the base
> branch is off-limits (hard rule 1). So Phase 6 *records* lessons in the audited branch
> and leaves the command edit to a human (or a later run that starts from `main`). Do
> **not** edit `main`'s copy of this file from inside a run.

## Phase 6 — Self-improvement

### 6.1 Capture lessons as you go (lead, inline)

From Phase 1 onward, append to `$ROOT/LESSONS.md` whenever this command's own
instructions mislead you. A lesson is about the **command**, not the data:

- an instruction that was wrong or stale for this repo (a path, command, tool, or stage
  name it assumed)
- a step that silently no-op'd, or needed a manual workaround to do anything
- a detection the command should have done automatically and didn't
- a stop condition or acceptance rule that fired wrongly
- an environment trap (dirty tree, no `uv` on PATH, detached HEAD, no `origin/HEAD`)

Format per entry:

```
- what the command said → what actually happened
  evidence: <file:line of the guidance> | <exact command + output>
  suggested edit: <one line>
```

If nothing qualified: write `no lessons this run` under a `## Lessons` heading. Do not
manufacture lessons.

### 6.2 Audit only the guidance you actually relied on

Do not sweep the repo. Check the files this run obeyed or trusted:

- `README.md` (Caching, Accuracy and reconciliation, Reliability, Configuration, Conventions)
- `pyproject.toml` (pytest/ruff/pyright config), `.github/workflows/ci.yml`
- `flake.nix` (devShell, if used)
- `tools/dq_audit.py`, `tests/test_dq_audit.py`, `tests/conftest.py`
- this command file (`.opencode/commands/data-quality.md`) — but do not edit it from a run

For each, report `OK` / `STALE` / `MISSING` with evidence. Put the table in
`$ROOT/LESSONS.md` under `## Guidance audit`. This is where most real lessons come from —
a stale path costs every future run.

### 6.3 Persist the lessons — append-only

Choose exactly ONE destination, first match wins:

1. **`$DQ_LESSONS_FILE`** if set, exists, and is git-tracked.
2. **`reports/data-quality/LESSONS.md`** — the repo's cross-run home (there is no
   `AGENTS.md` / `GOTCHAS.md` / `docs/lessons/` convention here). This is one level above
   `$ROOT`, so Phase 1 can read it next time. Create it if missing.
3. **`$DQ_DIR/LESSONS.md`** — same file; keep it at the repo's `reports/data-quality/`.

Rules:
- **Append-only.** Never delete, reorder, or rewrite earlier entries.
- Heading: `### <UTC date> — data-quality run <RUN>` then the bullets from 6.1.
- Never write into a raw/recorded/append-only data path, and never into a build output dir.
- If the destination lives on `dq/$RUN` and Phase 7 does **not** push a PR, the lessons
  would be lost with the branch — so also echo them into the final status output.

Commit on `dq/$RUN` only: `docs(dq): run lessons`.

### 6.4 Efficiency lens (proposal only — never build it here)

Read `$ROOT/LEDGER.md` and the run timeline, and measure:

- attempts used vs `$DQ_MAX_ATTEMPTS`, and rejections
- how many times the audit tool was re-run by hand
- whether the same multi-step sequence repeated per item (e.g. re-running the full suite
  to compare one metric)
- wall-clock span vs `$DQ_WALL_HOURS`, and which phase dominated

If one pattern genuinely repeated, append ONE entry under `## Tooling proposals` in the
lessons file: the idea, the measured repetition (counts, not vibes), and the words
**"proposal only — not built in this run"**. Never implement it in the same run. No
repetition → write `no efficiency proposal this run`.

> A previous run already proposed a `dq_verify` helper (targeted pytest + ruff + audit
> twice + full pytest, ~45 invocations over 9 items). If it recurs, cite the new counts
> rather than repeating the old proposal verbatim.

### 6.5 Feed-forward (the only real loop)

- Phase 1 step 0 must read `reports/data-quality/LESSONS.md` before writing
  `PIPELINE_MAP.md`.
- State explicitly which prior lessons were applied and which no longer apply.
- Never silently ignore a lesson — if it is wrong now, say so in `DECISIONS.md` and propose
  removing it (the human applies that).

---

## Phase 7: Finish

1. Ensure `dq/$RUN` is clean and every change is in a commit — including Phase 6's
   `docs(dq): run lessons`. Tag it `dq-$RUN` (if the tag already exists, use
   `dq-$RUN-<n>` and record which one you used).
2. If `$DQ_PUSH` is set **and** `gh auth status` succeeds **and** the remote is GitHub:
   push `dq/$RUN` and open a PR **into the base branch captured at start** (normally
   `main`; this repo has a single `main`, not branch-per-host), using `SUMMARY.md` as the
   body (`gh pr create --base <branch>`). Record the chosen target in `DECISIONS.md`. If
   any condition fails, do **not** push — say which condition failed.
3. Remove the temporary worktrees you created (not the branches).
4. Print a final 10-line status: repo, branch, tag, accepted/rejected counts, headline
   metric deltas, whether a PR was opened, the Phase 6 lesson count, and anything that
   needs a human decision next time.
