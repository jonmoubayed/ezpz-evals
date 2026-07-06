# Design: Threshold recommender · Eval-as-CI · GT bootstrapping

**Date:** 2026-07-05 · **Status:** approved (brainstormed + section-by-section review)
**Structure:** one spec, three independently-shippable phases, each its own PR.
**Ship order:** Phase A (threshold recommender) → Phase B (CI action) → Phase C (GT bootstrapping).

## Context & goals

Three adoption/depth features on top of the complete M0–M8 harness:

- **Phase A** answers the business question document-AI is bought for: *"at what confidence
  threshold can I auto-accept, and what human-review rate does that leave?"*
- **Phase B** turns ezpz from a tool you run into a tool teams depend on: an eval regression
  gate on PRs ("codecov for extraction accuracy").
- **Phase C** attacks the real cost of evals — labeling — by extending the M8 proposals ledger
  from *correcting* GT to *authoring* it via pipeline consensus (silver labels, human-approved).

**Decisions made during brainstorming:**

| Decision | Choice |
| --- | --- |
| Work structure | One spec + one implementation plan, 3 phases, each shippable/PR'd alone |
| CI baseline source | Committed baseline file (`ezpz export` JSON in the consuming repo), promoted deliberately |
| GT proposal sources | Both: passive harvest from existing runs first, then active `ezpz bootstrap` command |
| Approach (all phases) | No new subsystems: pure functions + thin CLI/UI/YAML over existing contracts |

**Cardinal invariants respected everywhere:** scoring/reporting read only canonical shapes
(#2); runs stay immutable — baseline promote just exports, bootstrap creates a normal run (#7);
the three GT states stay distinct — Phase C is *built on* the `not_labeled` state (#6); free
fixes re-derive from the raw-artifact cache (#5). No new runtime dependencies in any phase.

---

## Phase A — Threshold recommender

### Engine (`src/ezpz/engine/aggregate.py`)

Two pure functions next to `calibration` / `calibration_buckets`, using the identical
(doc_id, pipeline_id, field) → `FieldValue.confidence` join:

- **`threshold_sweep(scores, results) -> dict[pipeline_id, list[point]]`**
  Groups by `pipeline_id`; sweeps the **unique emitted confidence values** as candidate
  thresholds (exact sweep, no binning — cell counts are small). Each point:
  `{threshold, automation_rate, precision, n}` where `automation_rate` = fraction of
  confidence-carrying cells with `conf >= threshold`, `precision` = accuracy within that set.

- **`recommend_threshold(scores, results, target_precision=0.99, min_n=30) -> dict[pipeline_id, rec]`**
  The inverse query, per pipeline: the **lowest** threshold whose precision ≥ target (lowest
  maximizes automation). Returns
  `{threshold, automation_rate, precision, ci_low, ci_high, n, per_field, warnings}`.
  - CI via existing `bootstrap_ci` over the auto-accepted subset (precision at high thresholds
    rides on few cells; don't hide that).
  - `per_field`: same inverse query per field; fields with `n < min_n` are flagged
    `unreliable: true` (no recommendation) but still count toward the global one.
  - Pipeline emits no confidences → `{"n": 0}` (same convention as `calibration`).
  - No threshold reaches target → `threshold: null` + `best: {threshold, precision,
    automation_rate}` — the honest answer is "thresholding can't hit the target; improve the
    pipeline."

### CLI

`ezpz analyze <run_id> --target-precision 0.99` grows an "automation threshold" section
(no new command — this is strategy diagnostics): per pipeline, one recommendation sentence
(*"auto-accept ≥0.72 → 68% automation at 99.1% precision [97.8, 100] on n=214"*) plus a compact
sweep table. Pipelines with no confidence get a one-line note, not an error.

### UI

Existing **Analyze tab** gains an "Automation" section:

- New read-only endpoint `GET /api/thresholds?run=…&target=…` — view-model in `ui/data.py`,
  route in `server.py`, same pattern as every existing read endpoint.
- Renders per pipeline: automation-rate-vs-precision curve (inline SVG, same idiom as the
  Pareto chart), a target-precision input (default 0.99), the recommended-threshold marker,
  and the per-field table with low-n badges.

### Testing

Pure-function tests with synthetic scores/results (known confidences): sweep points, tie
handling, no-achievable-target, empty-confidence, low-n flagging, CI presence. Endpoint test in
the existing `tests/test_ui_server_http.py` pattern. No network, no new deps.

---

## Phase B — Eval-as-CI (gate command + GitHub Action)

### Python side (GitHub-agnostic, all pytest-testable)

- **Export loader** — `store` grows `load_export(path)` reconstructing canonical `Run`,
  results, and `FieldScore`s from an `ezpz export` JSON file. The store owns the export format,
  so it owns the loader. Validates shape; errors clearly on mismatch (include an export
  format guard so a stale/foreign file fails loudly, not weirdly). `paired_compare` stays pure
  and source-agnostic.

- **`ezpz baseline promote <run_id> --out evals/baseline.json`** — writes `store.export(run_id)`
  to the given path. Updating a baseline is a deliberate, reviewable git change in the
  consuming repo.

- **`ezpz gate <experiment.yaml> --baseline evals/baseline.json --budget-usd X --fail-under Y
  --max-regression Z --md-out report.md --json`** — thin composition:
  1. Run the experiment via the existing executor path (budget-capped, cache-aware, resumable).
  2. `paired_compare` current run vs baseline file on shared (doc, field, scorer) cells.
  3. Verdict from two gates:
     - **absolute floor**: any pipeline accuracy < `--fail-under` (existing semantics);
     - **regression gate**: accuracy delta worse than `-Z` **and not within noise**
       (reuses `paired_compare`'s within-noise flag so bootstrap jitter can't fail builds).
  4. Emit: markdown report (leaderboard, delta table, per-field regressions, cost), JSON
     verdict on stdout, exit code 0 (pass) / 2 (fail) — matching `--fail-under`'s convention.
  - **Missing baseline file → report-only mode, exit 0** (adoption has no chicken-and-egg).
  - Budget refusal surfaces as a distinct verdict (`no_verdict: budget`), **exit 3** — a
    no-verdict is not a fail (exit 2) and must not be confused with one.

- **Markdown formatter** — pure `verdict dict → str` function in `cli/` (unit-tested; the PR
  comment body and `--md-out` share it).

### Action side (`action/action.yml`, composite, near-zero logic)

`uses: jonmoubayed/ezpz-evals/action@v1`

| Input | Notes |
| --- | --- |
| `experiment` | required — path to experiment YAML in the consuming repo |
| `budget-usd` | **required** — spending money must be explicit |
| `baseline` | default `evals/baseline.json` |
| `fail-under`, `max-regression` | optional gates, passed through |
| `extras` | e.g. `anthropic,gemini` — appended to the pip install |
| `comment` | default `true` — post/refresh the sticky PR comment |
| `github-token` | default `${{ github.token }}` |

Steps: setup-python → `pip install "ezpz-evals[<extras>]"` (PyPI when published; until then a
git URL pinned to the action's own ref) → `ezpz gate … --md-out` → sticky PR comment via `gh`
with marker `<!-- ezpz-gate:<experiment-path> -->` (find-and-update, so pushes edit one comment
instead of spamming). Outputs: `verdict`, `report-path`; the step's exit code is the gate.

- **Comment posting is best-effort**: a comment failure warns; the verdict is only the exit code.
- API keys arrive as normal workflow env secrets (documented). **Documented limitation:** fork
  PRs don't receive secrets — run the gate on trusted branches or with the fake/cached path.
- **Baseline refresh recipe** ships as documentation, not code: a main-branch workflow that
  runs the experiment, `ezpz baseline promote`, and opens a baseline-bump PR.

### Testing

Pytest: loader round-trip (export → file → load → compare), verdict logic (floor / regression /
within-noise / missing-baseline / budget-refusal), markdown formatter, `ezpz gate` end-to-end
with the fake adapter + temp store + baseline file (no network, no keys). The action gets a
**self-test workflow in this repo** running it against `examples/experiments/fake_smoke.yaml`
($0) and asserting outputs + sticky-comment body — this is the phase's DoD command.

---

## Phase C — GT bootstrapping (silver labels through the ledger)

### 1. Passive harvest — new triage signal `unlabeled_consensus` (`climb/triage.py`)

Sibling of `_signal_consensus_vs_gt`, for cells where `_gt_state` returns `not_labeled`:

- Collect canonical predictions only from pipelines that actually produced one (**same
  errored-pipeline guard** — errored results have no `norm_pred` entry, so no fake `None`
  consensus). `UNPARSEABLE` predictions are excluded from voting.
- Consensus = **≥2 agreeing and the agreeing group outnumbers the rest** (same majority
  semantics as `consensus_vs_gt`). The signal function takes `min_agree` (default 2); the
  passive triage queue always uses the default — only the bootstrap command's `--min-agree`
  flag raises it.
- A genuine null-consensus (pipelines ran fine, all said null) proposes `{state: absent}` —
  matching the null-consensus→absent convention already in `consensus_vs_gt`.
- Suggested fix reuses **`fix_type: gt_correction`** with `before: {state: not_labeled}` →
  `after: {state: present, value}` or `{state: absent}`. (The ledger's `GtState` +
  `_validate_gt_correction` already accept this transition — verified.)
- Evidence rows: per-pipeline canonical values + mean confidence where available
  (display-only; consensus is by count, not confidence — YAGNI).
- New no-fix sibling kind **`unlabeled_disagreement`** (like `normalizer_suspect`,
  `suggested: null`): not-labeled cells where predictions split, surfaced for manual labeling
  instead of vanishing. Both kinds get entries in `_KIND_WEIGHTS`.

### 2. Apply/undo extension (`climb/fixes.py`)

`_apply_gt_correction`'s drift guard already treats a field missing from the GT file as
`not_labeled`. One new capability: **creating a GT file that does not exist yet** (fully
unlabeled doc). The snapshot machinery records "file did not exist" so undo **deletes** the
created file rather than restoring empty content. GT resolves by slug convention, so new files
are picked up without manifest changes.

### 3. Batch approve (labeling is high-volume)

- `POST /api/climb/approve` accepts `ids: [...]` (single-id form stays valid).
- Sequential apply with **per-item error containment** (one drift refusal doesn't sink the
  batch; failures return as rows — the gdrive convention).
- **Single deferred rescore**: `fixes.py` gains `apply_proposals_batch` splitting the edit
  step from the rescore step, so N GT edits trigger one rescore pass, not N.
- Free fixes only (`gt_correction` is free); paid re-runs stay individual.
- UI: checkboxes on the Climb proposals pane + "Approve N selected", filterable by kind.

### 4. Active bootstrap — `ezpz bootstrap <experiment.yaml> --budget-usd X [--min-agree 2]`

1. Runs the experiment through the normal executor — an ordinary **immutable run**
   (cache-aware: re-bootstrapping is free).
2. Harvests `unlabeled_consensus` items from that run and auto-creates ledger proposals
   (`created_by: "bootstrap"`, status `proposed`).
3. **Idempotent**: skip creating a proposal when an open (proposed/approved) one exists for
   the same (doc, field, fix_type).
4. Prints: *"M fields proposed (K present / J absent), D disagreements need manual review —
   `ezpz view` → Climb tab."*

No new tables, no new fix types, no new UI panes — review happens in the existing Climb tab.

### Error handling

Budget refusal identical to `run`; drift guard refuses stale proposals (field hand-labeled
after proposal creation); errored/`UNPARSEABLE` pipelines can't vote; batch failures contained
per item.

### Testing

Signal unit tests (agreement / split / errored-guard / null→absent / UNPARSEABLE exclusion /
min-agree); ledger round-trip for `not_labeled→present` including file-creation undo; batch
endpoint containment + single-rescore assertion; `bootstrap` end-to-end with the fake adapter
(agreeing + disagreeing docs configured — no network); UI multi-select smoke via the existing
http-test pattern.

---

## Cross-cutting

- **No new runtime dependencies** in any phase. Phase B adds only repo files (`action/`), docs,
  and CLI code.
- **DoD per phase** (before its PR): `pytest`, `ruff check`, `mypy src` all green, plus:
  - Phase A: `ezpz analyze <cached run> --target-precision 0.99` shows the section; Analyze tab
    renders it against the seeded store.
  - Phase B: action self-test workflow green on a PR in this repo (fake adapter, $0).
  - Phase C: new no-key demo fixture — an unlabeled doc added to
    `examples/datasets/fake_invoices_v1/` plus `examples/experiments/fake_bootstrap.yaml`
    (two agreeing fake pipelines + one dissenter); `ezpz bootstrap` proposes labels for it;
    batch-approve in the Climb tab writes the GT file; undo deletes it.
- **Out of scope (YAGNI, deliberate):** confidence-weighted voting; per-field thresholds
  driving executor behavior (recommendation only); posting PR comments from Python (GitHub
  coupling lives in the action YAML); active-learning doc selection; publishing to the GitHub
  Marketplace (needs PyPI release first — separate task).
