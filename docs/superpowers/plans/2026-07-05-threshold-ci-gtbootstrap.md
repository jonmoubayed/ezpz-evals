# Threshold Recommender · Eval-as-CI · GT Bootstrapping — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship three independent features per the approved spec (`docs/superpowers/specs/2026-07-05-threshold-ci-gtbootstrap-design.md`): (A) an automation-threshold recommender, (B) an eval regression gate + GitHub Action, (C) silver-label GT bootstrapping through the M8 ledger.

**Architecture:** No new subsystems. Phase A = two pure functions in `engine/aggregate.py` + CLI/UI surfaces. Phase B = an export loader in `store`, a pure verdict module `engine/gate.py`, thin `baseline`/`gate` CLI commands, and a near-zero-logic composite action. Phase C = one new triage signal + an edit/rescore split in `climb/fixes.py` for batch approve + a thin `bootstrap` command.

**Tech Stack:** Python 3.10–3.12, pydantic, typer, stdlib HTTP UI (vanilla-JS single-file SPA), pytest. No new runtime dependencies anywhere.

## Global Constraints

- Work on branch `feat/threshold-ci-gtbootstrap`; each phase ends in its own PR (Phase B and C branch from the previous phase's merged main, or stack if unmerged).
- After any change: `pytest` and `ruff check`. Before each phase's PR: `mypy src` too (CI runs it — see memory `run-mypy-before-push`).
- Run everything via the project venv: `source .venv/bin/activate` (system python3 is 3.9 — too old).
- Cardinal invariants (CLAUDE.md): scorers/aggregation read only canonical shapes; runs immutable; three GT states distinct; never normalize in adapters; `extras` never read downstream.
- Errors: never silently-empty; classified `transport|parse|refusal|timeout|unknown`.
- Exit-code contract for `ezpz gate`: **0** pass / report-only, **2** gate fail, **3** no-verdict (budget refusal).
- All new public functions get type annotations.
- Dense hand-formatted code style; do NOT run `ruff format` over whole files.

---

## Phase A — Threshold recommender (ships as PR "feat: automation-threshold recommender")

### Task 1: `threshold_sweep` + `recommend_threshold` in `engine/aggregate.py`

**Files:**
- Modify: `src/ezpz/engine/aggregate.py` (append after `calibration_buckets`, before `extras_rate`)
- Test: `tests/test_thresholds.py` (create)

**Interfaces:**
- Consumes: `FieldScore` (`ezpz.core.score`), `ExtractionResult`/`FieldValue` (`ezpz.core.result`), `bootstrap_ci` (same module).
- Produces:
  - `threshold_sweep(scores: list[FieldScore], results: list[ExtractionResult]) -> dict[str, list[dict]]` — pipeline_id → ascending-threshold points `{threshold, automation_rate, precision, n}`.
  - `recommend_threshold(scores, results, target_precision: float = 0.99, min_n: int = 30) -> dict[str, dict]` — pipeline_id → recommendation dict (shapes below). Tasks 2–4 rely on these exact key names.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_thresholds.py
"""threshold_sweep + recommend_threshold: pure functions over (FieldScore, ExtractionResult)."""
from __future__ import annotations

from ezpz.core.result import ExtractionResult, FieldValue, ResultStatus
from ezpz.core.score import FieldScore
from ezpz.engine.aggregate import recommend_threshold, threshold_sweep


def _cell(doc: str, pid: str, field: str, conf: float | None, passed: bool):
    """One (result-field, score) pair for a single cell."""
    r = ExtractionResult(
        doc_id=doc, pipeline_id=pid, status=ResultStatus.OK,
        fields={field: FieldValue(value="x", confidence=conf)},
    )
    s = FieldScore(doc_id=doc, pipeline_id=pid, field=field, scorer="exact",
                   value=1.0 if passed else 0.0, passed=passed)
    return r, s


def _mk(cells):
    results = [c[0] for c in cells]
    scores = [c[1] for c in cells]
    return scores, results


def test_sweep_points_are_ascending_and_correct():
    # p1: conf .9 pass, .8 pass, .5 fail  -> thresholds [.5,.8,.9]
    scores, results = _mk([
        _cell("d1", "p1", "a", 0.9, True),
        _cell("d2", "p1", "a", 0.8, True),
        _cell("d3", "p1", "a", 0.5, False),
    ])
    sweep = threshold_sweep(scores, results)["p1"]
    assert [pt["threshold"] for pt in sweep] == [0.5, 0.8, 0.9]
    assert sweep[0] == {"threshold": 0.5, "automation_rate": 1.0, "precision": round(2 / 3, 4), "n": 3}
    assert sweep[1] == {"threshold": 0.8, "automation_rate": round(2 / 3, 4), "precision": 1.0, "n": 2}
    assert sweep[2] == {"threshold": 0.9, "automation_rate": round(1 / 3, 4), "precision": 1.0, "n": 1}


def test_recommend_picks_lowest_threshold_meeting_target():
    scores, results = _mk([
        _cell("d1", "p1", "a", 0.9, True),
        _cell("d2", "p1", "a", 0.8, True),
        _cell("d3", "p1", "a", 0.5, False),
    ])
    rec = recommend_threshold(scores, results, target_precision=0.99, min_n=1)["p1"]
    assert rec["threshold"] == 0.8          # lowest t with precision >= .99
    assert rec["automation_rate"] == round(2 / 3, 4)
    assert rec["precision"] == 1.0
    assert rec["n"] == 2
    assert "ci_low" in rec and "ci_high" in rec
    assert rec["target"] == 0.99


def test_recommend_unreachable_target_returns_null_with_best():
    scores, results = _mk([
        _cell("d1", "p1", "a", 0.9, True),
        _cell("d2", "p1", "a", 0.9, False),   # ties at every threshold: precision .5
    ])
    rec = recommend_threshold(scores, results, target_precision=0.99, min_n=1)["p1"]
    assert rec["threshold"] is None
    assert rec["best"]["precision"] == 0.5
    assert rec["n"] == 2


def test_no_confidence_pipeline_reports_n0():
    scores, results = _mk([_cell("d1", "p1", "a", None, True)])
    rec = recommend_threshold(scores, results, min_n=1)
    assert rec["p1"] == {"n": 0}
    assert threshold_sweep(scores, results) == {}


def test_per_field_breakdown_flags_low_n():
    cells = [_cell(f"d{i}", "p1", "a", 0.9, True) for i in range(3)]
    cells += [_cell(f"e{i}", "p1", "b", 0.9, True) for i in range(1)]
    scores, results = _mk(cells)
    rec = recommend_threshold(scores, results, target_precision=0.5, min_n=3)["p1"]
    by_field = {pf["field"]: pf for pf in rec["per_field"]}
    assert by_field["a"]["threshold"] == 0.9          # n=3 >= min_n: recommended
    assert by_field["b"] == {"field": "b", "n": 1, "unreliable": True}
    assert any("b" in w for w in rec["warnings"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_thresholds.py -v`
Expected: FAIL — `ImportError: cannot import name 'threshold_sweep'`

- [ ] **Step 3: Implement in `src/ezpz/engine/aggregate.py`** (append after `calibration_buckets`)

```python
def _conf_pairs(scores, results) -> dict[str, list[tuple[float, float, str]]]:
    """Per pipeline: (confidence, pass01, field) for every score whose field emitted confidence.
    Same (doc_id, pipeline_id, field) join as `calibration`."""
    conf = {
        (r.doc_id, r.pipeline_id, name): fv.confidence
        for r in results for name, fv in r.fields.items()
    }
    by_pipe: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    for s in scores:
        c = conf.get((s.doc_id, s.pipeline_id, s.field))
        if c is None:
            continue
        by_pipe[s.pipeline_id].append((c, 1.0 if s.passed else 0.0, s.field))
    return by_pipe


def threshold_sweep(scores, results) -> dict[str, list[dict]]:
    """Per pipeline, the automation-rate/precision curve over the UNIQUE emitted confidence
    values as candidate thresholds (exact sweep, no binning — per-run cell counts are small).
    Each point: auto-accept every field with conf >= threshold."""
    out: dict[str, list[dict]] = {}
    for pid, pairs in _conf_pairs(scores, results).items():
        total = len(pairs)
        points = []
        for t in sorted({c for c, _, _ in pairs}):
            kept = [p for c, p, _ in pairs if c >= t]
            points.append({
                "threshold": round(t, 4),
                "automation_rate": round(len(kept) / total, 4),
                "precision": round(sum(kept) / len(kept), 4),
                "n": len(kept),
            })
        out[pid] = points
    return out


def _recommend_one(pairs: list[tuple[float, float, str]], target: float) -> dict:
    """Lowest threshold whose precision >= target (lowest maximizes automation); if unreachable,
    {'threshold': None, 'best': <highest-precision point>} so the honest answer is visible."""
    total = len(pairs)
    best: "dict | None" = None
    for t in sorted({c for c, _, _ in pairs}):
        kept = [p for c, p, _ in pairs if c >= t]
        prec = sum(kept) / len(kept)
        point = {
            "threshold": round(t, 4),
            "automation_rate": round(len(kept) / total, 4),
            "precision": round(prec, 4),
            "n": len(kept),
        }
        if best is None or point["precision"] > best["precision"]:
            best = point
        if prec >= target:
            lo, hi = bootstrap_ci(kept)
            return {**point, "ci_low": lo, "ci_high": hi, "target": target}
    return {"threshold": None, "target": target, "best": best, "n": total}


def recommend_threshold(
    scores, results, target_precision: float = 0.99, min_n: int = 30
) -> dict[str, dict]:
    """Per pipeline: the confidence threshold to auto-accept at, targeting `target_precision`
    among auto-accepted fields. Adds a per-field breakdown; fields with n < min_n are flagged
    unreliable instead of recommended. Pipelines that emit no confidence -> {'n': 0}."""
    by_pipe = _conf_pairs(scores, results)
    pids = {r.pipeline_id for r in results} | {s.pipeline_id for s in scores}
    out: dict[str, dict] = {}
    for pid in sorted(pids):
        pairs = by_pipe.get(pid)
        if not pairs:
            out[pid] = {"n": 0}
            continue
        rec = _recommend_one(pairs, target_precision)
        by_field: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
        for c, p, f in pairs:
            by_field[f].append((c, p, f))
        per_field, warnings = [], []
        for fname in sorted(by_field):
            group = by_field[fname]
            if len(group) < min_n:
                per_field.append({"field": fname, "n": len(group), "unreliable": True})
                warnings.append(f"{fname}: n={len(group)} < {min_n} — too few cells to recommend")
            else:
                per_field.append({"field": fname, **_recommend_one(group, target_precision)})
        rec["per_field"] = per_field
        rec["warnings"] = warnings
        out[pid] = rec
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_thresholds.py -v`
Expected: 5 passed

- [ ] **Step 5: Full suite + lint, then commit**

Run: `.venv/bin/pytest -q && .venv/bin/ruff check`
Expected: all pass, no lint errors

```bash
git add src/ezpz/engine/aggregate.py tests/test_thresholds.py
git commit -m "feat(aggregate): threshold_sweep + recommend_threshold (automation-rate inverse query)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 2: `ezpz analyze --target-precision` CLI section

**Files:**
- Modify: `src/ezpz/cli/main.py` — the `analyze` command (currently `def analyze(run_id: str):` around line 466)
- Test: `tests/test_cli_analyze_thresholds.py` (create)

**Interfaces:**
- Consumes: `recommend_threshold` from Task 1 (import it in the existing `from ezpz.engine.aggregate import …` line).
- Produces: `ezpz analyze <run_id> --target-precision 0.99` prints an "automation threshold" table. No downstream consumers.

- [ ] **Step 1: Write the failing test**

Seed a tmp store the way `tests/test_climb_triage.py` does (its `_store`/`_task`/`_pc`/`_result`/`_score` helpers — copy the minimal ones needed; do not import from another test module):

```python
# tests/test_cli_analyze_thresholds.py
"""ezpz analyze --target-precision prints the automation-threshold section."""
from __future__ import annotations

from typer.testing import CliRunner

from ezpz.cli.main import app
from ezpz.core.result import ExtractionResult, FieldValue, ResultStatus
from ezpz.core.run import PipelineConfig, Run, RunStatus
from ezpz.core.score import FieldScore
from ezpz.store.sqlite import SqliteStore

runner = CliRunner()


def _seed(tmp_path) -> str:
    store = SqliteStore(str(tmp_path / "db.sqlite"))
    store.init_db()
    pc = PipelineConfig(adapter="fake", config={"label": "conf"})
    pid = pc.config_hash
    run = Run(run_id="r1", dataset_ref="d@1", task_ref="t@1", pipelines=[pc],
              scorers=[], status=RunStatus.COMPLETE)
    store.save_run(run)
    for i, (conf, passed) in enumerate([(0.9, True), (0.8, True), (0.5, False)]):
        store.save_result(ExtractionResult(
            doc_id=f"d{i}", pipeline_id=pid, status=ResultStatus.OK,
            fields={"a": FieldValue(value="x", confidence=conf)}), run_id="r1")
        store.save_score(FieldScore(doc_id=f"d{i}", pipeline_id=pid, field="a",
                                    scorer="exact", value=1.0 if passed else 0.0,
                                    passed=passed), run_id="r1")
    return str(tmp_path / "db.sqlite")


def test_analyze_prints_threshold_section(tmp_path, monkeypatch):
    db = _seed(tmp_path)
    monkeypatch.setenv("EZPZ_DB", db)
    result = runner.invoke(app, ["analyze", "r1", "--target-precision", "0.99"])
    assert result.exit_code == 0, result.output
    assert "automation" in result.output.lower()
    assert "0.8" in result.output          # the recommended threshold
```

NOTE: check how `SqliteStore()` resolves its default path first (`grep -n "EZPZ_DB\|def __init__" src/ezpz/store/sqlite.py`). If the CLI uses a different env/path convention (e.g. `$EZPZ_HOME` or cwd `.ezpz/`), adapt the monkeypatch to that convention — existing CLI tests in `tests/` show the working pattern; mirror them exactly. Also mirror the exact `store.save_result`/`save_score` signatures from an existing test (they may take `run_id` positionally).

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_cli_analyze_thresholds.py -v`
Expected: FAIL — `--target-precision` unknown option OR missing section text

- [ ] **Step 3: Implement — extend `analyze` in `src/ezpz/cli/main.py`**

Change the signature and append a second table after the existing one:

```python
def analyze(
    run_id: str,
    target_precision: float = typer.Option(
        0.99, help="target precision among auto-accepted fields (threshold recommendation)"
    ),
):
```

Add `recommend_threshold` to the existing `from ezpz.engine.aggregate import …` import line. Then after `rprint(table)` at the end of the existing body:

```python
    # Automation-threshold recommendation (spec: Phase A)
    from ezpz.engine.aggregate import recommend_threshold  # noqa: PLC0415 — keep with siblings if top-level import preferred

    recs = recommend_threshold(scores, results, target_precision=target_precision)
    t2 = Table(title=f"automation threshold — target {target_precision:.0%} precision")
    for col in ("pipeline", "threshold", "automation", "precision", "95% CI", "n"):
        t2.add_column(col, justify="right" if col != "pipeline" else "left")
    for pc in run.pipelines:
        rec = recs.get(pc.config_hash, {"n": 0})
        label = pc.config.get("label") or pc.adapter
        if not rec.get("n"):
            t2.add_row(label, "—", "—", "—", "—", "0 (no confidence emitted)")
        elif rec.get("threshold") is None:
            best = rec.get("best") or {}
            t2.add_row(label, "unreachable",
                       f"{best.get('automation_rate', 0):.0%}",
                       f"best {best.get('precision', 0):.1%}", "—", str(rec["n"]))
        else:
            t2.add_row(label, f"≥{rec['threshold']:.2f}",
                       f"{rec['automation_rate']:.0%}", f"{rec['precision']:.1%}",
                       f"[{rec['ci_low']:.1%}, {rec['ci_high']:.1%}]", str(rec["n"]))
    rprint(t2)
    for pid, rec in recs.items():
        for w in rec.get("warnings", []):
            rprint(f"[yellow]⚠ {w}[/yellow]")
```

Prefer adding `recommend_threshold` to the module-level aggregate import (line ~26) instead of a local import — match the file's existing style.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/pytest tests/test_cli_analyze_thresholds.py tests/test_thresholds.py -v`
Expected: PASS

- [ ] **Step 5: Manual DoD check against the seeded example store, then commit**

Run: `.venv/bin/ezpz analyze 8c5de32af98d --target-precision 0.99` (run from repo root; store `.ezpz/ezpz.sqlite` has this run)
Expected: the new table renders (fake runs emit confidence only when configured — "no confidence emitted" rows are acceptable here; the point is the section renders without crashing).

```bash
git add src/ezpz/cli/main.py tests/test_cli_analyze_thresholds.py
git commit -m "feat(cli): analyze --target-precision — automation-threshold table

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 3: `/api/thresholds` endpoint

**Files:**
- Modify: `src/ezpz/ui/data.py` (append view-model after `analyze`, ~line 528)
- Modify: `src/ezpz/ui/server.py` — `api_route` (add a branch after the `/api/estimate` branch, before the climb GET section)
- Test: `tests/test_ui_thresholds.py` (create)

**Interfaces:**
- Consumes: `threshold_sweep`, `recommend_threshold` (Task 1); `_label` helper in `data.py`.
- Produces: `D.thresholds(store, run_id, target: float = 0.99) -> dict` returning `{"target": float, "pipelines": [{"pipeline": label, "adapter": str, "rec": <recommend dict>, "sweep": [points]}]}`. `GET /api/thresholds?run=…&target=…` → `{"run": run_id, …that dict}`. Task 4's JS relies on these exact keys.

- [ ] **Step 1: Write the failing test** (seed pattern identical to Task 2's `_seed`, reusing this file's own copy):

```python
# tests/test_ui_thresholds.py
"""/api/thresholds view-model + route."""
from __future__ import annotations

from ezpz.core.result import ExtractionResult, FieldValue, ResultStatus
from ezpz.core.run import PipelineConfig, Run, RunStatus
from ezpz.core.score import FieldScore
from ezpz.store.sqlite import SqliteStore
from ezpz.ui import data as D
from ezpz.ui.server import api_route


def _seed(tmp_path):
    store = SqliteStore(str(tmp_path / "db.sqlite"))
    store.init_db()
    pc = PipelineConfig(adapter="fake", config={"label": "conf"})
    pid = pc.config_hash
    store.save_run(Run(run_id="r1", dataset_ref="d@1", task_ref="t@1",
                       pipelines=[pc], scorers=[], status=RunStatus.COMPLETE))
    for i, (conf, passed) in enumerate([(0.9, True), (0.8, True), (0.5, False)]):
        store.save_result(ExtractionResult(
            doc_id=f"d{i}", pipeline_id=pid, status=ResultStatus.OK,
            fields={"a": FieldValue(value="x", confidence=conf)}), run_id="r1")
        store.save_score(FieldScore(doc_id=f"d{i}", pipeline_id=pid, field="a",
                                    scorer="exact", value=1.0 if passed else 0.0,
                                    passed=passed), run_id="r1")
    return store


def test_thresholds_view_model(tmp_path):
    store = _seed(tmp_path)
    out = D.thresholds(store, "r1", target=0.99)
    assert out["target"] == 0.99
    p = out["pipelines"][0]
    assert p["pipeline"] == "conf"
    assert p["rec"]["threshold"] == 0.8
    assert len(p["sweep"]) == 3


def test_thresholds_route(tmp_path):
    store = _seed(tmp_path)
    status, payload = api_route(store, "/api/thresholds", {"run": "r1", "target": "0.99"})
    assert status == 200
    assert payload["run"] == "r1"
    assert payload["pipelines"][0]["rec"]["threshold"] == 0.8


def test_thresholds_route_bad_target(tmp_path):
    store = _seed(tmp_path)
    status, payload = api_route(store, "/api/thresholds", {"run": "r1", "target": "abc"})
    assert status == 400
```

(Adjust `save_result`/`save_score` call shapes to the real signatures as in Task 2.)

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_ui_thresholds.py -v`
Expected: FAIL — `module 'ezpz.ui.data' has no attribute 'thresholds'`

- [ ] **Step 3: Implement.** In `src/ezpz/ui/data.py` (add `recommend_threshold, threshold_sweep` to the module's aggregate imports):

```python
def thresholds(store: SqliteStore, run_id: str, target: float = 0.99) -> dict:
    """Automation-threshold view-model: per pipeline, the recommendation + full sweep curve."""
    run = store.load_run(run_id)
    scores = store.load_scores(run_id)
    results = store.load_results(run_id)
    recs = recommend_threshold(scores, results, target_precision=target)
    sweeps = threshold_sweep(scores, results)
    pipelines = []
    for pc in run.pipelines:
        pid = pc.config_hash
        pipelines.append({
            "pipeline": _label(pc),
            "adapter": pc.adapter,
            "rec": recs.get(pid, {"n": 0}),
            "sweep": sweeps.get(pid, []),
        })
    return {"target": target, "pipelines": pipelines}
```

In `src/ezpz/ui/server.py::api_route`, after the `/api/estimate` branch:

```python
    if path == "/api/thresholds":
        try:
            target = float(query.get("target", "0.99"))
        except ValueError:
            return 400, {"error": "target must be numeric"}
        return 200, {"run": run_id, **D.thresholds(store, run_id, target)}
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/pytest tests/test_ui_thresholds.py tests/test_ui_server.py tests/test_ui_server_http.py -v`
Expected: PASS (existing UI tests stay green)

- [ ] **Step 5: Commit**

```bash
git add src/ezpz/ui/data.py src/ezpz/ui/server.py tests/test_ui_thresholds.py
git commit -m "feat(ui): /api/thresholds — automation-threshold view-model + route

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 4: Analyze-tab "Automation" panel (SPA)

**Files:**
- Modify: `src/ezpz/ui/static/index.html` — `analyzeView()` (~line 615) and the analyze loader (the function that fetches `/api/analyze`; find it with `grep -n "api/analyze" src/ezpz/ui/static/index.html`)

**Interfaces:**
- Consumes: `GET /api/thresholds` (Task 3 keys: `target`, `pipelines[].pipeline`, `.rec{threshold, automation_rate, precision, ci_low, ci_high, n, per_field, warnings, best}`, `.sweep[]`).
- Produces: UI only; no downstream consumers.

- [ ] **Step 1: Load the data.** In the analyze loader, alongside the existing `/api/analyze` fetch, add a `/api/thresholds` fetch (default target from a new state field):

```js
if (data.thrTarget === undefined) data.thrTarget = 0.99;
data.thresholds = await getJSON(`/api/thresholds?run=${state.runId}&target=${data.thrTarget}`);
```

Use the file's existing fetch helper (check what `analyzeView`'s loader uses — `getJSON`/`api()`/similar) and its state idiom; mirror exactly.

- [ ] **Step 2: Render the panel.** Add a `thresholdPanel()` function next to `analyzeView()` and include `${thresholdPanel()}` as a new full-width panel directly after the closing `</div>` of the two-column grid inside `analyzeView()`'s return template:

```js
function thresholdPanel() {
  const t = data.thresholds;
  if (!t) return '';
  const rows = t.pipelines.map(p => {
    const r = p.rec || {};
    if (!r.n) return `<div style="display:flex; gap:10px; padding:9px 0; border-bottom:1px solid var(--line2); font-size:11px;"><div style="flex:1; color:var(--fg2);">${esc(p.pipeline)}</div><div style="color:var(--fg4);">no confidence emitted</div></div>`;
    // sweep curve: automation_rate (x) vs precision (y), recommended point marked
    const pts = p.sweep.map(s => `${(s.automation_rate * 100).toFixed(1)},${(100 - s.precision * 100).toFixed(1)}`).join(' ');
    const mark = r.threshold != null
      ? `<circle cx="${(r.automation_rate * 100).toFixed(1)}" cy="${(100 - r.precision * 100).toFixed(1)}" r="2.5" fill="var(--cor)"/>` : '';
    const verdict = r.threshold != null
      ? `auto-accept <b>≥${r.threshold.toFixed(2)}</b> → ${(r.automation_rate * 100).toFixed(0)}% automation at ${(r.precision * 100).toFixed(1)}% precision [${(r.ci_low * 100).toFixed(1)}, ${(r.ci_high * 100).toFixed(1)}] · n=${r.n}`
      : `target unreachable — best ${(r.best.precision * 100).toFixed(1)}% precision at ${(r.best.automation_rate * 100).toFixed(0)}% automation`;
    const fields = (r.per_field || []).map(f => f.unreliable
      ? `<span style="font-size:9.5px; color:var(--fg4); background:var(--panel2); padding:2px 6px; border-radius:3px; margin-right:5px;">${esc(f.field)} n=${f.n} ⚠</span>`
      : `<span style="font-size:9.5px; color:var(--fg2); background:var(--panel2); padding:2px 6px; border-radius:3px; margin-right:5px;">${esc(f.field)} ≥${f.threshold != null ? f.threshold.toFixed(2) : '—'}</span>`).join('');
    return `<div style="display:flex; gap:14px; align-items:center; padding:11px 0; border-bottom:1px solid var(--line2);">
      <div style="width:130px; font-size:11px; color:var(--fg2);">${esc(p.pipeline)}</div>
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" style="width:120px; height:44px; background:var(--panel2); border-radius:4px;"><polyline points="${pts}" fill="none" stroke="var(--ac)" stroke-width="2" vector-effect="non-scaling-stroke"/>${mark}</svg>
      <div style="flex:1;"><div style="font-size:11px; color:var(--fg);">${verdict}</div><div style="margin-top:5px;">${fields}</div></div>
    </div>`;
  }).join('');
  return `<div style="background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:18px; margin-top:16px;">
    <div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:4px;">
      <span style="font-size:13px; font-weight:600; color:var(--fg);">Automation</span>
      <label style="font-size:10.5px; color:var(--fg3);">target precision
        <input id="thr-target" type="number" min="0.5" max="1" step="0.005" value="${data.thrTarget}"
          style="width:64px; margin-left:6px; background:var(--panel2); color:var(--fg); border:1px solid var(--line); border-radius:4px; padding:2px 5px; font-size:11px;"
          onchange="setThrTarget(this.value)"/>
      </label>
    </div>
    <p style="margin:0 0 12px; font-size:11px; color:var(--fg3);">confidence threshold to auto-accept at — curve: automation rate (x) vs precision (y)</p>
    ${rows || emptyRow('no pipelines')}
  </div>`;
}

async function setThrTarget(v) {
  data.thrTarget = Math.min(1, Math.max(0.5, parseFloat(v) || 0.99));
  data.thresholds = await getJSON(`/api/thresholds?run=${state.runId}&target=${data.thrTarget}`);
  render();
}
```

Adapt the four integration points to the file's actual idioms: the fetch helper name, `render()`/re-render call, `esc()`/`emptyRow()` helpers (all already exist — verify with grep), and global-function wiring for the `onchange` handler (the SPA's existing pattern for inline handlers, e.g. how the budget modal handlers are exposed).

- [ ] **Step 3: Verify in the browser.** Run `.venv/bin/ezpz view --no-browser` and open `http://127.0.0.1:8501` → Analyze tab. The Automation panel renders (with "no confidence emitted" rows for the seeded fake runs — correct behavior). Change the target input; panel refetches without errors in the console. Kill the server.

- [ ] **Step 4: Full suite + commit**

Run: `.venv/bin/pytest -q && .venv/bin/ruff check`

```bash
git add src/ezpz/ui/static/index.html
git commit -m "feat(ui): Analyze tab Automation panel — threshold curve + recommendation

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 5: Phase A docs + PR

**Files:**
- Modify: `README.md` (analyze section), `CLAUDE.md` (Commands: mention `--target-precision`)

**Interfaces:** none.

- [ ] **Step 1:** Add to README's analyze/diagnostics section (match surrounding tone, 3–5 lines): what the recommendation means, that low-n fields are flagged, and the one-liner `ezpz analyze <run> --target-precision 0.99`. Add `· threshold rec: ezpz analyze <run> --target-precision 0.99` to CLAUDE.md's analyze/compare command line.
- [ ] **Step 2:** Phase DoD: `.venv/bin/pytest -q && .venv/bin/ruff check && .venv/bin/mypy src` — all green.
- [ ] **Step 3:** Commit docs; push branch; open PR "feat: automation-threshold recommender (analyze + UI)" against main with a body summarizing Phase A of the spec.

```bash
git add README.md CLAUDE.md
git commit -m "docs: automation-threshold recommender usage

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
git push -u origin feat/threshold-ci-gtbootstrap
gh pr create --title "feat: automation-threshold recommender (analyze + UI)" --body "Phase A of docs/superpowers/specs/2026-07-05-threshold-ci-gtbootstrap-design.md ...

🤖 Generated with [Claude Code](https://claude.com/claude-code)"
```

---

## Phase B — Eval-as-CI (branch `feat/eval-ci-gate` off main after Phase A merges; ships as its own PR)

### Task 6: `store.load_export`

**Files:**
- Modify: `src/ezpz/store/sqlite.py` (module-level function after the `SqliteStore` class, near `export` semantics)
- Test: `tests/test_export_loader.py` (create)

**Interfaces:**
- Consumes: `SqliteStore.export(run_id) -> dict` (exists, sqlite.py:390); `Run`, `ExtractionResult`, `FieldScore` (already imported in sqlite.py — verify, add if missing).
- Produces: `load_export(path: str) -> dict` returning `{"run": Run, "results": list[ExtractionResult], "scores": list[FieldScore]}`. Tasks 7–9 rely on this exact shape.

- [ ] **Step 1: Failing test**

```python
# tests/test_export_loader.py
"""load_export: inverse of SqliteStore.export, via a JSON file."""
from __future__ import annotations

import json

import pytest

from ezpz.core.result import ExtractionResult, FieldValue, ResultStatus
from ezpz.core.run import PipelineConfig, Run, RunStatus
from ezpz.core.score import FieldScore
from ezpz.store.sqlite import SqliteStore, load_export


def test_round_trip(tmp_path):
    store = SqliteStore(str(tmp_path / "db.sqlite"))
    store.init_db()
    pc = PipelineConfig(adapter="fake", config={"label": "x"})
    store.save_run(Run(run_id="r1", dataset_ref="d@1", task_ref="t@1",
                       pipelines=[pc], scorers=[], status=RunStatus.COMPLETE))
    store.save_result(ExtractionResult(doc_id="d1", pipeline_id=pc.config_hash,
                                       status=ResultStatus.OK,
                                       fields={"a": FieldValue(value="v")}), run_id="r1")
    store.save_score(FieldScore(doc_id="d1", pipeline_id=pc.config_hash, field="a",
                                scorer="exact", value=1.0, passed=True), run_id="r1")
    out = tmp_path / "baseline.json"
    out.write_text(json.dumps(store.export("r1")))
    loaded = load_export(str(out))
    assert loaded["run"].run_id == "r1"
    assert loaded["results"][0].fields["a"].value == "v"
    assert loaded["scores"][0].passed is True


def test_rejects_non_export_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"foo": 1}))
    with pytest.raises(ValueError, match="not an ezpz export"):
        load_export(str(bad))
```

(Adjust `save_result`/`save_score` signatures to reality as in Task 2.)

- [ ] **Step 2:** Run: `.venv/bin/pytest tests/test_export_loader.py -v` — expect ImportError.

- [ ] **Step 3: Implement** in `src/ezpz/store/sqlite.py`:

```python
def load_export(path: str) -> dict:
    """Inverse of SqliteStore.export: reconstruct canonical objects from an export JSON file.
    Raises ValueError for files that are not ezpz exports (missing top-level keys)."""
    data = json.loads(Path(path).read_text())
    missing = {"run", "results", "scores"} - set(data)
    if missing:
        raise ValueError(f"not an ezpz export file (missing {sorted(missing)}): {path}")
    return {
        "run": Run.model_validate(data["run"]),
        "results": [ExtractionResult.model_validate(r) for r in data["results"]],
        "scores": [FieldScore.model_validate(s) for s in data["scores"]],
    }
```

(Add any missing imports: `from pathlib import Path`, `Run`, `FieldScore` — check the file head first.)

- [ ] **Step 4:** Run: `.venv/bin/pytest tests/test_export_loader.py -v` — PASS. Then full suite.
- [ ] **Step 5: Commit** — `git add src/ezpz/store/sqlite.py tests/test_export_loader.py && git commit -m "feat(store): load_export — reconstruct canonical run/results/scores from export JSON` + co-author line.

---

### Task 7: `engine/gate.py` — pure verdict logic

**Files:**
- Create: `src/ezpz/engine/gate.py`
- Test: `tests/test_gate_verdict.py` (create)

**Interfaces:**
- Consumes: `paired_compare` (`ezpz.engine.aggregate`), `FieldScore`.
- Produces: `gate_verdict(current_summary: dict, current_scores: list[FieldScore], baseline_scores: list[FieldScore], fail_under: float | None, max_regression: float | None) -> dict` with keys `{"pass": bool, "mode": "gate"|"report-only", "failures": list[str], "pipelines": {pid: {...}}}`. Pipelines are matched across runs **by pipeline_id (config_hash)** — config determines identity (invariant #4). Task 8 and 9 rely on these keys.

- [ ] **Step 1: Failing tests**

```python
# tests/test_gate_verdict.py
"""gate_verdict: absolute floor + noise-aware regression gate."""
from __future__ import annotations

from ezpz.core.score import FieldScore
from ezpz.engine.gate import gate_verdict


def _scores(pid: str, passes: list[bool]) -> list[FieldScore]:
    return [FieldScore(doc_id=f"d{i}", pipeline_id=pid, field="a", scorer="exact",
                       value=1.0 if p else 0.0, passed=p) for i, p in enumerate(passes)]


def test_report_only_when_no_baseline():
    v = gate_verdict({"p1": {"accuracy": 0.9}}, _scores("p1", [True] * 9 + [False]),
                     [], fail_under=None, max_regression=None)
    assert v["mode"] == "report-only" and v["pass"] is True


def test_floor_failure():
    v = gate_verdict({"p1": {"accuracy": 0.5}}, _scores("p1", [True, False]),
                     [], fail_under=0.8, max_regression=None)
    assert v["pass"] is False
    assert any("below" in f for f in v["failures"])


def test_regression_within_noise_passes():
    cur = _scores("p1", [True, False])          # tiny n -> CI straddles 0
    base = _scores("p1", [True, True])
    v = gate_verdict({"p1": {"accuracy": 0.5}}, cur, base,
                     fail_under=None, max_regression=0.05)
    assert v["pass"] is True
    assert v["pipelines"]["p1"]["within_noise"] is True


def test_real_regression_fails():
    cur = _scores("p1", [False] * 40)
    base = _scores("p1", [True] * 40)
    v = gate_verdict({"p1": {"accuracy": 0.0}}, cur, base,
                     fail_under=None, max_regression=0.05)
    assert v["pass"] is False
    assert v["pipelines"]["p1"]["regression_failed"] is True


def test_new_pipeline_without_baseline_counterpart_is_report_only():
    cur = _scores("p2", [True])
    base = _scores("p1", [True])
    v = gate_verdict({"p2": {"accuracy": 1.0}}, cur, base,
                     fail_under=None, max_regression=0.05)
    assert v["pass"] is True
    assert v["pipelines"]["p2"]["no_baseline"] is True
```

- [ ] **Step 2:** Run: `.venv/bin/pytest tests/test_gate_verdict.py -v` — ImportError.

- [ ] **Step 3: Implement `src/ezpz/engine/gate.py`:**

```python
"""CI gate verdict: absolute accuracy floor + noise-aware regression vs a baseline export.

Pure over canonical FieldScores (invariant #2) — the caller decides where scores come from
(live run vs `store.load_export`). Pipelines match across runs by pipeline_id: config_hash IS
the pipeline's identity (invariant #4), so the same experiment config yields comparable ids.
"""
from __future__ import annotations

from collections import defaultdict

from ezpz.core.score import FieldScore
from ezpz.engine.aggregate import paired_compare


def gate_verdict(
    current_summary: dict,
    current_scores: list[FieldScore],
    baseline_scores: list[FieldScore],
    fail_under: "float | None",
    max_regression: "float | None",
) -> dict:
    by_cur: dict[str, list[FieldScore]] = defaultdict(list)
    for s in current_scores:
        by_cur[s.pipeline_id].append(s)
    by_base: dict[str, list[FieldScore]] = defaultdict(list)
    for s in baseline_scores:
        by_base[s.pipeline_id].append(s)

    failures: list[str] = []
    pipelines: dict[str, dict] = {}
    for pid, cur in sorted(by_cur.items()):
        acc = current_summary.get(pid, {}).get("accuracy", 0.0)
        entry: dict = {"accuracy": acc}
        if fail_under is not None and acc < fail_under:
            entry["floor_failed"] = True
            failures.append(f"{pid}: accuracy {acc:.1%} below floor {fail_under:.1%}")
        base = by_base.get(pid)
        if base:
            cmp = paired_compare(cur, base)
            entry.update(delta=cmp["mean_delta"], within_noise=cmp["within_noise"],
                         n_shared=cmp["n"], ci_low=cmp["ci_low"], ci_high=cmp["ci_high"])
            if (
                max_regression is not None
                and cmp["mean_delta"] < -max_regression
                and not cmp["within_noise"]
            ):
                entry["regression_failed"] = True
                failures.append(
                    f"{pid}: regressed {cmp['mean_delta']:+.1%} vs baseline "
                    f"(limit -{max_regression:.1%}, outside noise)"
                )
        else:
            entry["no_baseline"] = True
        pipelines[pid] = entry

    return {
        "pass": not failures,
        "mode": "gate" if baseline_scores else "report-only",
        "failures": failures,
        "pipelines": pipelines,
    }
```

- [ ] **Step 4:** Run: `.venv/bin/pytest tests/test_gate_verdict.py -v` — PASS.
- [ ] **Step 5: Commit** — `git add src/ezpz/engine/gate.py tests/test_gate_verdict.py && git commit -m "feat(engine): gate_verdict — floor + noise-aware regression gate"` + co-author line.

---

### Task 8: Markdown report formatter

**Files:**
- Create: `src/ezpz/cli/gate_md.py`
- Test: `tests/test_gate_md.py` (create)

**Interfaces:**
- Consumes: verdict dict shape from Task 7.
- Produces: `format_gate_report(verdict: dict, labels: dict[str, str], run_id: str, baseline_run_id: "str | None", cost_usd: float) -> str` — GitHub-flavored markdown. Task 9 writes it to `--md-out`; the action posts it as the PR comment body.

- [ ] **Step 1: Failing test**

```python
# tests/test_gate_md.py
from ezpz.cli.gate_md import format_gate_report


def test_report_contains_verdict_table_and_failures():
    verdict = {
        "pass": False, "mode": "gate",
        "failures": ["p1: regressed -8.0% vs baseline (limit -5.0%, outside noise)"],
        "pipelines": {"p1": {"accuracy": 0.82, "delta": -0.08, "within_noise": False,
                             "n_shared": 120, "ci_low": -0.12, "ci_high": -0.04,
                             "regression_failed": True}},
    }
    md = format_gate_report(verdict, {"p1": "gemini-flash"}, "abc123", "base789", 0.42)
    assert "❌" in md and "gemini-flash" in md
    assert "| pipeline |" in md            # table header
    assert "-8.0%" in md or "-8.0" in md
    assert "$0.42" in md


def test_report_only_mode_notes_missing_baseline():
    verdict = {"pass": True, "mode": "report-only", "failures": [],
               "pipelines": {"p1": {"accuracy": 1.0, "no_baseline": True}}}
    md = format_gate_report(verdict, {"p1": "x"}, "abc123", None, 0.0)
    assert "report-only" in md and "✅" in md
```

- [ ] **Step 2:** Run: `.venv/bin/pytest tests/test_gate_md.py -v` — ImportError.

- [ ] **Step 3: Implement `src/ezpz/cli/gate_md.py`:**

```python
"""Markdown gate report — shared by `ezpz gate --md-out` and the GitHub Action's PR comment."""
from __future__ import annotations


def _row(label: str, e: dict) -> str:
    acc = f"{e.get('accuracy', 0.0):.1%}"
    if e.get("no_baseline"):
        delta, verdict = "— (new)", "report-only"
    elif "delta" in e:
        delta = f"{e['delta']:+.1%} [{e['ci_low']:+.1%}, {e['ci_high']:+.1%}]"
        if e.get("regression_failed"):
            verdict = "❌ regression"
        elif e.get("within_noise"):
            verdict = "≈ within noise"
        else:
            verdict = "✅"
    else:
        delta, verdict = "—", "—"
    if e.get("floor_failed"):
        verdict = "❌ below floor" if verdict in ("✅", "—") else verdict + " · below floor"
    return f"| {label} | {acc} | {delta} | {verdict} |"


def format_gate_report(
    verdict: dict,
    labels: dict[str, str],
    run_id: str,
    baseline_run_id: "str | None",
    cost_usd: float,
) -> str:
    head = "✅ eval gate passed" if verdict["pass"] else "❌ eval gate failed"
    lines = [f"### {head}", ""]
    if verdict["mode"] == "report-only":
        lines += ["_report-only: no baseline file found — commit one with "
                  "`ezpz baseline promote <run_id>` to enable gating._", ""]
    lines += ["| pipeline | accuracy | Δ vs baseline | verdict |",
              "| --- | --- | --- | --- |"]
    for pid, e in verdict["pipelines"].items():
        lines.append(_row(labels.get(pid, pid[:8]), e))
    lines += ["", f"run `{run_id}`"
              + (f" vs baseline `{baseline_run_id}`" if baseline_run_id else "")
              + f" · cost ${cost_usd:.2f}"]
    if verdict["failures"]:
        lines += ["", "**failures:**"] + [f"- {f}" for f in verdict["failures"]]
    return "\n".join(lines) + "\n"
```

- [ ] **Step 4:** Run: `.venv/bin/pytest tests/test_gate_md.py -v` — PASS.
- [ ] **Step 5: Commit** with message `feat(cli): markdown gate-report formatter` + co-author line.

---

### Task 9: `_execute_experiment` refactor + `ezpz baseline promote` + `ezpz gate`

**Files:**
- Modify: `src/ezpz/cli/main.py` — extract shared execution from `run` (lines ~309–411); add `baseline` sub-app and `gate` command
- Test: `tests/test_cli_gate.py` (create)

**Interfaces:**
- Consumes: `load_export` (Task 6), `gate_verdict` (Task 7), `format_gate_report` (Task 8), existing `ExperimentConfig`/`Executor`/`estimate_cost`/`pipeline_summary`.
- Produces:
  - `_BudgetExceeded(Exception)` with `.estimate_usd`, `.budget_usd` attributes.
  - `_execute_experiment(experiment: str, budget_usd: "float | None", sample: "int | None", force_refresh: bool, quiet: bool) -> tuple` returning `(run_obj, scores, results, summary, store)`; raises `_BudgetExceeded` instead of printing+exiting. Task 13 (`bootstrap`) reuses this.
  - CLI: `ezpz baseline promote <run_id> --out <path>`; `ezpz gate <experiment> --baseline <path> --budget-usd --fail-under --max-regression --md-out --json` honoring the exit-code contract (0/2/3).

- [ ] **Step 1: Failing tests** (fake adapter end-to-end — no network):

```python
# tests/test_cli_gate.py
"""ezpz gate end-to-end with the fake adapter: report-only, pass, floor-fail, budget refusal."""
from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from ezpz.cli.main import app

runner = CliRunner()
REPO = Path(__file__).resolve().parents[1]
SMOKE = str(REPO / "examples" / "experiments" / "fake_smoke.yaml")


def _gate(*args, cwd_env):
    return runner.invoke(app, ["gate", SMOKE, *args], env=cwd_env)


def test_report_only_without_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)                      # store lands in repo .ezpz? NO — isolate:
    monkeypatch.setenv("EZPZ_DB", str(tmp_path / "db.sqlite"))
    result = runner.invoke(app, ["gate", SMOKE, "--json",
                                 "--baseline", str(tmp_path / "missing.json")])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output.strip().splitlines()[-1])
    assert payload["mode"] == "report-only"


def test_gate_pass_and_fail_against_promoted_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("EZPZ_DB", str(tmp_path / "db.sqlite"))
    first = runner.invoke(app, ["gate", SMOKE, "--json",
                                "--baseline", str(tmp_path / "missing.json")])
    run_id = json.loads(first.output.strip().splitlines()[-1])["run_id"]
    base = tmp_path / "baseline.json"
    promoted = runner.invoke(app, ["baseline", "promote", run_id, "--out", str(base)])
    assert promoted.exit_code == 0, promoted.output
    # identical re-run vs its own baseline: delta 0 -> pass
    second = runner.invoke(app, ["gate", SMOKE, "--json", "--baseline", str(base),
                                 "--max-regression", "0.05"])
    assert second.exit_code == 0, second.output
    # absolute floor above any real accuracy -> exit 2
    third = runner.invoke(app, ["gate", SMOKE, "--json", "--baseline", str(base),
                                 "--fail-under", "1.01"])
    assert third.exit_code == 2


def test_budget_refusal_exits_3(tmp_path, monkeypatch):
    # Force a nonzero estimate by refusing at budget 0 with force_refresh (cache bypassed).
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("EZPZ_DB", str(tmp_path / "db.sqlite"))
    result = runner.invoke(app, ["gate", SMOKE, "--json", "--budget-usd", "-1",
                                 "--baseline", str(tmp_path / "missing.json")])
    assert result.exit_code == 3
    payload = json.loads(result.output.strip().splitlines()[-1])
    assert payload["no_verdict"] == "budget"
```

IMPORTANT pre-step: verify how the store path is chosen (`grep -n "_store_and_cache\|EZPZ_DB\|EZPZ_HOME" src/ezpz/cli/main.py src/ezpz/store/sqlite.py`) and adapt the isolation env var in these tests to the real mechanism (there is one — `ezpz view` docs mention `$EZPZ_DB`). The fake_smoke estimate is $0, so `--budget-usd -1` triggers refusal deterministically; if estimate handling clamps negatives, use a monkeypatched `estimate_cost` instead.

- [ ] **Step 2:** Run: `.venv/bin/pytest tests/test_cli_gate.py -v` — FAIL (no `gate` command).

- [ ] **Step 3: Refactor + implement in `src/ezpz/cli/main.py`.**

(a) Extract from `run` (everything from `exp = ExperimentConfig.load_yaml(...)` through `summary = pipeline_summary(...)`) into:

```python
class _BudgetExceeded(Exception):
    def __init__(self, estimate_usd: float, budget_usd: float):
        self.estimate_usd, self.budget_usd = estimate_usd, budget_usd
        super().__init__(f"estimate ${estimate_usd:.4f} exceeds budget ${budget_usd:.2f}")


def _execute_experiment(
    experiment: str,
    budget_usd: "float | None",
    sample: "int | None",
    force_refresh: bool,
    quiet: bool,
):
    """Load config, estimate, refuse over budget (raise _BudgetExceeded), execute, summarize.
    Shared by `run`, `gate`, and `bootstrap`. Returns (run_obj, scores, results, summary, store)."""
    ...  # body = the moved lines, verbatim, with two changes:
    # 1. `if not json_out:` estimate print becomes `if not quiet:`
    # 2. the budget-refusal `rprint(...); raise typer.Exit(1)` becomes
    #    `raise _BudgetExceeded(est["estimate_usd"], options.budget_usd)`
```

`run` then becomes: call `_execute_experiment(..., quiet=json_out)`, catch `_BudgetExceeded` → print the existing red message → `raise typer.Exit(1)` (behavior unchanged), then the existing printing/gating tail. Move code, don't rewrite it — the executor invocation, Run construction, and options merging stay byte-identical.

(b) Baseline sub-app:

```python
baseline_app = typer.Typer(help="manage committed baseline exports for CI gating")
app.add_typer(baseline_app, name="baseline")


@baseline_app.command()
def promote(run_id: str, out: str = typer.Option("evals/baseline.json", help="baseline file path")):
    """Export a run as the committed CI baseline (deliberate, reviewable update)."""
    store, _ = _store_and_cache()
    payload = store.export(run_id)
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n")
    rprint(f"[green]baseline written[/green] {out} (run {run_id})")
```

(c) Gate command:

```python
@app.command()
def gate(
    experiment: str,
    baseline: str = typer.Option("evals/baseline.json", help="committed baseline export"),
    budget_usd: float = typer.Option(None, help="hard cap; refuse (exit 3) if estimate exceeds"),
    fail_under: float = typer.Option(None, help="exit 2 if any pipeline accuracy < this"),
    max_regression: float = typer.Option(
        None, help="exit 2 if accuracy drops more than this vs baseline (outside noise)"
    ),
    md_out: str = typer.Option(None, help="write the markdown report here"),
    json_out: bool = typer.Option(False, "--json", help="JSON verdict to stdout"),
    sample: int = typer.Option(None, help="run on N docs"),
):
    """Run an experiment and gate on regression vs a committed baseline (CI entry point).
    Exit codes: 0 pass/report-only · 2 gate failed · 3 no verdict (budget refusal)."""
    from ezpz.cli.gate_md import format_gate_report
    from ezpz.engine.gate import gate_verdict
    from ezpz.store.sqlite import load_export

    try:
        run_obj, scores, results, summary, store = _execute_experiment(
            experiment, budget_usd, sample, force_refresh=False, quiet=True
        )
    except _BudgetExceeded as e:
        payload = {"no_verdict": "budget", "estimate_usd": e.estimate_usd,
                   "budget_usd": e.budget_usd}
        print(json.dumps(payload)) if json_out else rprint(f"[red]{e}[/red]")
        raise typer.Exit(3)

    baseline_scores: list = []
    baseline_run_id = None
    if Path(baseline).exists():
        loaded = load_export(baseline)
        baseline_scores = loaded["scores"]
        baseline_run_id = loaded["run"].run_id
    verdict = gate_verdict(summary, scores, baseline_scores, fail_under, max_regression)

    labels = {pc.config_hash: (pc.config.get("label") or pc.adapter) for pc in run_obj.pipelines}
    cost = sum(s.get("cost_usd", 0.0) for s in summary.values())
    report = format_gate_report(verdict, labels, run_obj.run_id, baseline_run_id, cost)
    if md_out:
        Path(md_out).write_text(report)
    if json_out:
        print(json.dumps({"run_id": run_obj.run_id, "baseline_run_id": baseline_run_id,
                          **verdict}))
    else:
        rprint(report)
    if not verdict["pass"]:
        raise typer.Exit(2)
```

- [ ] **Step 4:** Run: `.venv/bin/pytest tests/test_cli_gate.py -v` then the FULL suite (`.venv/bin/pytest -q`) — the refactor must leave every existing `run` test green.
- [ ] **Step 5: Commit** — `feat(cli): ezpz gate + ezpz baseline promote — CI regression gate over committed baseline` + co-author line.

---

### Task 10: Composite GitHub Action

**Files:**
- Create: `action/action.yml`
- Create: `.github/workflows/action-selftest.yml`

**Interfaces:**
- Consumes: `ezpz gate` CLI contract (Task 9) — flags, exit codes, `--md-out`, `--json` stdout shape.
- Produces: `uses: jonmoubayed/ezpz-evals/action@<ref>`; outputs `verdict` ("pass"/"fail"/"no-verdict") and `report-path`.

- [ ] **Step 1: Write `action/action.yml`:**

```yaml
name: "ezpz eval gate"
description: "Run an ezpz experiment on this PR and gate on regression vs a committed baseline"
inputs:
  experiment:
    description: "path to the experiment YAML"
    required: true
  budget-usd:
    description: "hard spend cap for the run (refuses over budget)"
    required: true
  baseline:
    description: "committed baseline export path"
    default: "evals/baseline.json"
  fail-under:
    description: "absolute accuracy floor (0..1)"
    default: ""
  max-regression:
    description: "max accuracy drop vs baseline, outside noise (0..1)"
    default: ""
  extras:
    description: "comma-separated ezpz extras to install (e.g. anthropic,gemini)"
    default: ""
  comment:
    description: "post/refresh a sticky PR comment with the report"
    default: "true"
  github-token:
    description: "token used to post the PR comment"
    default: ${{ github.token }}
  python-version:
    default: "3.12"
outputs:
  verdict:
    description: "pass | fail | no-verdict"
    value: ${{ steps.gate.outputs.verdict }}
  report-path:
    description: "path to the markdown report"
    value: ${{ steps.gate.outputs.report }}
runs:
  using: composite
  steps:
    - uses: actions/setup-python@v5
      with:
        python-version: ${{ inputs.python-version }}
        cache: pip
    - name: Install ezpz-evals (pinned to this action's ref)
      shell: bash
      run: |
        EXTRAS="${{ inputs.extras }}"
        SPEC="ezpz-evals${EXTRAS:+[$EXTRAS]} @ git+https://github.com/${GITHUB_ACTION_REPOSITORY:-jonmoubayed/ezpz-evals}@${GITHUB_ACTION_REF:-main}"
        pip install "$SPEC"
    - name: Run gate
      id: gate
      shell: bash
      run: |
        REPORT="$RUNNER_TEMP/ezpz-gate.md"
        ARGS=(gate "${{ inputs.experiment }}" --baseline "${{ inputs.baseline }}"
              --budget-usd "${{ inputs.budget-usd }}" --md-out "$REPORT" --json)
        [ -n "${{ inputs.fail-under }}" ] && ARGS+=(--fail-under "${{ inputs.fail-under }}")
        [ -n "${{ inputs.max-regression }}" ] && ARGS+=(--max-regression "${{ inputs.max-regression }}")
        set +e
        ezpz "${ARGS[@]}" > "$RUNNER_TEMP/ezpz-verdict.json"
        CODE=$?
        set -e
        cat "$RUNNER_TEMP/ezpz-verdict.json"
        echo "report=$REPORT" >> "$GITHUB_OUTPUT"
        case "$CODE" in
          0) echo "verdict=pass" >> "$GITHUB_OUTPUT" ;;
          2) echo "verdict=fail" >> "$GITHUB_OUTPUT" ;;
          *) echo "verdict=no-verdict" >> "$GITHUB_OUTPUT" ;;
        esac
        echo "code=$CODE" >> "$GITHUB_OUTPUT"
    - name: Sticky PR comment
      if: inputs.comment == 'true' && github.event_name == 'pull_request'
      shell: bash
      env:
        GH_TOKEN: ${{ inputs.github-token }}
      run: |
        # Best-effort: a comment failure must never flip the gate verdict.
        set +e
        MARKER="<!-- ezpz-gate:${{ inputs.experiment }} -->"
        PR=${{ github.event.pull_request.number }}
        BODY="$(printf '%s\n' "$MARKER"; cat "${{ steps.gate.outputs.report }}")"
        EXISTING=$(gh api "repos/$GITHUB_REPOSITORY/issues/$PR/comments" --paginate \
          --jq ".[] | select(.body | startswith(\"$MARKER\")) | .id" | head -1)
        if [ -n "$EXISTING" ]; then
          gh api -X PATCH "repos/$GITHUB_REPOSITORY/issues/comments/$EXISTING" -f body="$BODY"
        else
          gh api "repos/$GITHUB_REPOSITORY/issues/$PR/comments" -f body="$BODY"
        fi
        exit 0
    - name: Enforce gate
      shell: bash
      run: exit "${{ steps.gate.outputs.code }}"
```

- [ ] **Step 2: Write the self-test workflow `.github/workflows/action-selftest.yml`** — exercises report-only, promote, and gate modes with the $0 fake experiment:

```yaml
name: action-selftest
on:
  pull_request:
  workflow_dispatch:
jobs:
  selftest:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Gate (report-only — no baseline committed)
        id: first
        uses: ./action
        with:
          experiment: examples/experiments/fake_smoke.yaml
          budget-usd: "0.01"
          comment: "false"
      - name: Assert report-only pass
        run: |
          test "${{ steps.first.outputs.verdict }}" = "pass"
          grep -q "report-only" "${{ steps.first.outputs.report-path }}"
      - name: Promote baseline from the first run
        run: |
          RUN_ID=$(python -c "import json,glob;print(json.load(open(sorted(glob.glob('$RUNNER_TEMP/ezpz-verdict.json'))[0]))['run_id'])" \
            2>/dev/null || ezpz baseline promote --help >/dev/null; \
            ezpz baseline promote "$(sqlite3 .ezpz/ezpz.sqlite 'SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1;')" --out /tmp/baseline.json)
      - name: Gate vs own baseline (delta 0 -> pass)
        id: second
        uses: ./action
        with:
          experiment: examples/experiments/fake_smoke.yaml
          budget-usd: "0.01"
          baseline: /tmp/baseline.json
          max-regression: "0.05"
          comment: "false"
      - name: Assert gate mode pass
        run: |
          test "${{ steps.second.outputs.verdict }}" = "pass"
          grep -qv "report-only" "${{ steps.second.outputs.report-path }}"
```

NOTE on the promote step: the first action invocation installs ezpz from THIS PR's ref, so `ezpz` is on PATH for later plain `run:` steps, and the store is `.ezpz/ezpz.sqlite` in the workspace. Simplify the run-id extraction to the sqlite3 one-liner shown (runners have sqlite3); delete the python fallback if unused. `$RUNNER_TEMP` is per-job, shared across steps — but composite-step temp files are simplest to re-derive from the store.

- [ ] **Step 3: Validate YAML locally:** `python -c "import yaml; yaml.safe_load(open('action/action.yml')); yaml.safe_load(open('.github/workflows/action-selftest.yml'))"` (pyyaml is available via dev deps; if not, `pip install pyyaml` in the venv). Expected: no exception.
- [ ] **Step 4: Commit + push; verify the selftest workflow goes green on the PR** (this is the phase DoD).

```bash
git add action/action.yml .github/workflows/action-selftest.yml
git commit -m "feat(ci): composite eval-gate action + self-test workflow

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 11: Phase B docs + PR

**Files:**
- Modify: `README.md` (new "CI gate" section), `CLAUDE.md` (Commands)
- Create: `docs/ci-recipes.md`

**Interfaces:** none.

- [ ] **Step 1:** README section: consuming-repo workflow snippet (`uses: jonmoubayed/ezpz-evals/action@v1` with secrets env), exit-code table, fork-PR secrets limitation, baseline-promote flow. `docs/ci-recipes.md`: the baseline-refresh recipe — a main-branch workflow that runs the experiment, `ezpz baseline promote`, and opens a baseline-bump PR via `peter-evans/create-pull-request` or plain `gh pr create` (show the full YAML). CLAUDE.md Commands: add `ezpz gate <exp> --baseline evals/baseline.json` one-liner.
- [ ] **Step 2:** Phase DoD: `.venv/bin/pytest -q && .venv/bin/ruff check && .venv/bin/mypy src`; selftest workflow green.
- [ ] **Step 3:** Commit docs; open PR "feat: eval-as-CI — ezpz gate + GitHub Action".

---

## Phase C — GT bootstrapping (branch `feat/gt-bootstrap` off main after Phase B merges)

### Task 12: `unlabeled_consensus` + `unlabeled_disagreement` triage signals

**Files:**
- Modify: `src/ezpz/climb/triage.py` — new weights, new signal, wire into `triage_queue`, add `min_agree` param
- Test: `tests/test_triage_unlabeled.py` (create)

**Interfaces:**
- Consumes: existing triage helpers `_gt_state`, `_item_id`, `_display`, `_jsonable`, `_KIND_WEIGHTS`; `UNPARSEABLE`.
- Produces:
  - Weights: `WEIGHT_UNLABELED_CONSENSUS = 2.2`, `WEIGHT_UNLABELED_DISAGREEMENT = 0.8` (consensus ranks between hallucination 2.5 and near_miss 2.0 — silver labels are high-value; disagreement is informational).
  - `_signal_unlabeled_consensus(run_id, task, doc_ids, gt_cache, pipeline_ids, norm_pred, conf_idx, min_agree=2) -> list[dict]`.
  - `triage_queue(store, run_id, limit=50, min_agree=2)` — new keyword, default preserves current behavior.
  - Item shape: kind `unlabeled_consensus` with `suggested.fix_type == "gt_correction"` and `suggested.patch == {"current": {"state": "not_labeled"}, "proposed": {...}}`; kind `unlabeled_disagreement` with `suggested: None` and `informational: True`. **Rank = n_agree × weight** (NOT `_cell_score_count` — unlabeled cells have no FieldScores, that count is always 0). Tasks 13/16/17 rely on these shapes.

- [ ] **Step 1: Failing tests** (mirror `tests/test_climb_triage.py` helpers — copy `_store`, `_task`, `_pc`, `_result` into this file):

```python
# tests/test_triage_unlabeled.py
"""unlabeled_consensus / unlabeled_disagreement: silver-label signals over not-labeled cells."""
from __future__ import annotations

from ezpz.core.result import ErrorInfo, ExtractionResult, FieldValue, ResultStatus
from ezpz.core.run import PipelineConfig, Run, RunStatus
from ezpz.core.task import FieldSpec, Task
from ezpz.core.values import ValueType
from ezpz.climb.triage import triage_queue
from ezpz.store.sqlite import SqliteStore

# Copy the tiny helpers from tests/test_climb_triage.py: _store/_task/_pc/_result/_error_result.
# Then one composite seeder (mirror an existing test in that file verbatim for the exact
# save_* signatures — the shape is):
#
# def _seed_run(store, task, pcs, results, gt_by_doc):
#     store.save_task(task)                                  # triage loads task via run.task_ref
#     store.save_run(Run(run_id="r1", dataset_ref="d@1", task_ref=f"{task.name}@{task.version}",
#                        pipelines=pcs, scorers=[], status=RunStatus.COMPLETE))
#     for r in results:
#         store.save_result(r, run_id="r1")
#     for doc_id, fields in gt_by_doc.items():               # omit a doc -> it stays unlabeled
#         store.save_ground_truth("r1", doc_id, fields)


def test_consensus_on_unlabeled_field_proposes_present_value(tmp_path):
    # 3 pipelines; doc "d1" has NO ground truth row; two agree on "INV-9", one says "WRONG"
    ...  # seed: results for p1/p2 -> {"num": "INV-9"}, p3 -> {"num": "WRONG"}; no GT saved for d1
    items = [i for i in triage_queue(store, "r1") if i["kind"] == "unlabeled_consensus"]
    assert len(items) == 1
    it = items[0]
    assert it["suggested"]["fix_type"] == "gt_correction"
    assert it["suggested"]["patch"]["current"] == {"state": "not_labeled"}
    assert it["suggested"]["patch"]["proposed"] == {"state": "present", "value": "INV-9"}
    assert it["rank"] == 2 * 2.2                 # n_agree * WEIGHT_UNLABELED_CONSENSUS
    assert sorted(it["affected"]["pipeline_ids"]) == sorted([pid1, pid2])


def test_null_consensus_proposes_absent(tmp_path):
    ...  # p1/p2 both emit {"num": None} as a real prediction; expect proposed {"state": "absent"}


def test_split_yields_disagreement_item(tmp_path):
    ...  # p1 -> "A", p2 -> "B": no consensus; expect kind unlabeled_disagreement,
    #     suggested None, informational True


def test_errored_pipelines_cannot_vote(tmp_path):
    ...  # p1 ok -> "A"; p2 + p3 ERROR results (no fields): only 1 real vote -> NO item at all


def test_min_agree_raises_floor(tmp_path):
    ...  # two agreeing pipelines, min_agree=3 -> no consensus item
    items = [i for i in triage_queue(store, "r1", min_agree=3)
             if i["kind"] == "unlabeled_consensus"]
    assert items == []


def test_labeled_fields_are_untouched(tmp_path):
    ...  # GT saved for the field -> neither new kind fires (consensus_vs_gt territory)
```

Write the `...` bodies fully by mirroring one existing test in `tests/test_climb_triage.py` end-to-end (same store-seeding calls, same Run/document saving); the assertions above are the contract.

- [ ] **Step 2:** Run: `.venv/bin/pytest tests/test_triage_unlabeled.py -v` — FAIL (kind never produced).

- [ ] **Step 3: Implement in `src/ezpz/climb/triage.py`.**

(a) Weights (after `WEIGHT_NORMALIZER_SUSPECT`):

```python
WEIGHT_UNLABELED_CONSENSUS = 2.2
WEIGHT_UNLABELED_DISAGREEMENT = 0.8
```
and add both to `_KIND_WEIGHTS`.

(b) Signal (place after `_signal_consensus_vs_gt`):

```python
def _signal_unlabeled_consensus(
    run_id: str,
    task: Task,
    doc_ids: list[str],
    gt_cache: dict,
    pipeline_ids: list[str],
    norm_pred: dict,
    conf_idx: dict,
    min_agree: int = 2,
) -> list[dict]:
    """Not-labeled field where >=min_agree pipelines agree, outnumbering dissenters: propose the
    consensus as silver-label GT (null consensus -> absent). Splits surface as informational
    unlabeled_disagreement items. Errored pipelines have no norm_pred entry so they cannot vote
    (mirrors _signal_consensus_vs_gt's guard); UNPARSEABLE predictions are excluded too."""
    items: list[dict] = []
    for doc_id in doc_ids:
        for field in task.fields:
            state, _ = _gt_state(gt_cache.get(doc_id), field.name)
            if state != "not_labeled":
                continue
            preds: dict[str, Any] = {
                pid: norm_pred[(doc_id, pid, field.name)]
                for pid in pipeline_ids
                if (doc_id, pid, field.name) in norm_pred
                and norm_pred[(doc_id, pid, field.name)] is not UNPARSEABLE
            }
            if len(preds) < 2:
                continue
            by_repr: dict[str, list[str]] = defaultdict(list)
            for pid, pred in preds.items():
                by_repr[repr(pred)].append(pid)
            best_pids = max(by_repr.values(), key=len)
            n_agree, n_total = len(best_pids), len(preds)

            def _evidence() -> list[dict]:
                return [
                    {
                        "pipeline_id": pid,
                        "predicted": _display(preds[pid]),
                        "gt_state": "not_labeled",
                        "confidence": conf_idx.get((doc_id, pid, field.name)),
                    }
                    for pid in pipeline_ids if pid in preds
                ]

            if n_agree < min_agree or n_agree < n_total - n_agree:
                if len(by_repr) > 1:  # a real split, not just too-few voters
                    items.append({
                        "id": _item_id(run_id, "unlabeled_disagreement", doc_id,
                                       field.name, sorted(preds)),
                        "kind": "unlabeled_disagreement",
                        "rank": n_total * WEIGHT_UNLABELED_DISAGREEMENT,
                        "affected": {"doc_id": doc_id, "field": field.name,
                                     "pipeline_ids": sorted(preds)},
                        "evidence": _evidence(),
                        "suggested": None,
                        "informational": True,
                    })
                continue

            consensus = preds[best_pids[0]]
            proposed = ({"state": "absent"} if consensus is None
                        else {"state": "present", "value": _jsonable(consensus)})
            items.append({
                "id": _item_id(run_id, "unlabeled_consensus", doc_id, field.name,
                               sorted(best_pids)),
                "kind": "unlabeled_consensus",
                "rank": n_agree * WEIGHT_UNLABELED_CONSENSUS,
                "affected": {"doc_id": doc_id, "field": field.name,
                             "pipeline_ids": sorted(best_pids)},
                "evidence": _evidence(),
                "suggested": {
                    "fix_type": "gt_correction",
                    "target": {"doc_id": doc_id, "field": field.name},
                    "patch": {"current": {"state": "not_labeled"}, "proposed": proposed},
                },
            })
    return items
```

(c) Wire into `triage_queue`: add `min_agree: int = 2` to its signature; build the confidence index next to `norm_pred`:

```python
    conf_idx: dict[tuple[str, str, str], Any] = {
        (r.doc_id, r.pipeline_id, name): fv.confidence
        for r in results for name, fv in r.fields.items()
    }
```
and append after the `_signal_normalizer_suspect` call:

```python
    all_items.extend(
        _signal_unlabeled_consensus(
            run_id, task, doc_ids, gt_cache, pipeline_ids, norm_pred, conf_idx, min_agree
        )
    )
```

- [ ] **Step 4:** Run: `.venv/bin/pytest tests/test_triage_unlabeled.py tests/test_climb_triage.py -v` — all PASS (existing triage behavior unchanged).
- [ ] **Step 5: Commit** — `feat(climb): unlabeled_consensus/_disagreement triage signals (silver labels)` + co-author line.

---

### Task 13: Ledger + apply/undo round-trip for `not_labeled → present` (verify + cover)

**Files:**
- Test: `tests/test_gt_authoring_roundtrip.py` (create)
- Modify (only if the test exposes gaps): `src/ezpz/climb/fixes.py`, `src/ezpz/store/sqlite.py`

**Interfaces:**
- Consumes: `create_proposal`/`apply_proposal`/`undo_proposal` (existing), fixture pattern from `tests/test_climb_fixes.py`.
- Produces: proven guarantee Tasks 14/16/17 rely on — a `gt_correction` with `before {"state": "not_labeled"}` applies against a **missing GT file** (creates it, `created_file: True`), and undo **deletes** the created file and re-pins the run GT to `{}` (all-not-labeled).

The apply path already handles file creation (`fixes.py:139-148` tolerates a missing file; `created_file` flows into the result) and undo already deletes created files (`fixes.py:926-930`). This task pins that behavior with tests — expect them to pass; fix only what fails.

- [ ] **Step 1: Write the round-trip test.** Mirror `tests/test_climb_fixes.py`'s fixture (tmp dataset dir with `datasets/<name>/ground_truth/`, doc saved with `ground_truth_path`, run + results seeded) — copy its setup helper verbatim, then:

```python
def test_apply_creates_gt_file_and_undo_deletes_it(tmp_root, store, blobs):
    # doc d1 saved with ground_truth_path="ground_truth/d1.json" but NO file on disk
    p = create_proposal(
        store, run_id="r1", fix_type="gt_correction",
        target={"doc_id": "d1", "field": "num"},
        patch={"doc_id": "d1", "changes": [
            {"field": "num",
             "before": {"state": "not_labeled"},
             "after": {"state": "present", "value": "INV-9"}}]},
        rationale="silver label", created_by="test",
    )
    set_status(store, p.proposal_id, "approved")
    result = apply_proposal(store, blobs, str(tmp_root), db_path, p.proposal_id)
    assert result["status"] == "applied" and result.get("created_file") is True
    gt_file = tmp_root / "datasets" / "ds" / "ground_truth" / "d1.json"
    assert gt_file.exists()
    assert json.loads(gt_file.read_text())["fields"]["num"] == "INV-9"
    assert store.load_ground_truth("r1", "d1") == {"num": "INV-9"}

    undo = undo_proposal(store, blobs, str(tmp_root), db_path, p.proposal_id)
    assert undo["status"] == "undone"
    assert not gt_file.exists()
    assert store.load_ground_truth("r1", "d1") in (None, {})   # back to not-labeled
```

Also add `test_apply_refuses_when_field_meanwhile_labeled` (write the GT file with a different value between propose and apply → expect `status == "failed"` with `"drift"` in the error).

- [ ] **Step 2:** Run: `.venv/bin/pytest tests/test_gt_authoring_roundtrip.py -v`. If green → skip to Step 4. If the undo pinned-GT assertion fails, read `_undo_gt_correction`'s tail (after fixes.py:940) and add the created-file branch: after `gt_path.unlink()`, re-pin with `store.save_ground_truth(p.run_id, doc_id, {})` and proceed to the existing rescore. Keep the change minimal.
- [ ] **Step 3:** Re-run; PASS.
- [ ] **Step 4: Commit** — `test(climb): pin not_labeled→present apply/undo round-trip (file creation + deletion)` + co-author line (plus `fix(climb): …` if Step 2 changed code).

---

### Task 14: Batch apply — edit/rescore split + `apply_proposals_batch`

**Files:**
- Modify: `src/ezpz/climb/fixes.py`
- Test: `tests/test_climb_batch_apply.py` (create)

**Interfaces:**
- Consumes: `_apply_gt_correction` internals (drift → snapshot → edit → re-pin → rescore), `rescore_run` (`ezpz.engine.rescore`), `set_status`.
- Produces: `apply_proposals_batch(store, blobs, root, db_path, proposal_ids: list[str]) -> list[dict]` — per-item result dicts in input order, each `{"proposal_id", "status", ...}`; **one** `rescore_run` call over the union of affected doc_ids. Only `gt_correction` proposals are batchable; any other fix_type yields `{"status": "failed", "error": "not batchable: <fix_type>"}` for that item without touching the ledger. Task 15's endpoint calls this.

- [ ] **Step 1: Failing tests** (reuse Task 13's fixture helper):

```python
def test_batch_applies_all_and_rescores_once(monkeypatch, ...):
    # two gt_correction proposals on two different unlabeled docs
    calls = []
    import ezpz.climb.fixes as fixes
    real = fixes.rescore_run
    monkeypatch.setattr(fixes, "rescore_run",
                        lambda *a, **k: calls.append(k) or real(*a, **k))
    out = apply_proposals_batch(store, blobs, root, db_path, [p1.proposal_id, p2.proposal_id])
    assert [o["status"] for o in out] == ["applied", "applied"]
    assert len(calls) == 1
    assert calls[0]["only_doc_ids"] == {"d1", "d2"}


def test_batch_contains_per_item_failures(...):
    # p1 fine; p2 has drift (GT file hand-edited after creation) -> p1 applied, p2 failed
    out = apply_proposals_batch(store, blobs, root, db_path, [p1.proposal_id, p2.proposal_id])
    assert out[0]["status"] == "applied"
    assert out[1]["status"] == "failed" and "drift" in out[1]["error"]


def test_batch_rejects_non_gt_correction(...):
    # a scorer_config proposal in the list -> that item fails with "not batchable", others apply
```

- [ ] **Step 2:** Run — ImportError on `apply_proposals_batch`.

- [ ] **Step 3: Implement.** Refactor `_apply_gt_correction` by extracting its drift→snapshot→edit→re-pin body (everything before the `# Rescore the affected doc only` comment, fixes.py:112–190) into:

```python
def _edit_gt_for_proposal(store, blobs, root: str, p: Any) -> dict:
    """Drift-check, snapshot, and write one gt_correction's GT edit (NO rescore, NO ledger
    transition). Returns {'ok': True, 'doc_id', 'before_blob', 'after_blob', 'created_file'}
    or {'ok': False, 'error': ...}."""
```

`_apply_gt_correction` becomes: `_edit_gt_for_proposal` → on error, `set_status(..., "failed")` and return failed dict (byte-identical messages to today) → `rescore_run(only_doc_ids={doc_id})` → `set_status(..., "applied", result=..., before_blob=..., after_blob=...)` (exact same result payload as today, `created_file` included). Then:

```python
def apply_proposals_batch(
    store: SqliteStore, blobs: BlobStore, root: str, db_path: str,
    proposal_ids: list[str],
) -> list[dict]:
    """Apply N gt_correction proposals with ONE rescore pass. Per-item containment: a failed
    item is marked failed and does not stop the rest. Non-gt_correction items are rejected."""
    edits: list[tuple[str, dict]] = []   # (proposal_id, edit result)
    out: list[dict] = []
    for pid in proposal_ids:
        try:
            p = get_proposal(store, pid)
        except KeyError:
            out.append({"proposal_id": pid, "status": "failed", "error": "not found"})
            continue
        if p.fix_type != "gt_correction":
            out.append({"proposal_id": pid, "status": "failed",
                        "error": f"not batchable: {p.fix_type}"})
            continue
        if p.status != "approved":
            out.append({"proposal_id": pid, "status": "invalid_state",
                        "error": f"status is '{p.status}', need 'approved'"})
            continue
        edit = _edit_gt_for_proposal(store, blobs, root, p)
        if not edit["ok"]:
            set_status(store, pid, "failed", result={"error": edit["error"]})
            out.append({"proposal_id": pid, "status": "failed", "error": edit["error"]})
            continue
        edits.append((pid, edit))
        out.append({"proposal_id": pid, "status": "applied",
                    **({"created_file": True} if edit.get("created_file") else {})})

    if edits:
        cache = RawResponseCache(store, blobs)
        affected = {e["doc_id"] for _, e in edits}
        run_id = get_proposal(store, edits[0][0]).run_id
        delta = rescore_run(store, cache, run_id, only_doc_ids=affected)
        for pid, edit in edits:
            set_status(store, pid, "applied",
                       result={"delta": delta,
                               **({"created_file": True} if edit.get("created_file") else {})},
                       before_blob=edit["before_blob"], after_blob=edit["after_blob"])
            next(o for o in out if o["proposal_id"] == pid)["delta"] = delta
    return out
```

Match the imports/`_now()` conventions already in fixes.py; keep `_apply_gt_correction`'s public behavior identical (all of `tests/test_climb_fixes.py` must stay green). Batch assumes one run per batch (proposals come from one run's Climb tab) — assert or group by `p.run_id` if mixed ids arrive: group per run_id and rescore once per run.

- [ ] **Step 4:** Run: `.venv/bin/pytest tests/test_climb_batch_apply.py tests/test_climb_fixes.py -v` — PASS.
- [ ] **Step 5: Commit** — `feat(climb): apply_proposals_batch — N GT edits, one rescore pass` + co-author line.

---

### Task 15: Batch approve endpoint

**Files:**
- Modify: `src/ezpz/ui/server.py` — the `/api/climb/approve` POST handler (~line 282)
- Test: `tests/test_climb_batch_endpoint.py` (create; mirror `tests/test_climb_server.py`'s POST-testing pattern exactly)

**Interfaces:**
- Consumes: `apply_proposals_batch` (Task 14), `set_status`/`get_proposal`.
- Produces: `POST /api/climb/approve` with `{"ids": ["a", "b", …]}` → 200 `{"results": [per-item dicts]}`. The single-`id` body shape keeps its exact current behavior. Task 16's JS calls the `ids` form.

- [ ] **Step 1: Failing test:** two approved-able gt_correction proposals → POST `{"ids": [...]}` → 200, both `applied`; one drifted → that row `failed`, other `applied`; a non-existent id → its row `failed: not found`, siblings unaffected. Copy the server-test harness from `tests/test_climb_server.py` (however it drives `do_POST` — mirror it verbatim).

- [ ] **Step 2:** Run — FAIL (batch body ignored / error).

- [ ] **Step 3: Implement.** At the top of the `/api/climb/approve` branch, before the current single-id logic:

```python
            if parsed.path == "/api/climb/approve":
                ids = body.get("ids")
                if isinstance(ids, list) and ids:
                    store = self._store()
                    from ezpz.climb.fixes import apply_proposals_batch
                    from ezpz.climb.ledger import get_proposal, set_status
                    from ezpz.store.blobs import BlobStore

                    blobs = BlobStore(str(Path(db_path).parent / "blobs"))
                    # proposed -> approved per item (contained: bad ids become result rows)
                    ready: list[str] = []
                    pre: list[dict] = []
                    for pid in ids:
                        try:
                            p = get_proposal(store, str(pid))
                        except KeyError:
                            pre.append({"proposal_id": pid, "status": "failed",
                                        "error": "not found"})
                            continue
                        if p.status == "proposed":
                            set_status(store, str(pid), "approved")
                        elif p.status != "approved":
                            pre.append({"proposal_id": pid, "status": "invalid_state",
                                        "error": f"cannot approve from '{p.status}'"})
                            continue
                        ready.append(str(pid))
                    results = apply_proposals_batch(store, blobs, root, db_path, ready)
                    self._json(200, {"results": pre + results})
                    return
                proposal_id = body.get("id")
                # ... existing single-id handler continues unchanged
```

- [ ] **Step 4:** Run: `.venv/bin/pytest tests/test_climb_batch_endpoint.py tests/test_climb_server.py -v` — PASS.
- [ ] **Step 5: Commit** — `feat(ui): batch approve — POST /api/climb/approve {ids: [...]}` + co-author line.

---

### Task 16: Climb-tab multi-select UI

**Files:**
- Modify: `src/ezpz/ui/static/index.html` — proposals pane (header at ~line 1073; the triage→ledger patch conversion at ~line 1309 shows the card-action idiom)

**Interfaces:**
- Consumes: `POST /api/climb/approve {ids}` (Task 15); existing card rendering + refresh flow (`loadClimb()`).
- Produces: UI only.

- [ ] **Step 1: State + checkboxes.** In `_climbInit()` add `if (data.climbSelected === undefined) data.climbSelected = {};`. On each **proposed `gt_correction`** proposal card, render a checkbox (skip other fix types and non-`proposed` statuses):

```js
`<input type="checkbox" ${data.climbSelected[p.proposal_id] ? 'checked' : ''}
   onclick="event.stopPropagation(); toggleProposalSel('${p.proposal_id}')"
   style="accent-color:var(--ac); margin-right:7px;"/>`
```

- [ ] **Step 2: Bulk bar.** In the proposals-pane header (the `Proposals · ${proposals.length}` line), when `n = Object.values(data.climbSelected).filter(Boolean).length > 0`, render `<button onclick="approveSelected()">Approve ${n} selected</button>` styled like the existing approve buttons, plus a "clear" link. Add the handlers:

```js
function toggleProposalSel(id) { data.climbSelected[id] = !data.climbSelected[id]; render(); }

async function approveSelected() {
  const ids = Object.keys(data.climbSelected).filter(k => data.climbSelected[k]);
  if (!ids.length) return;
  const res = await postJSON('/api/climb/approve', { ids });
  data.climbSelected = {};
  data.climbBatchResult = res.results;   // render per-item failures inline if any failed
  await loadClimb(); render();
}
```

Use the file's real POST helper and re-render idiom (grep how the existing single-approve button posts, and how handlers are exposed globally — mirror both exactly). Render `data.climbBatchResult` failures as a dismissible row above the proposals list (`failed: <error>` per item), matching existing error-row styling.

- [ ] **Step 3: Verify in the browser** against a store with ≥2 proposed gt_correction proposals (create them via the Phase C fixture after Task 17, or via `/api/climb/propose` curl calls): select both → Approve selected → both cards flip to applied, GT files exist, no console errors.

- [ ] **Step 4:** Full suite + commit — `feat(ui): climb multi-select + batch approve` + co-author line.

---

### Task 17: `ezpz bootstrap` command + demo fixture + docs

**Files:**
- Create: `examples/datasets/fake_unlabeled_v1/manifest.jsonl`, `examples/datasets/fake_unlabeled_v1/docs/inv-101.txt`, `examples/datasets/fake_unlabeled_v1/docs/inv-102.txt`, `examples/datasets/fake_unlabeled_v1/ground_truth/inv-101.json`
- Create: `examples/experiments/fake_bootstrap.yaml`
- Modify: `src/ezpz/cli/main.py` (new `bootstrap` command), `README.md`, `CLAUDE.md`
- Test: `tests/test_cli_bootstrap.py` (create)

**Interfaces:**
- Consumes: `_execute_experiment` (Task 9), `triage_queue(min_agree=…)` (Task 12), `create_proposal`/`list_proposals` (ledger).
- Produces: `ezpz bootstrap <experiment.yaml> --budget-usd X --min-agree 2 [--sample N]`; idempotent proposal creation. Deliberate deviation from the spec's fixture wording: a NEW dataset `fake_unlabeled_v1` instead of adding a doc to `fake_invoices_v1` — mutating the existing dataset would silently change `fake_invoice_smoke.yaml` cohorts and every test/demo pinned to them.

- [ ] **Step 1: Fixture files.**

`examples/datasets/fake_unlabeled_v1/manifest.jsonl` (inv-102's GT file deliberately does not exist — `GroundTruth.load` returns None → unlabeled; `ezpz validate` warns but does not error):

```jsonl
{"slug": "inv-101", "path": "docs/inv-101.txt", "mime": "text/plain", "doc_type": "invoice", "tags": ["labeled"], "ground_truth_path": "ground_truth/inv-101.json"}
{"slug": "inv-102", "path": "docs/inv-102.txt", "mime": "text/plain", "doc_type": "invoice", "tags": ["unlabeled"], "ground_truth_path": "ground_truth/inv-102.json"}
```

`docs/inv-101.txt` / `docs/inv-102.txt`: short synthetic invoice texts (self-authored, mirroring `fake_invoices_v1/docs/inv-001.txt`'s style; inv-102 mentions invoice number INV-102, total $50.00, no PO). `ground_truth/inv-101.json`: mirror `fake_invoices_v1/ground_truth/inv-001.json`'s shape for the `fake_invoice` task fields.

`examples/experiments/fake_bootstrap.yaml`:

```yaml
# GT bootstrapping demo (no keys, $0): three fake pipelines vote on the unlabeled inv-102 —
# two agree (silver-label consensus), one dissents on invoice_number (shows up in triage as
# the outvoted minority). Run: ezpz bootstrap examples/experiments/fake_bootstrap.yaml
dataset: fake_unlabeled_v1@1
task: fake_invoice@1
pipelines:
  - adapter: fake
    config:
      label: voter-a
      by_slug: &agree
        inv-101: { invoice_number: "INV-101", invoice_date: "2024-03-01", vendor_name: "Acme Corporation", total_amount: "$75.00", po_number: null, line_items: [] }
        inv-102: { invoice_number: "INV-102", invoice_date: "2024-03-09", vendor_name: "Globex LLC", total_amount: "$50.00", po_number: null, line_items: [] }
  - adapter: fake
    config:
      label: voter-b
      by_slug: *agree
  - adapter: fake
    config:
      label: dissenter
      by_slug:
        inv-101: { invoice_number: "INV-101", invoice_date: "2024-03-01", vendor_name: "Acme Corporation", total_amount: "$75.00", po_number: null, line_items: [] }
        inv-102: { invoice_number: "INV-999", invoice_date: "2024-03-09", vendor_name: "Globex LLC", total_amount: "$50.00", po_number: null, line_items: [] }
options:
  concurrency: 1
```

(Verify the `fake_invoice` task's exact field list first — `cat examples/tasks/fake_invoice.yaml` — and give every field a value in `by_slug` so the voters produce full predictions. Also verify the fake adapter emits `None`-valued config fields as actual `FieldValue(value=None)` entries — `sed -n '30,60p' src/ezpz/adapters/fake.py`. If it *omits* null fields instead, the `po_number` null-consensus has no votes: drop the `po_number` assertion from the test and the absent-count claim from the README wording.)

- [ ] **Step 2: Failing test:**

```python
# tests/test_cli_bootstrap.py
"""ezpz bootstrap: run -> harvest unlabeled consensus -> auto-create proposals, idempotently."""
from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from ezpz.cli.main import app
from ezpz.climb.ledger import list_proposals
from ezpz.store.sqlite import SqliteStore

runner = CliRunner()
REPO = Path(__file__).resolve().parents[1]
BOOT = str(REPO / "examples" / "experiments" / "fake_bootstrap.yaml")


def test_bootstrap_creates_proposals_idempotently(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("EZPZ_DB", str(tmp_path / "db.sqlite"))   # same isolation as test_cli_gate
    first = runner.invoke(app, ["bootstrap", BOOT])
    assert first.exit_code == 0, first.output
    store = SqliteStore(str(tmp_path / "db.sqlite"))
    props = [p for p in list_proposals(store) if p.created_by == "bootstrap"]
    assert props, "expected silver-label proposals"
    by_field = {c["field"]: c["after"] for p in props for c in p.patch["changes"]}
    assert by_field["invoice_number"] == {"state": "present", "value": "INV-102"}  # 2-vs-1 win
    assert by_field["po_number"] == {"state": "absent"}   # unanimous null -> absent
    assert "proposed" in first.output

    second = runner.invoke(app, ["bootstrap", BOOT])
    assert second.exit_code == 0
    props2 = [p for p in list_proposals(store) if p.created_by == "bootstrap"]
    assert len(props2) == len(props)           # idempotent: no duplicates
```

- [ ] **Step 3:** Run — FAIL (no `bootstrap` command).

- [ ] **Step 4: Implement in `src/ezpz/cli/main.py`:**

```python
@app.command()
def bootstrap(
    experiment: str,
    budget_usd: float = typer.Option(None, help="hard cap; refuse if estimate exceeds"),
    min_agree: int = typer.Option(2, help="pipelines that must agree to propose a silver label"),
    sample: int = typer.Option(None, help="run on N docs"),
):
    """Cold-start ground truth: run the experiment, then propose consensus values on
    not-labeled fields as gt_correction proposals (review in the Climb tab)."""
    from ezpz.climb.ledger import create_proposal, list_proposals
    from ezpz.climb.triage import triage_queue

    try:
        run_obj, scores, results, summary, store = _execute_experiment(
            experiment, budget_usd, sample, force_refresh=False, quiet=False
        )
    except _BudgetExceeded as e:
        rprint(f"[red]refusing to run:[/red] {e}")
        raise typer.Exit(1)

    queue = triage_queue(store, run_obj.run_id, limit=100_000, min_agree=min_agree)
    consensus = [i for i in queue if i["kind"] == "unlabeled_consensus"]
    splits = [i for i in queue if i["kind"] == "unlabeled_disagreement"]

    # Idempotency: skip cells already covered by an open gt_correction proposal.
    open_cells = {
        (p.patch.get("doc_id"), c.get("field"))
        for p in list_proposals(store)
        if p.fix_type == "gt_correction" and p.status in ("proposed", "approved")
        for c in p.patch.get("changes", [])
    }
    created = present = absent = 0
    for item in consensus:
        doc_id, field = item["affected"]["doc_id"], item["affected"]["field"]
        if (doc_id, field) in open_cells:
            continue
        proposed = item["suggested"]["patch"]["proposed"]
        create_proposal(
            store, run_id=run_obj.run_id, fix_type="gt_correction",
            target=item["suggested"]["target"],
            patch={"doc_id": doc_id, "changes": [
                {"field": field, "before": {"state": "not_labeled"}, "after": proposed}]},
            rationale=f"bootstrap consensus ({len(item['affected']['pipeline_ids'])} pipelines agree)",
            created_by="bootstrap", triage_id=item["id"], triage_kind=item["kind"],
            evidence=item["evidence"],
        )
        created += 1
        present += proposed["state"] == "present"
        absent += proposed["state"] == "absent"

    rprint(f"[green]bootstrap:[/green] {created} silver labels proposed "
           f"({present} present / {absent} absent), {len(splits)} disagreement(s) "
           f"need manual review — open the Climb tab: [bold]ezpz view[/bold]")
```

(The `{current, proposed}` → `{before, after}` conversion mirrors the SPA's at `index.html:1309`.)

- [ ] **Step 5:** Run: `.venv/bin/pytest tests/test_cli_bootstrap.py -v` — PASS. Then the live DoD demo:

```bash
.venv/bin/ezpz bootstrap examples/experiments/fake_bootstrap.yaml   # from repo root
.venv/bin/ezpz view --no-browser &   # Climb tab: proposals present; batch-approve them;
                                     # verify examples/datasets/fake_unlabeled_v1/ground_truth/inv-102.json
                                     # was created; undo one -> file updated/removed. Kill server.
git checkout examples/datasets/fake_unlabeled_v1/  # discard demo-applied GT before committing
```

- [ ] **Step 6: Docs.** README: "Bootstrapping ground truth" section (the cold-start story, the demo command, the approve-in-Climb flow, `--min-agree`). CLAUDE.md Commands: `ezpz bootstrap <exp> --budget-usd X` one-liner + mention of the two new triage kinds in the repo-map climb line.

- [ ] **Step 7:** Phase DoD: `.venv/bin/pytest -q && .venv/bin/ruff check && .venv/bin/mypy src` — green. Commit `feat(cli): ezpz bootstrap — silver-label GT proposals from pipeline consensus` + co-author line; open PR "feat: GT bootstrapping — silver labels through the climb ledger".

---

## Plan self-review notes (done at authoring time)

- **Spec coverage:** Phase A engine/CLI/UI/tests → Tasks 1–4; docs → 5. Phase B loader/promote/gate/exit-codes/markdown/action/sticky-comment/self-test/docs-recipes → Tasks 6–11. Phase C signal/apply-undo file-creation/batch(single rescore)/endpoint/UI/bootstrap/idempotency/fixture/docs → Tasks 12–17. Spec's "mean confidence in evidence" → `conf_idx` (Task 12). Spec's exit-3 budget verdict → Tasks 9/10.
- **Known deviation:** new `fake_unlabeled_v1` dataset instead of mutating `fake_invoices_v1` (rationale in Task 17).
- **Verify-don't-assume points called out inline:** store-path env isolation (Tasks 2/9), `save_result`/`save_score` signatures (Tasks 2/3/6), undo pinned-GT behavior (Task 13), fake task field list (Task 17), SPA helper names (Tasks 4/16).
