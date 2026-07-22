# ezpz-evals

[![CI](https://github.com/jonmoubayed/ezpz-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/jonmoubayed/ezpz-evals/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

A **local-first** harness for evaluating unstructured-document pipelines (extraction today,
retrieval/QA later) and comparing tools/models side by side on the same cohort.

> Status: **implemented end-to-end (M0–M7)** — extraction, central normalization, pluggable
> scoring, raw-response caching, SQLite + content-addressed blobs, a built-in web viewer, adapters
> (Gemini · Anthropic · OpenAI · any OpenAI-compatible/local endpoint · Extend · LlamaIndex · a
> no-network `fake`), and M7 hardening (per-provider concurrency, retries, circuit breaker, budget
> guard, resumability, machine-readable output + CI gating).

## The one idea everything hangs off

Every tool is wrapped in an **adapter** that honors two contracts:

1. **Input contract** — the task schema is authored once and each adapter *compiles* it into
   its own native format (Extend field config, Gemini response schema, LlamaIndex Pydantic class).
2. **Output contract** — each adapter maps its raw response into one **canonical result shape**.

Scoring, storage, and reporting touch **only** the canonical shape. Raw responses are kept for
debugging but never scored. A separate, **central** value-normalization step (type-aware) runs
before scoring so `"Jan 3 2024"` and `"2024-01-03"` compare equal across every tool.

## Layers

- `core/`        — the contracts: values, Document/Dataset, Task/schema, Result, Score, Run.
- `normalize/`   — central type-aware value canonicalization (NOT per-adapter, on purpose).
- `adapters/`    — the swappable part. `base.Pipeline` + one module per tool.
- `scorers/`     — pluggable metrics over (normalized prediction, ground truth).
- `engine/`      — executor (per-provider concurrency), cache, cost/budget, aggregation.
- `store/`       — SQLite for results, content-addressed blob store for raw artifacts.
- `config/`      — declarative experiment config (the backbone; version it).
- `cli/`         — `init / validate / run / score / compare / view`.
- `ui/`          — local web viewer (leaderboard · per-doc drill-down · run diff · failures ·
  analyze); a stdlib HTTP server over a read-only JSON API, **no extra deps**.

## Install (adapter deps are optional extras — install per tool)

```
pip install -e .                  # Core library for developers
pip install -e ".[gemini]"        # + Gemini adapter
pip install -e ".[anthropic]"     # + Anthropic (Claude) adapter
pip install -e ".[openai]"        # + OpenAI adapter (also powers `openai_compatible`, see below)
pip install -e ".[extend]"        # + Extend adapter
pip install -e ".[llamaindex]"    # + LlamaIndex adapter
pip install -e ".[dev]"           # dev tooling (the `ezpz view` viewer needs no extra)
```

## Quickstart

```
# Keyless testing with deterministic fake adapter
ezpz validate examples/experiments/fake_invoice_smoke.yaml
ezpz run      examples/experiments/fake_invoice_smoke.yaml
ezpz score    <run_id>                      # re-score cached extractions (fast, free)
ezpz compare  <run_id_a> <run_id_b>
ezpz view                                   # web viewer — opens in your browser (no extra deps)

# real 3-way LLM comparison (needs ANTHROPIC_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY):
ezpz run      examples/experiments/claude_vs_gemini_vs_openai.yaml --budget-usd 5
```

## Local & OpenAI-compatible models (`openai_compatible`)

The `openai_compatible` adapter points the OpenAI SDK at **any** OpenAI-compatible chat endpoint —
**Ollama, vLLM, LM Studio, Together, Groq, Fireworks, OpenRouter, DeepSeek, Azure OpenAI**, … — so
you can eval **local models with no cloud spend**, or any hosted gateway, on the same cohort as the
first-party adapters. It uses the same `[openai]` extra and the same extraction template; only
`base_url` (required) and `model` differ:

```yaml
- adapter: openai_compatible        # local, keyless (Ollama) — runs offline
  config: { base_url: http://localhost:11434/v1, model: llama3.1,
            prices: { input_per_1m: 0, output_per_1m: 0 } }
- adapter: openai_compatible        # hosted gateway — set api_key_env + real prices
  config: { base_url: https://api.together.xyz/v1, model: meta-llama/Llama-3.3-70B-Instruct-Turbo,
            api_key_env: TOGETHER_API_KEY }
```

Local servers ignore the API key (the adapter sends a placeholder); set `api_key_env` only for
hosted endpoints. See `examples/experiments/local_ollama.yaml`.

## Composite strategies (cascade · ensemble · verify)

Strategies are **meta-adapters** that orchestrate one or more inner pipelines — and they're
generic over the inner adapter, so any tier can be any registered adapter/model. Specify a tier as
`{adapter, config}`; mix providers freely.

- **`cascade`** — run a cheap tier first; escalate to a stronger tier only when confidence is low.
- **`ensemble`** — run N times and majority-vote (self-consistency).
- **`verify`** — extract, then have a second pass verify/correct.

```yaml
- adapter: cascade
  config:
    threshold: 0.8                 # escalate when the cheap tier's min per-field confidence < 0.8
    tiers:
      - { adapter: gemini,    config: { model: gemini-2.5-flash, self_rate: true, api_key_env: GEMINI_API_KEY } }
      - { adapter: anthropic, config: { model: claude-sonnet-4-6,                  api_key_env: ANTHROPIC_API_KEY } }
```

### `self_rate` — provider-neutral self-rated confidence

`self_rate: true` is a config flag on **any** LLM adapter (Gemini · Anthropic · OpenAI ·
LlamaIndex). It asks the model to emit a per-field confidence in `[0, 1]` alongside the values;
that confidence lands on `FieldValue.confidence` and is what a `cascade` gates on. The flag lives
in the shared LLM base, so it behaves identically across providers — swap the model or the vendor
and nothing else changes.

The score is the model's **own estimate**, a heuristic — not ground truth. Calibrate it before
trusting the gate: `ezpz analyze <run_id>` reports the escalation rate and accuracy-at-automation,
so you can pick a `threshold` that matches the accuracy you need.

**Automation threshold recommender:** Pass `--target-precision` to find a confidence threshold that
routes uncertain predictions to human review while preserving target precision. The recommendation
table shows per-pipeline automation rate (% auto-accepted), precision CI, and marks low-n fields
(few ground-truth samples) as unreliable. Auto-accept predictions above the threshold; send the rest
to a human reviewer or escalate to a stronger model.

```
ezpz run     examples/experiments/earnings_cascade.yaml       # haiku-only vs sonnet-only vs haiku→sonnet cascade
ezpz analyze <run_id> --target-precision 0.99                 # threshold recommendation for 99% precision
```

## Google Drive sync

Pull a shared Drive folder into a local dataset, push GT annotations back, and check three-way status — all without touching the eval core.

**Install the extra and set up credentials:**

```
pip install -e ".[gdrive]"
```

Create an **OAuth Desktop** client in [Google Cloud Console](https://console.cloud.google.com/) (APIs & Services → Credentials → OAuth client ID → Desktop app), download the JSON, and export its path:

```
export EZPZ_GDRIVE_CREDENTIALS=/path/to/client_secret.json
```

The first `pull` opens a browser to authorize; the token is cached in `~/.ezpz/gdrive_token.json` (mode 0600). The required scope is `https://www.googleapis.com/auth/drive` (full Drive access — needed to read Shared Drives).

**Folder layout expected in Drive:**

```
<your-folder>/
  docs/            ← source documents (any MIME)
  ground_truth/    ← <stem>.json labels (matched by filename stem to docs/)
```

Files outside `docs/` and `ground_truth/` are silently ignored.

**The three commands:**

```
# Materialize a Drive folder into datasets/<name>/
ezpz drive pull <folder-id-or-url>

# Upload locally-modified GT; optionally attach a run export
ezpz drive push [--run <run_id>]

# Three-way status: in_sync | local_modified | remote_changed | conflict | untracked_local | remote_new
ezpz drive status
```

`push` performs a **per-file drift check**: if a teammate changed a GT file on Drive since your last pull, your local edit is refused and you're asked to re-pull first — your copy is never silently clobbered. `--dataset` selects a specific dataset when you have more than one in `datasets/`.

`.drive.json` records the folder id, subfolder ids, and per-file md5 pins from your last pull. It contains no secrets — commit it or gitignore it, per your team's preference.

**GT naming rule:** `ground_truth/<exact doc filename stem>.json` — e.g. `docs/inv 002 FINAL.pdf` → `ground_truth/inv 002 FINAL.json`. Naming after a slug (`inv-002-final.json`) is valid on Drive but is NEVER linked to the doc and will never score. `push` warns when it detects this.

**Status states:** `in_sync` | `local_modified` | `remote_changed` | `conflict` | `untracked_local` | `remote_new`.

**Conflict buckets in pull/push output:**
- `duplicates` — two files share the same name in a Drive folder; resolve the naming conflict in Drive before pulling.
- `failed` — a file failed to download/upload (network or permissions); remaining files continue and the command exits 1.

## CI regression gating

`ezpz gate` runs a holdout experiment and gates the build against a **committed baseline** — an
exported run checked into the repo (`evals/baseline.json`). It compares this run's accuracy to the
baseline per pipeline (matched by `config_hash`, so config *is* identity), and honours an absolute
floor and a noise-aware regression bound:

```
ezpz validate experiments/holdout.yaml                          # lint before spending (exit 1)
ezpz gate     experiments/holdout.yaml --baseline evals/baseline.json \
              --budget-usd 5 --fail-under 0.85 --max-regression 0.03 --md-out gate.md --json
```

| exit | meaning |
| ---- | ------- |
| `0`  | pass — every pipeline clears the floor and is within noise of baseline (or **report-only**: no baseline committed yet) |
| `2`  | gate failed — a pipeline dropped below `--fail-under`, or regressed more than `--max-regression` beyond its CI |
| `3`  | no verdict — `--budget-usd` refused the run (estimate over cap), or the baseline file is missing/unreadable |

`--md-out` writes a GitHub-flavored report; `--json` prints the machine-readable verdict to stdout.
Unchanged cells are cache hits (free), so re-runs cost nothing.

**Promote a baseline** deliberately (a reviewable commit), never silently:

```
ezpz baseline promote <run_id> --out evals/baseline.json       # export a good run as the new baseline
git add evals/baseline.json && git commit -m "chore(evals): bump baseline"
```

### GitHub Action

The composite action wraps the above for PRs — install, run the gate, post a sticky report comment,
and fail the check on regression:

```yaml
# .github/workflows/eval-gate.yml (in your repo)
jobs:
  eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: jonmoubayed/ezpz-evals/action@v1
        with:
          experiment: experiments/holdout.yaml
          baseline: evals/baseline.json
          budget-usd: "5"
          fail-under: "0.85"
          max-regression: "0.03"
          extras: anthropic,gemini          # adapter SDKs your experiment needs
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
```

The action exposes `verdict` (`pass`/`fail`/`no-verdict`) and `report-path` outputs. **Fork-PR
caveat:** GitHub withholds secrets from `pull_request` runs opened from forks, so the run can't reach
paid providers there — gate on `push`/`pull_request_target` (with the usual care) or a same-repo
branch flow, and keep fork PRs on the free `fake` adapter. See
[`docs/ci-recipes.md`](docs/ci-recipes.md) for the baseline-refresh workflow.

## Suggested build order

1. Lock the contracts (`core/` + `normalize/`).
2. One adapter end-to-end (Gemini) + deterministic scorers + SQLite + cache.
3. Second adapter (Extend) to stress the abstraction; fix leaks while cheap.
4. CLI run/score/compare + leaderboard view.
5. Third adapter (LlamaIndex), list/table scoring, LLM-judge, slices, CIs, budget guard.
6. CI/regression gating; QA task type if/when needed.

## Contributing

Issues and PRs welcome. Dev setup: `pip install -e ".[dev]"`. Before pushing, run `ruff check`,
`mypy src`, and `pytest` — CI runs all three on Python 3.10–3.12. New adapters are a `Pipeline`
subclass plus an `@register` decorator (run `ezpz init` for a template); they're discovered via the
`ezpz.adapters` entry-point group, so they live fine in your own package.

### Releasing

Releases publish to PyPI automatically via `.github/workflows/release.yml`, using **PyPI Trusted
Publishing** (OIDC) — no API token is stored anywhere. To cut a release: bump `version` in
`pyproject.toml`, then tag and push:

```
git tag v0.1.0 && git push origin v0.1.0
```

The tag triggers a build (`sdist` + `wheel`, validated with `twine check`) and an upload to PyPI.
One-time setup on PyPI before the first release: add a *pending publisher* (PyPI → Your projects →
Publishing) for project `ezpz-evals`, owner `jonmoubayed`, repo `ezpz-evals`, workflow
`release.yml`, environment `pypi`.

## License

[MIT License](LICENSE) © 2026 Jon Moubayed.

The bundled example datasets under `examples/datasets/` are synthetic and authored for this repo —
no third-party documents are redistributed. Bring your own documents for real evaluations.
