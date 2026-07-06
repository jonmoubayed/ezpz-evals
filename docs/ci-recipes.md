# CI recipes

Practical workflows for wiring `ezpz gate` into a repo. See the README's *CI regression gating*
section for the command contract and exit codes.

## PR gate

The [composite action](../action/action.yml) is the one-liner: check out, run the experiment, gate
against the committed baseline, post a sticky report comment, fail the check on regression. See the
README snippet. The rest of this file covers the piece the action deliberately leaves to you —
**keeping the baseline fresh**.

## Baseline-refresh workflow (main branch)

A baseline is a run export checked into the repo. It should move only when you *intend* it to — an
intentional model swap, a prompt change, a schema edit — never drift silently. The clean pattern is
a `main`-branch workflow that re-runs the experiment, promotes the result, and opens a PR bumping
`evals/baseline.json` for human review:

```yaml
# .github/workflows/refresh-baseline.yml
name: refresh-eval-baseline
on:
  workflow_dispatch:            # run it by hand when you mean to
  schedule:
    - cron: "0 6 * * 1"         # or weekly, to catch provider-side drift
permissions:
  contents: write
  pull-requests: write
jobs:
  refresh:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
      - run: pip install "ezpz-evals[anthropic,gemini]"
      - name: Run the holdout experiment
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
        run: |
          ezpz run experiments/holdout.yaml --budget-usd 5 --json > run.json
          echo "RUN_ID=$(python -c 'import json;print(json.load(open("run.json"))["run_id"])')" >> "$GITHUB_ENV"
      - name: Promote the run to the baseline file
        run: ezpz baseline promote "$RUN_ID" --out evals/baseline.json
      - name: Open a baseline-bump PR
        uses: peter-evans/create-pull-request@v6
        with:
          branch: chore/refresh-eval-baseline
          title: "chore(evals): refresh baseline"
          commit-message: "chore(evals): refresh baseline from run ${{ env.RUN_ID }}"
          body: |
            Automated baseline refresh. Review the accuracy deltas before merging —
            merging moves the bar every PR gate is measured against.
          add-paths: evals/baseline.json
```

Plain `gh` works too if you'd rather not add an action:

```bash
git checkout -b chore/refresh-eval-baseline
git add evals/baseline.json
git commit -m "chore(evals): refresh baseline from run $RUN_ID"
git push -u origin chore/refresh-eval-baseline
gh pr create --fill
```

Why a PR and not a direct push: promoting is where the bar moves. Routing it through review keeps a
regression from being laundered into the baseline — the diff shows exactly which fields changed and
by how much before anyone accepts the new normal.

## Cold start (no baseline yet)

The first time you run the gate there's nothing to compare against. `ezpz gate` handles this as
**report-only**: it prints the report and exits `0` (never blocks), flagging every pipeline as new.
Once you're happy with a run, `ezpz baseline promote` it and commit — subsequent PRs gate against it.
