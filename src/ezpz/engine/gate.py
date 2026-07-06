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
