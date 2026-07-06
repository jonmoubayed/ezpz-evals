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
