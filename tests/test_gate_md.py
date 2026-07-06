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
