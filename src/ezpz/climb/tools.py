"""Tool schemas and dispatch for the hill-climbing chat agent (M8d).

Every tool is READ-ONLY except `create_proposal`, which writes to the proposals ledger.
The agent loop calls `dispatch()`; this module never applies, approves, or transitions
proposals — that authority rests exclusively with the HTTP endpoints.

`dispatch` always returns JSON-serializable data; unknown tool or bad args → {"error": "..."};
callers feed errors back to the model (never raise).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ezpz.store.sqlite import SqliteStore

# ---------------------------------------------------------------------------
# Tool schemas (OpenAI tools=[{"type": "function", "function": {...}}] format)
# ---------------------------------------------------------------------------

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_triage_queue",
            "description": (
                "Get a ranked list of suspected eval or pipeline problems for the current run. "
                "Start here — check the triage queue first before investigating individual docs. "
                "Returns items ordered by estimated impact, each with a 'kind', 'evidence', and "
                "optional 'suggested' fix. Kinds: consensus_vs_gt, hallucination_on_absent, "
                "near_miss, systematic_field, single_outlier, error_bucket, normalizer_suspect."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Maximum items to return (default 50, max 200).",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_leaderboard",
            "description": (
                "Get the overall leaderboard for the current run: per-pipeline accuracy, cost, "
                "field counts, and paired-comparison statistics. Use this to understand the "
                "baseline quality before proposing changes."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_failures",
            "description": (
                "Get all non-passing field-score rows for the current run. Optionally filter by "
                "case (hallucinated, missing, wrong, parse_error, absent_ok) and/or field name. "
                "Returns predicted vs expected values for each failure."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "case": {
                        "type": "string",
                        "enum": ["hallucinated", "missing", "wrong", "parse_error", "absent_ok"],
                        "description": "Filter failures by case type.",
                    },
                    "field": {
                        "type": "string",
                        "description": "Filter failures by field name.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max rows to return (default 100).",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_doc_detail",
            "description": (
                "Get per-field, per-pipeline detail for a specific document in the current run. "
                "Shows predicted value, ground-truth, and pass/fail status for every cell. "
                "Use this after get_failures identifies a specific doc worth investigating."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "The document ID to drill into (required).",
                    }
                },
                "required": ["doc_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_run_diff",
            "description": (
                "Compare the current run against a base run: which fields flipped from "
                "fail→pass (improvements) or pass→fail (regressions). Use this when you "
                "want to understand the impact of a previous fix relative to a baseline."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "base_run_id": {
                        "type": "string",
                        "description": "The baseline run ID to compare against (required).",
                    }
                },
                "required": ["base_run_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_doc_source",
            "description": (
                "Read the raw source text of a document (text files only). Use this when you "
                "need to verify what the document actually contains before deciding if a "
                "prediction is wrong or the ground truth is wrong. Returns {'text': ...} or "
                "{'error': ...} for binary/missing files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "The document ID to read (required).",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (default 4000).",
                    },
                },
                "required": ["doc_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_task_spec",
            "description": (
                "Get the task specification: field names, types, descriptions, scorers, "
                "and extraction instructions. Use this to understand what fields are being "
                "extracted and how they are scored before proposing scorer or description changes."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_climb_history",
            "description": (
                "Get the hill-climbing history chain for the current run: applied/undone proposals, "
                "accuracy evolution, and links to derived runs. Use this to avoid duplicating "
                "fixes that were already tried."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_proposal",
            "description": (
                "Create a proposal for a fix. ALWAYS check the triage queue and gather tool evidence "
                "FIRST. A proposal is NOT applied until a human approves it — never claim a fix was "
                "applied. Create ONE proposal per distinct issue; never create duplicates.\n\n"
                "Ground-truth state semantics (CRITICAL):\n"
                "  present: field has a value (value must be provided)\n"
                "  absent: field is explicitly ABSENT in the document — GT is '__ABSENT__' sentinel\n"
                "  not_labeled: field was not labeled in the GT file at all\n"
                "These are DIFFERENT things. A pipeline predicting null for an ABSENT field is "
                "CORRECT. A pipeline predicting a value for an ABSENT field is a hallucination.\n\n"
                "Patch shapes by fix_type:\n\n"
                "gt_correction — corrects a ground-truth value:\n"
                "  {\"doc_id\": \"<id>\", \"changes\": [{\"field\": \"<name>\",\n"
                "    \"before\": {\"state\": \"present|absent|not_labeled\", \"value\": <any, only for present>},\n"
                "    \"after\":  {\"state\": \"present|absent|not_labeled\", \"value\": <any, only for present>}\n"
                "  }]}\n\n"
                "scorer_config — changes field scorers (requires task version bump):\n"
                "  {\"field\": \"<name>\", \"before\": [ScorerRef|null], \"after\": [ScorerRef],\n"
                "   \"bump_version\": {\"from\": \"<cur>\", \"to\": \"<new>\"}}\n"
                "  ScorerRef = {\"name\": \"<scorer_name>\", \"config\": {...}|null}\n\n"
                "field_description — rewrites a field's description (PAID — triggers re-run):\n"
                "  {\"field\": \"<name>\", \"before\": \"<cur desc>\", \"after\": \"<new desc>\",\n"
                "   \"bump_version\": {\"from\": \"<cur>\", \"to\": \"<new>\"}}\n\n"
                "task_instructions — rewrites the task's extraction instructions (PAID):\n"
                "  {\"before\": \"<cur instructions>\", \"after\": \"<new instructions>\",\n"
                "   \"bump_version\": {\"from\": \"<cur>\", \"to\": \"<new>\"}}\n\n"
                "pipeline_prompt — overrides one pipeline's config (PAID):\n"
                "  {\"pipeline_id\": \"<config_hash>\", \"config_patch\": {\"key\": \"value\", ...}}"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fix_type": {
                        "type": "string",
                        "enum": [
                            "gt_correction",
                            "scorer_config",
                            "field_description",
                            "task_instructions",
                            "pipeline_prompt",
                        ],
                        "description": "The category of fix.",
                    },
                    "target": {
                        "type": "object",
                        "description": (
                            "Identifies what is being fixed. For gt_correction: "
                            "{\"doc_id\": ...}. For scorer_config/field_description: "
                            "{\"field\": ...}. For pipeline_prompt: {\"pipeline_id\": ...}."
                        ),
                    },
                    "patch": {
                        "type": "object",
                        "description": "The fix specification. Shape depends on fix_type — see description.",
                    },
                    "rationale": {
                        "type": "string",
                        "description": (
                            "Evidence-backed explanation citing specific tool results. "
                            "Mention which tool output led to this conclusion."
                        ),
                    },
                    "triage_id": {
                        "type": "string",
                        "description": (
                            "Optional: the triage queue item ID this proposal addresses "
                            "(links the proposal back to the diagnostic signal)."
                        ),
                    },
                },
                "required": ["fix_type", "target", "patch", "rationale"],
                "additionalProperties": False,
            },
        },
    },
]

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def dispatch(
    store: SqliteStore,
    root: str,
    run_id: str,
    name: str,
    args: dict,
) -> Any:
    """Dispatch a tool call by name; always returns JSON-serializable data.

    Unknown tool name or bad args → {"error": "..."}. Never raises.
    create_proposal ValueError (invalid patch) → {"error": str(e)} so the model can retry.
    """
    try:
        return _dispatch_inner(store, root, run_id, name, args)
    except Exception as exc:
        return {"error": str(exc)}


def _dispatch_inner(
    store: SqliteStore,
    root: str,
    run_id: str,
    name: str,
    args: dict,
) -> Any:
    """Inner dispatch; may raise — the outer wrapper converts to {"error": ...}."""
    if name == "get_triage_queue":
        from ezpz.climb.triage import triage_queue

        limit = int(args.get("limit", 50))
        return {"items": triage_queue(store, run_id, limit)}

    if name == "get_leaderboard":
        from ezpz.ui import data as D

        return D.leaderboard_board(store, run_id)

    if name == "get_failures":
        from ezpz.ui import data as D

        result = D.failure_rows(store, run_id)
        rows = result.get("rows", [])
        case_filter = args.get("case")
        field_filter = args.get("field")
        if case_filter:
            rows = [r for r in rows if r.get("case") == case_filter]
        if field_filter:
            rows = [r for r in rows if r.get("field") == field_filter]
        limit = int(args.get("limit", 100))
        rows = rows[:limit]
        return {
            "total": result.get("total", 0),
            "counts": result.get("counts", {}),
            "rows": rows,
        }

    if name == "get_doc_detail":
        doc_id = args.get("doc_id")
        if not doc_id:
            return {"error": "doc_id is required"}
        from ezpz.ui import data as D

        return D.drilldown(store, run_id, doc_id)

    if name == "get_run_diff":
        base_run_id = args.get("base_run_id")
        if not base_run_id:
            return {"error": "base_run_id is required"}
        from ezpz.ui import data as D

        return D.diff_view(store, run_id, base_run_id)

    if name == "read_doc_source":
        doc_id = args.get("doc_id")
        if not doc_id:
            return {"error": "doc_id is required"}
        max_chars = int(args.get("max_chars", 4000))

        # Verify doc is in this run
        results = store.load_results(run_id)
        if doc_id not in {r.doc_id for r in results}:
            return {"error": f"doc_id '{doc_id}' not found in run '{run_id}'"}

        docs = store.load_documents([doc_id])
        doc = docs.get(doc_id)
        if not doc or not doc.source_path:
            return {"error": f"document '{doc_id}' has no source_path"}

        path = Path(doc.source_path)
        mime = doc.mime or ""
        if not path.exists():
            return {"error": f"source file not found: {path}"}
        if not (mime.startswith("text/") or path.suffix in (".txt", ".md", ".json", ".yaml", ".yml")):
            return {"error": f"source file is not a text file (mime={mime!r}, suffix={path.suffix!r})"}

        text = path.read_text(errors="replace")
        truncated = len(text) > max_chars
        return {
            "doc_id": doc_id,
            "text": text[:max_chars],
            "truncated": truncated,
            "total_chars": len(text),
        }

    if name == "get_task_spec":
        run = store.load_run(run_id)
        task = store.load_task(run.task_ref)
        return {
            "name": task.name,
            "version": task.version,
            "instructions": task.instructions,
            "fields": [
                {
                    "name": f.name,
                    "type": f.type.value,
                    "description": f.description,
                    "scorers": [
                        {"name": s.name, "config": s.config}
                        for s in (f.scorers or [])
                    ],
                }
                for f in task.fields
            ],
        }

    if name == "get_climb_history":
        from ezpz.climb.history import climb_history

        return climb_history(store, run_id)

    if name == "create_proposal":
        fix_type = args.get("fix_type")
        target = args.get("target")
        patch = args.get("patch")
        rationale = args.get("rationale")
        triage_id = args.get("triage_id")

        if not fix_type:
            return {"error": "fix_type is required"}
        if target is None:
            return {"error": "target is required"}
        if patch is None:
            return {"error": "patch is required"}

        # Look up triage_kind from triage_id if provided
        triage_kind = None
        if triage_id:
            try:
                from ezpz.climb.triage import triage_queue

                queue = triage_queue(store, run_id)
                item = next((i for i in queue if i["id"] == triage_id), None)
                if item:
                    triage_kind = item.get("kind")
            except Exception:
                pass  # triage lookup is best-effort

        try:
            from ezpz.climb.ledger import create_proposal

            p = create_proposal(
                store,
                run_id=run_id,
                fix_type=fix_type,
                target=target,
                patch=patch,
                rationale=rationale,
                created_by="bot",
                triage_id=triage_id,
                triage_kind=triage_kind,
            )
            return p.model_dump()
        except ValueError as exc:
            return {"error": str(exc)}

    return {"error": f"unknown tool '{name}'"}
