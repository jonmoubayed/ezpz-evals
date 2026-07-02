"""Tests for the hill-climbing chat agent (M8d). TDD: tests written before implementation.

Uses a stub OpenAI client (no SDK needed — openai package is NOT installed in the test env).
Tests cover:
- Scripted tool_calls sequence (get_triage_queue → create_proposal → final text)
- Agent NEVER applies (proposal stays 'proposed')
- Malformed JSON arguments → error fed back, loop continues, no crash
- Invalid patch via create_proposal → {"error": ...} fed back, no ledger row created
- MAX_TOOL_ROUNDS respected: loop stops after 8 rounds
- Tool result truncation at TOOL_RESULT_MAX_BYTES with "...truncated" marker
- History cap (>40 messages → oldest tool payloads dropped, system message intact)
- Session continuity (same session_id shares history; unknown session_id → fresh)
- MissingKeyError raised when no client injected and OPENAI_API_KEY absent
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from ezpz.adapters.registry import get_adapter
from ezpz.config.experiment import ExperimentConfig, resolve_dataset, resolve_task
from ezpz.core.run import Run, RunStatus
from ezpz.engine.cache import RawResponseCache
from ezpz.engine.executor import Executor
from ezpz.store.blobs import BlobStore
from ezpz.store.sqlite import SqliteStore

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"


# ---------------------------------------------------------------------------
# Stub OpenAI client (no SDK import)
# ---------------------------------------------------------------------------


def _tool_call(name: str, args_dict: dict, call_id: str = "call_1") -> SimpleNamespace:
    """Build a stub tool_call SimpleNamespace matching the OpenAI shape."""
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(args_dict),
        ),
    )


def _choice(content: str | None = None, tool_calls=None) -> SimpleNamespace:
    """Build a stub chat completion response with choices[0].message."""
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class StubClient:
    """Mimics openai.OpenAI().chat.completions with scripted responses."""

    def __init__(self, *responses):
        self._queue = list(responses)
        self._calls: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self._calls.append(kwargs)
        if not self._queue:
            return _choice(content="Done.")
        return self._queue.pop(0)


class InfiniteToolClient:
    """Always returns a tool call — used to test MAX_TOOL_ROUNDS."""

    def __init__(self, tool_name: str = "get_triage_queue"):
        self._calls = 0
        self._tc = _choice(tool_calls=[_tool_call(tool_name, {}, "c")])
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self._calls += 1
        return self._tc


# ---------------------------------------------------------------------------
# Project / store helpers
# ---------------------------------------------------------------------------


def _project(tmp_path: Path) -> Path:
    """Copy examples/ into tmp_path so GT files can be mutated safely."""
    root = tmp_path / "project"
    shutil.copytree(str(EXAMPLES), str(root))
    return root


def _run_experiment(tmp_path: Path, root: Path) -> tuple[str, SqliteStore, BlobStore]:
    """Run the fake_invoice_smoke experiment; return (db_path, store, blobs)."""
    db = str(tmp_path / "db.sqlite")
    store = SqliteStore(db)
    store.init_db()
    blobs = BlobStore(str(tmp_path / "blobs"))
    cache = RawResponseCache(store, blobs)
    exp = ExperimentConfig.load_yaml(
        str(root / "experiments" / "fake_invoice_smoke.yaml")
    )
    dataset = resolve_dataset(str(root), exp.dataset)
    task = resolve_task(str(root), exp.task)
    pipelines = [get_adapter(p.adapter)(p) for p in exp.pipelines]
    run = Run(
        run_id="r1",
        dataset_ref=exp.dataset,
        task_ref=exp.task,
        pipelines=exp.pipelines,
        scorers=exp.scorers,
        options=exp.options,
        status=RunStatus.RUNNING,
    )
    Executor(store, cache).run(run, dataset, task, pipelines, exp.scorers)
    return db, store, blobs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_scripted_sequence_proposal_and_reply(tmp_path):
    """Agent processes get_triage_queue → create_proposal → final text reply."""
    from ezpz.climb.agent import ClimbAgent
    from ezpz.climb.ledger import get_proposal

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    responses = [
        # Turn 1: model calls get_triage_queue
        _choice(tool_calls=[_tool_call("get_triage_queue", {"limit": 5}, "c1")]),
        # Turn 2: model calls create_proposal
        _choice(tool_calls=[_tool_call("create_proposal", {
            "fix_type": "gt_correction",
            "target": {"doc_id": "docX", "field": "invoice_number"},
            "patch": {
                "doc_id": "docX",
                "changes": [{
                    "field": "invoice_number",
                    "before": {"state": "present", "value": "INV-001"},
                    "after": {"state": "present", "value": "INV-002"},
                }],
            },
            "rationale": "Triage shows consensus says INV-002",
        }, "c2")]),
        # Turn 3: final text
        _choice(content="I created a proposal to correct the invoice number."),
    ]
    client = StubClient(*responses)
    agent = ClimbAgent(store, str(root), db, client=client)
    result = agent.chat("r1", None, "Investigate failures and propose a fix.")

    assert result["reply"] == "I created a proposal to correct the invoice number."
    assert len(result["proposal_ids"]) == 1
    assert result["turns"] == 3

    # Verify proposal in ledger: status=proposed, created_by=bot
    pid = result["proposal_ids"][0]
    p = get_proposal(store, pid)
    assert p.status == "proposed"
    assert p.created_by == "bot"
    assert p.run_id == "r1"
    assert p.fix_type == "gt_correction"


def test_agent_never_applies(tmp_path):
    """After any scripted run, the proposal must remain status='proposed'."""
    from ezpz.climb.agent import ClimbAgent
    from ezpz.climb.ledger import get_proposal

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    responses = [
        _choice(tool_calls=[_tool_call("create_proposal", {
            "fix_type": "gt_correction",
            "target": {"doc_id": "docX"},
            "patch": {
                "doc_id": "docX",
                "changes": [{
                    "field": "invoice_number",
                    "before": {"state": "present", "value": "INV-001"},
                    "after": {"state": "present", "value": "INV-002"},
                }],
            },
            "rationale": "test",
        }, "c1")]),
        _choice(content="Proposed."),
    ]
    client = StubClient(*responses)
    agent = ClimbAgent(store, str(root), db, client=client)
    result = agent.chat("r1", None, "Propose a fix.")

    pid = result["proposal_ids"][0]
    p = get_proposal(store, pid)
    # The agent MUST NOT have applied, approved, or transitioned the proposal
    assert p.status == "proposed"


def test_malformed_json_arguments_fed_back_no_crash(tmp_path):
    """Malformed tool call arguments (invalid JSON) → error fed back; loop continues."""
    from ezpz.climb.agent import ClimbAgent

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    bad_tc = SimpleNamespace(
        id="bad_call",
        function=SimpleNamespace(
            name="get_triage_queue",
            arguments="{not: valid json",
        ),
    )
    responses = [
        _choice(tool_calls=[bad_tc]),
        _choice(content="Recovered from error."),
    ]
    client = StubClient(*responses)
    agent = ClimbAgent(store, str(root), db, client=client)
    result = agent.chat("r1", None, "test")

    assert result["reply"] == "Recovered from error."
    assert result["proposal_ids"] == []


def test_invalid_patch_error_no_ledger_row(tmp_path):
    """Invalid patch for create_proposal → {"error": ...} fed back; no ledger row created."""
    from ezpz.climb.agent import ClimbAgent
    from ezpz.climb.ledger import list_proposals

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    responses = [
        # Patch is missing 'changes' — ledger will reject it
        _choice(tool_calls=[_tool_call("create_proposal", {
            "fix_type": "gt_correction",
            "target": {},
            "patch": {"doc_id": "docX"},  # missing 'changes'
            "rationale": "test",
        }, "c1")]),
        _choice(content="Understood, the patch was invalid."),
    ]
    client = StubClient(*responses)
    agent = ClimbAgent(store, str(root), db, client=client)
    result = agent.chat("r1", None, "Try an invalid patch.")

    # No proposal should have been created
    props = list_proposals(store, run_id="r1")
    assert len(props) == 0
    assert result["proposal_ids"] == []


def test_max_tool_rounds_stops_loop(tmp_path):
    """Loop stops after MAX_TOOL_ROUNDS when model always returns tool calls."""
    from ezpz.climb.agent import MAX_TOOL_ROUNDS, ClimbAgent

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    client = InfiniteToolClient("get_triage_queue")
    agent = ClimbAgent(store, str(root), db, client=client)
    result = agent.chat("r1", None, "Loop test.")

    assert client._calls == MAX_TOOL_ROUNDS
    assert result["turns"] == MAX_TOOL_ROUNDS
    assert "limit" in result["reply"].lower()


def test_tool_result_truncation(tmp_path, monkeypatch):
    """Tool result > TOOL_RESULT_MAX_BYTES is truncated with '...truncated' marker."""
    from ezpz.climb import tools as T
    from ezpz.climb.agent import TOOL_RESULT_MAX_BYTES, ClimbAgent

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    # Monkeypatch dispatch to return a huge payload
    big_data = {"items": ["x" * 200] * 100}  # ~20KB

    monkeypatch.setattr(T, "dispatch", lambda s, r, rid, name, args: big_data)

    captured: list[str] = []

    class CapturingClient:
        def __init__(self):
            self._calls = 0
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs):
            self._calls += 1
            if self._calls == 1:
                return _choice(tool_calls=[_tool_call("get_triage_queue", {}, "c1")])
            # Capture the tool result message from history
            for m in reversed(kwargs.get("messages", [])):
                if isinstance(m, dict) and m.get("role") == "tool":
                    captured.append(m.get("content", ""))
                    break
            return _choice(content="Done.")

    client = CapturingClient()
    agent = ClimbAgent(store, str(root), db, client=client)
    agent.chat("r1", None, "Get big result.")

    assert captured, "Expected a tool result message in history"
    tr = captured[0]
    assert len(tr.encode()) <= TOOL_RESULT_MAX_BYTES + 20  # +20 slack for marker chars
    assert "truncated" in tr


def test_history_cap_drops_tool_payloads_keeps_system(tmp_path):
    """After trimming, system message is intact and history respects the API pairing invariant.

    Uses the multi-tool-round shape:
      [user, asst(tc_a, tc_b), tool_a, tool_b, asst(tc_c), tool_c, asst_final]

    The OLD phase-1 implementation FAILS the pairing invariant by dropping tool messages
    while keeping their parent assistant(tool_calls) messages (orphaned tool_calls blocks).
    """
    from ezpz.climb.agent import MAX_HISTORY_MESSAGES, ClimbAgent, _LOCK, _SESSIONS

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    import uuid
    sid = uuid.uuid4().hex[:12]

    # Build a history well over the cap using multi-tool-round shape.
    # 7 turns * 7 messages/turn + 1 system = 50 seeded messages; chat adds 2 more = 52 total.
    msgs: list[dict] = [{"role": "system", "content": "You are a copilot."}]
    for i in range(7):
        msgs.append({"role": "user", "content": f"user msg {i}"})
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": f"ca{i}", "type": "function",
                 "function": {"name": "get_triage_queue", "arguments": "{}"}},
                {"id": f"cb{i}", "type": "function",
                 "function": {"name": "get_failures", "arguments": "{}"}},
            ],
        })
        msgs.append({"role": "tool", "tool_call_id": f"ca{i}", "content": f"triage {i}"})
        msgs.append({"role": "tool", "tool_call_id": f"cb{i}", "content": f"failures {i}"})
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"cc{i}", "type": "function",
                            "function": {"name": "get_doc_detail", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"cc{i}", "content": f"doc {i}"})
        msgs.append({"role": "assistant", "content": f"final {i}"})

    with _LOCK:
        _SESSIONS[sid] = {"messages": msgs, "run_id": "r1"}

    client = StubClient(_choice(content="Trimmed."))
    agent = ClimbAgent(store, str(root), db, client=client)
    agent.chat("r1", sid, "One more message.")

    with _LOCK:
        session = _SESSIONS.get(sid)

    assert session is not None
    messages = session["messages"]
    # (b) System message intact and first
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "You are a copilot."
    # (a) Cap respected (allow +5 for the newly added messages in this chat turn)
    assert len(messages) <= MAX_HISTORY_MESSAGES + 5
    # (d) Message after system is always a user message
    assert messages[1]["role"] == "user"
    # (c) Pairing invariant: every assistant(tool_calls) immediately followed by all its tool replies
    for idx, msg in enumerate(messages):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            expected_ids = {tc["id"] for tc in msg["tool_calls"]}
            remaining = messages[idx + 1:]
            tool_ids = set()
            for m in remaining:
                if m.get("role") == "tool":
                    tool_ids.add(m.get("tool_call_id"))
                else:
                    break
            assert expected_ids == tool_ids, (
                f"At idx {idx}: assistant tool_calls {expected_ids!r} not matched "
                f"by immediately following tool messages {tool_ids!r}"
            )


def test_session_continuity(tmp_path):
    """Same session_id shares history across calls — and history actually accumulates."""
    from ezpz.climb.agent import _LOCK, _SESSIONS, ClimbAgent

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    client = StubClient(
        _choice(content="First."),
        _choice(content="Second."),
    )
    agent = ClimbAgent(store, str(root), db, client=client)

    r1 = agent.chat("r1", None, "Hello.")
    sid = r1["session"]
    assert sid  # non-empty session id

    r2 = agent.chat("r1", sid, "Continue.")
    assert r2["session"] == sid  # same session returned

    # The second call's REQUEST must carry the first exchange (real accumulation,
    # not just an id round-trip)
    second_call_msgs = client._calls[1]["messages"]
    assert any(
        m.get("role") == "user" and m.get("content") == "Hello."
        for m in second_call_msgs
    )
    assert any(
        m.get("role") == "assistant" and m.get("content") == "First."
        for m in second_call_msgs
    )

    # Stored session history: system + user/assistant + user/assistant, in order
    with _LOCK:
        messages = list(_SESSIONS[sid]["messages"])
    assert [m["role"] for m in messages] == [
        "system", "user", "assistant", "user", "assistant",
    ]
    assert [m["content"] for m in messages[1:]] == [
        "Hello.", "First.", "Continue.", "Second.",
    ]


def test_concurrent_chats_same_session_no_lost_update(tmp_path):
    """Two threads chat() into the same session concurrently → both turns persist.

    The stub's FIRST create() blocks on an Event so the second thread arrives while
    the first is mid-call. Without per-session locking both threads snapshot the same
    history and the later write-back silently drops the earlier turn (last-writer-wins).
    """
    import threading as th
    import time
    import uuid

    from ezpz.climb.agent import _LOCK, _SESSIONS, ClimbAgent

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    started = th.Event()   # first create() reached
    release = th.Event()   # let the first create() return

    class SlowFirstClient:
        def __init__(self):
            self._n = 0
            self._mu = th.Lock()
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs):
            with self._mu:
                self._n += 1
                n = self._n
            if n == 1:
                started.set()
                release.wait(timeout=10)  # hold the first call open to force overlap
            return _choice(content=f"reply {n}")

    # Seed a shared session so both threads target the same id
    sid = uuid.uuid4().hex[:12]
    with _LOCK:
        _SESSIONS[sid] = {
            "messages": [{"role": "system", "content": "sys"}],
            "run_id": "r1",
        }

    client = SlowFirstClient()
    agent = ClimbAgent(store, str(root), db, client=client)
    errors: list[BaseException] = []

    def worker(msg: str) -> None:
        try:
            agent.chat("r1", sid, msg)
        except BaseException as exc:  # surface thread failures in the main thread
            errors.append(exc)

    t1 = th.Thread(target=worker, args=("first message",))
    t2 = th.Thread(target=worker, args=("second message",))
    t1.start()
    assert started.wait(timeout=10)  # t1 is inside the blocked API call
    t2.start()
    time.sleep(0.2)  # give t2 time to reach the contention point
    release.set()
    t1.join(timeout=15)
    t2.join(timeout=15)
    assert not errors, errors

    with _LOCK:
        messages = list(_SESSIONS[sid]["messages"])

    # BOTH conversations' turns present: system + 2 user + 2 assistant, no lost update
    assert messages[0]["role"] == "system"
    users = [m["content"] for m in messages if m["role"] == "user"]
    assistants = [m["content"] for m in messages if m["role"] == "assistant"]
    assert sorted(users) == ["first message", "second message"]
    assert sorted(assistants) == ["reply 1", "reply 2"]
    assert len(messages) == 5


def test_trim_tool_calls_pairing_invariant():
    """Turn-group trim: every assistant(tool_calls) is immediately followed by all its
    matching tool messages — no orphaned tool_calls blocks after trimming.

    Uses the multi-tool-round shape:
      [user, asst(tc_a, tc_b), tool(tc_a), tool(tc_b), asst(tc_c), tool(tc_c), asst_final]

    The OLD phase-1 implementation FAILS this invariant by dropping tool-role messages while
    keeping their parent assistant(tool_calls) messages.
    """
    from ezpz.climb.agent import MAX_HISTORY_MESSAGES, _trim_history

    # 8 turns of the multi-tool-round shape: 8 * 7 + 1 sys = 57 messages (17 over cap).
    msgs: list[dict] = [{"role": "system", "content": "sys"}]
    for i in range(8):
        msgs.append({"role": "user", "content": f"u{i}"})
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": f"tc{i}a", "type": "function",
                 "function": {"name": "get_triage_queue", "arguments": "{}"}},
                {"id": f"tc{i}b", "type": "function",
                 "function": {"name": "get_failures", "arguments": "{}"}},
            ],
        })
        msgs.append({"role": "tool", "tool_call_id": f"tc{i}a", "content": f"triage {i}"})
        msgs.append({"role": "tool", "tool_call_id": f"tc{i}b", "content": f"failures {i}"})
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"tc{i}c", "type": "function",
                            "function": {"name": "get_doc_detail", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"tc{i}c", "content": f"doc {i}"})
        msgs.append({"role": "assistant", "content": f"final {i}"})

    trimmed = _trim_history(msgs)

    # (a) Cap respected
    assert len(trimmed) <= MAX_HISTORY_MESSAGES, (
        f"Expected <= {MAX_HISTORY_MESSAGES}, got {len(trimmed)}"
    )

    # (b) System message intact and first
    assert trimmed[0]["role"] == "system"
    assert trimmed[0]["content"] == "sys"

    # (d) Message after system is always a user message (never an orphaned assistant head)
    assert len(trimmed) > 1
    assert trimmed[1]["role"] == "user", f"Expected user, got {trimmed[1]['role']!r}"

    # (c) Pairing invariant: every assistant(tool_calls) is immediately followed by
    # ALL its matching tool messages (no orphaned tool_calls blocks)
    for idx, msg in enumerate(trimmed):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            expected_ids = {tc["id"] for tc in msg["tool_calls"]}
            remaining = trimmed[idx + 1:]
            tool_ids = set()
            for m in remaining:
                if m.get("role") == "tool":
                    tool_ids.add(m.get("tool_call_id"))
                else:
                    break
            assert expected_ids == tool_ids, (
                f"At idx {idx}: assistant tool_calls {expected_ids!r} not matched "
                f"by immediately following tool messages {tool_ids!r}"
            )


def test_trim_single_oversized_group_keeps_newest_tail():
    """A SINGLE turn group exceeding MAX_HISTORY_MESSAGES must NOT collapse to [system].

    Plausible shape: 8 rounds x several parallel tool calls in one turn. The trim must
    keep the user message plus the NEWEST tail of the group, cutting only at API-valid
    boundaries (never stranding a tool message or a dangling tool_calls block).
    """
    from ezpz.climb.agent import MAX_HISTORY_MESSAGES, _trim_history

    # system + user + 24 x [assistant(tool_calls), tool] + final assistant = 53 messages
    msgs: list[dict] = [{"role": "system", "content": "sys"}]
    msgs.append({"role": "user", "content": "the one user turn"})
    for i in range(24):
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"c{i}", "type": "function",
                            "function": {"name": "get_triage_queue", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}"})
    msgs.append({"role": "assistant", "content": "the final answer"})
    assert len(msgs) > MAX_HISTORY_MESSAGES  # sanity: single group over cap

    trimmed = _trim_history(msgs)

    # Cap respected
    assert len(trimmed) <= MAX_HISTORY_MESSAGES
    # NOT wiped to [system] — system intact, then the user message survives
    assert len(trimmed) > 2, f"history collapsed to {[m['role'] for m in trimmed]}"
    assert trimmed[0]["role"] == "system"
    assert trimmed[0]["content"] == "sys"
    assert trimmed[1]["role"] == "user"
    assert trimmed[1]["content"] == "the one user turn"
    # Newest tail survives: the final assistant message is present (and last)
    assert trimmed[-1] == {"role": "assistant", "content": "the final answer"}
    # The newest tool block survives (cut drops the OLDEST part of the group)
    assert any(
        m.get("role") == "tool" and m.get("tool_call_id") == "c23" for m in trimmed
    )
    # Pairing invariant: every assistant(tool_calls) immediately followed by all its
    # tool replies; and no tool message appears without its parent assistant
    for idx, msg in enumerate(trimmed):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            expected_ids = {tc["id"] for tc in msg["tool_calls"]}
            tool_ids = set()
            for m in trimmed[idx + 1:]:
                if m.get("role") == "tool":
                    tool_ids.add(m.get("tool_call_id"))
                else:
                    break
            assert expected_ids == tool_ids
        if msg.get("role") == "tool":
            prev = trimmed[idx - 1]
            assert prev.get("role") == "tool" or (
                prev.get("role") == "assistant" and prev.get("tool_calls")
            ), f"stranded tool message at idx {idx}"


def test_unknown_session_id_creates_fresh(tmp_path):
    """Unknown session_id → new session (not the unknown id)."""
    from ezpz.climb.agent import ClimbAgent

    root = _project(tmp_path)
    db, store, blobs = _run_experiment(tmp_path, root)

    client = StubClient(_choice(content="Fresh."))
    agent = ClimbAgent(store, str(root), db, client=client)

    r = agent.chat("r1", "does-not-exist-xyz", "Hi.")
    assert r["session"] != "does-not-exist-xyz"


def test_missing_key_error_without_client(tmp_path, monkeypatch):
    """MissingKeyError raised when no client injected and OPENAI_API_KEY is absent."""
    from ezpz.climb.agent import ClimbAgent, MissingKeyError

    db = str(tmp_path / "db.sqlite")
    store = SqliteStore(db)
    store.init_db()
    root = tmp_path / "project"
    root.mkdir()

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    agent = ClimbAgent(store, str(root), db)
    with pytest.raises(MissingKeyError):
        agent.chat("r1", None, "test")
