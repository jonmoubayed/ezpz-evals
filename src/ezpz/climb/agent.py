"""Hill-climbing chat agent (M8d).

Thin OpenAI function-calling loop that investigates a run via read-only tools and
drafts proposals into the ledger.  The agent NEVER applies, approves, or transitions
proposals — that authority rests exclusively with the HTTP endpoints.

Lazy import pattern: the openai SDK is imported only when a real client is needed
(i.e., when no stub client was injected in the constructor). Tests inject a stub client
and never need the SDK installed.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from typing import Any, Optional

from ezpz.climb import tools as _tools
from ezpz.store.sqlite import SqliteStore

# Re-export for external callers who want TOOLS directly
TOOLS = _tools.TOOLS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "gpt-5.4-mini"
# Verified: https://developers.openai.com/api/docs/models (2026-07-01).
# gpt-5.4-mini is the docs' current default cost-efficient model with full
# function-calling support ($0.75/$4.50 per MTok, snapshot gpt-5.4-mini-2026-03-17).
# Overridable via EZPZ_CHAT_MODEL env var, then the `model` ctor arg.

MAX_TOOL_ROUNDS = 8
MAX_HISTORY_MESSAGES = 40
TOOL_RESULT_MAX_BYTES = 8192

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an eval-quality copilot for the ezpz evals harness. Your mission is to help \
a human investigator understand why an extraction run has failures and propose precise, \
evidence-backed fixes.

Ground rules:
1. Eval quality first. Before assuming the pipeline is wrong, check whether the \
ground truth itself is wrong. A pipeline that disagrees with GT but matches the \
document may have correct output.

2. Every claim cites tool evidence. Use get_triage_queue first, then get_failures, \
get_doc_detail, or read_doc_source. Do not speculate without data from a tool call.

3. ONE proposal per distinct issue. Never create duplicate proposals. Before \
proposing, check get_climb_history to see what was already tried.

4. Respect the three GT states: "present" (field has a value), "absent" (field \
explicitly should not exist — the __ABSENT__ sentinel), "not_labeled" (field was \
never labeled). These are fundamentally different. A correct null for an ABSENT \
field is correct output, not a missing value. Never confuse them.

5. Patches must match the documented shapes. Describe what you intend; if create_proposal \
returns an error, correct the patch and retry.

6. NEVER claim a fix was applied. Proposals await human approval. Your role ends at \
creating a well-justified proposal. The human decides whether to apply it.

7. Prefer checking the triage queue first — it identifies the highest-impact issues.
"""

# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class MissingKeyError(RuntimeError):
    """Raised when OPENAI_API_KEY is not set and no stub client was injected."""


# ---------------------------------------------------------------------------
# Module-level session store
# ---------------------------------------------------------------------------

_SESSIONS: dict[str, dict] = {}
_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# History cap helper
# ---------------------------------------------------------------------------


def _trim_history(messages: list[dict]) -> list[dict]:
    """Cap history at MAX_HISTORY_MESSAGES using turn-group trimming.

    A "turn group" is one user message plus all messages that follow until the
    next user message (the assistant/tool exchange of that turn).  The system
    message (role='system') is never dropped.  Oldest groups are dropped first.

    If after dropping all groups except the last one the cap is still exceeded
    (i.e. a single enormous group), messages are removed from the head of that
    group's body at API-valid boundaries only: never split mid-tool-call-block,
    never leave an assistant(tool_calls) message without all its tool replies.
    """
    if len(messages) <= MAX_HISTORY_MESSAGES:
        return messages

    # Separate the system message (always kept, always first).
    if messages and messages[0].get("role") == "system":
        prefix = [messages[0]]
        tail = list(messages[1:])
    else:
        prefix = []
        tail = list(messages)

    # Split tail into turn groups — each group starts with a user message.
    # Non-user messages that appear before the first user message are discarded
    # (shouldn't happen in a well-formed history, but guard defensively).
    groups: list[list[dict]] = []
    for msg in tail:
        if msg.get("role") == "user":
            groups.append([msg])
        elif groups:
            groups[-1].append(msg)

    # Drop the oldest groups (whole-group at a time) until under the cap.
    while groups and len(prefix) + sum(len(g) for g in groups) > MAX_HISTORY_MESSAGES:
        groups.pop(0)

    # If still over cap (a single oversized group remains), trim within it
    # at the earliest API-valid boundary that brings the total under the cap.
    if groups and len(prefix) + sum(len(g) for g in groups) > MAX_HISTORY_MESSAGES:
        group = groups[0]
        target_group_len = MAX_HISTORY_MESSAGES - len(prefix)

        user_msg = group[0]
        body = group[1:]  # assistant and tool messages after the initial user msg

        # Find positions in body[] that are valid starting points: after a complete
        # tool-calls block (all tool replies present) or after a final assistant msg.
        # Starting at index 0 (the first assistant message) is always valid.
        valid_starts = [0]
        i = 0
        while i < len(body):
            msg = body[i]
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                # Advance past all consecutive tool-reply messages for this block.
                j = i + 1
                while j < len(body) and body[j].get("role") == "tool":
                    j += 1
                valid_starts.append(j)  # after the complete block is a valid cut
                i = j
            else:
                i += 1

        # Find the smallest cut point cp (keep body[cp:]) such that the result fits.
        # total after cut = len(prefix) + 1 (user_msg) + len(body) - cp
        min_cp_needed = len(body) - (target_group_len - 1)
        best_cp = len(body)  # fallback: keep only the user message
        for cp in sorted(valid_starts):
            if cp >= min_cp_needed:
                best_cp = cp
                break

        groups[0] = [user_msg] + body[best_cp:]

    return prefix + [msg for g in groups for msg in g]


# ---------------------------------------------------------------------------
# ClimbAgent
# ---------------------------------------------------------------------------


class ClimbAgent:
    """Function-calling agent that investigates a run and drafts proposals.

    Parameters
    ----------
    store:
        Open SqliteStore for the project database.
    root:
        Project root directory (datasets/ + tasks/).
    db_path:
        Absolute path to the SQLite file (passed through to tool helpers that
        need to hand it off for background operations).
    model:
        Override the model. Falls back to EZPZ_CHAT_MODEL env var, then DEFAULT_MODEL.
    client:
        Injected OpenAI-compatible client (duck-typed: needs
        .chat.completions.create(**kwargs)).  When None, the SDK is imported
        lazily and OPENAI_API_KEY is checked at chat() time.
    """

    def __init__(
        self,
        store: SqliteStore,
        root: str,
        db_path: str,
        model: Optional[str] = None,
        client: Any = None,
    ) -> None:
        self._store = store
        self._root = root
        self._db_path = db_path
        self._model = model or os.environ.get("EZPZ_CHAT_MODEL") or DEFAULT_MODEL
        self._client_override = client  # None = lazy; any object = injected stub

    def _get_client(self) -> Any:
        """Return a ready-to-use client; raise MissingKeyError if key is absent."""
        if self._client_override is not None:
            return self._client_override
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise MissingKeyError(
                "OPENAI_API_KEY not set — chat disabled; triage and manual proposals still work"
            )
        from openai import OpenAI  # lazy import — SDK not required for tests

        return OpenAI(api_key=api_key)

    def chat(
        self,
        run_id: str,
        session_id: Optional[str],
        message: str,
    ) -> dict:
        """Process one user message and return the agent's reply.

        Parameters
        ----------
        run_id:
            The run being investigated.
        session_id:
            Existing session id, or None to start a new session.
        message:
            The user's message text.

        Returns
        -------
        dict with keys:
          session (str), reply (str), proposal_ids (list[str]), turns (int)
        """
        client = self._get_client()

        with _LOCK:
            # Resolve session: existing or new. _LOCK guards the _SESSIONS map only.
            if session_id and session_id in _SESSIONS:
                session = _SESSIONS[session_id]
                sid = session_id
            else:
                sid = uuid.uuid4().hex[:12]
                session = {
                    "messages": [{"role": "system", "content": SYSTEM_PROMPT}],
                    "run_id": run_id,
                    "lock": threading.Lock(),
                }
                _SESSIONS[sid] = session
            # Sessions seeded without a lock (e.g. by tests) get one here, under _LOCK
            session_lock = session.setdefault("lock", threading.Lock())

        # Hold the per-session lock from snapshot through write-back so concurrent
        # chats on the SAME session serialize (no lost update); different sessions
        # stay parallel.
        with session_lock:
            messages = list(session["messages"])
            messages.append({"role": "user", "content": message})
            reply, proposal_ids, turns = self._loop(client, run_id, messages)
            session["messages"] = _trim_history(messages)

        return {
            "session": sid,
            "reply": reply,
            "proposal_ids": proposal_ids,
            "turns": turns,
        }

    def _loop(
        self,
        client: Any,
        run_id: str,
        messages: list[dict],
    ) -> tuple[str, list[str], int]:
        """Run the tool-calling loop, mutating `messages` in place.

        Returns (reply, proposal_ids, turns).
        """
        proposal_ids: list[str] = []
        turns = 0

        for _ in range(MAX_TOOL_ROUNDS):
            turns += 1
            response = client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=TOOLS,
                temperature=0,
            )
            msg = response.choices[0].message

            if not msg.tool_calls:
                # Final text response
                reply = msg.content or ""
                messages.append({"role": "assistant", "content": reply})
                break

            # Append the assistant's tool-requesting message to history
            tc_dicts = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
            messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": tc_dicts,
            })

            # Execute each tool call
            for tc in msg.tool_calls:
                # Parse arguments (malformed JSON → error payload back to model)
                try:
                    args = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, ValueError) as exc:
                    result = {"error": f"invalid JSON in tool arguments: {exc}"}
                else:
                    result = _tools.dispatch(
                        self._store,
                        self._root,
                        run_id,
                        tc.function.name,
                        args,
                    )
                    # Track any proposal successfully created
                    if (
                        tc.function.name == "create_proposal"
                        and isinstance(result, dict)
                        and "error" not in result
                        and "proposal_id" in result
                    ):
                        proposal_ids.append(result["proposal_id"])

                # Serialise result; truncate to TOOL_RESULT_MAX_BYTES
                raw = json.dumps(result, default=str)
                encoded = raw.encode()
                if len(encoded) > TOOL_RESULT_MAX_BYTES:
                    truncated = encoded[:TOOL_RESULT_MAX_BYTES].decode(errors="replace")
                    tool_content = truncated + "...truncated"
                else:
                    tool_content = raw

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_content,
                })
        else:
            # MAX_TOOL_ROUNDS reached without a final text response
            # Use whatever content the last assistant message had (may be None)
            reply = (getattr(msg, "content", None) or "")
            if reply:
                reply += " [tool round limit reached]"
            else:
                reply = "[tool round limit reached — stopping]"

        return reply, proposal_ids, turns
