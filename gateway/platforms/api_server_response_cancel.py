"""Cancel a /v1/responses turn over HTTP — the stop button's last hop.

Fork patch #16 (2026-11-03; OWUI stop-hole analysis, Desktop hermes-stop-cancel-analysis.md).
Pressing stop in an OWUI Hermes chat stopped the CHAT but not the AGENT: the pipe's
SSE generator dies, the gateway's run is disconnect-immune (under session authority a
turn is a durable admission the session DRAIN executes; the SSE task is only an
observer), and the queued inputs behind it still delivered to the live agent minutes
later. The cancel machinery already exists (``POST /v1/runs/{run_id}/stop`` ->
``api_server_authority_runs.stop_run``) but it addresses turns by ADMISSION request_id,
and the /v1/responses lane never exposes one: keyless turns admit under a random uuid
(``session_api_turn.run_api_turn``), the response id is a different random id from a
different store, and the chatcmpl-style alias that would bind them lives in an
upstream-owned file (zero fork commits) - aliasing there is an upstream-function seam,
which this fork deliberately avoids. This module closes the gap the compaction patch
set the pattern for: fork-owned module + the two integration lines below.

INTEGRATION (3 lines in gateway/platforms/api_server.py, ship in git with this module):
    # near the other platform-module imports:
    from gateway.platforms import api_server_response_cancel as _resp_cancel
    # directly after the _compact routes.append(...):
    routes.append(("POST", "/v1/responses/{response_id}/cancel",
                   functools.partial(_resp_cancel.handle_cancel_response, self)))
    routes.append(("POST", "/v1/sessions/{session_key}/cancel",
                   functools.partial(_resp_cancel.handle_cancel_session, self)))

WIRE CONTRACT (v1):
    POST /v1/responses/{response_id}/cancel        (API key auth, like every route)
    POST /v1/responses/{response_id}/cancel?scope=queued   (queued rows only)
    POST /v1/sessions/{session_key}/cancel          (stop by DECLARED SESSION KEY - the
        boot-window stop: the pipe pressed stop before response.created reached it, so
        no response id exists client-side, yet the admission is already committed. The
        key is the exact X-Hermes-Session-Key value (incl. -gN), and only its bearer
        (the route's API key) can stop it. Unknown key = 404 session_not_found.)
    -> 200 {"object": "hermes.response.cancel", "response_id": str, "session_id": str,
            "scope": str, "settled": bool, "cancelled": [entry], "stopping": [entry],
            "already_settled": [entry]}
    entry = {"admission_id": str, "request_id": str, "from": "queued"|"started",
             "status": str}  (+"error": str when the authority refused one row)

SEMANTICS: SESSION-SCOPED, matching OpenCode's per-session interrupt. The response id
resolves its session via the durable response store (the ``in_progress`` snapshot is
persisted BEFORE ``response.created`` leaves, so even a turn still queued behind a busy
session resolves), and then EVERY active api admission on that session stops:
``queued`` rows are cancelled at the head of the FIFO (never delivered - the incident's
double "build A" copies die here) and the ``started`` row is interrupted through the
same generation-fenced authority path the desktop app's stop uses. ``stopping`` means
requested, not completed: the agent unwinds at its next checkpoint, so the response
may settle ``incomplete`` shortly after this 200. Idempotent: an already-settled (or
unknown-status) turn answers 200 with empty active lists; a response id the store never
saw is 404. Non-authority mode answers 409 - the legacy in-process lane still aborts
its agent on SSE hangup (``_write_sse_responses`` ConnectionReset path), so stop works
there by the pre-authority mechanism.

SCOPE: ``?scope=queued`` cancels only the queued rows and NEVER interrupts the
executing turn. The OWUI stall-watchdog abandons a queue-observer stream ~35 s after
its last event (~10 s 10 s keepalives do not count as activity for it) even though no
stop was pressed; the pipe then cancels its OWN parked input without killing the live
turn another row is still watching. The pipe uses the unscoped full stop whenever its
own leg saw real events (a genuine stop press on a streaming turn).

RISKS / honesty notes:
  1. Session granularity means collateral queued inputs on the SAME session stop too
     (raw-API consumers sharing a session key). Accepted: the OWUI pipe is that
     session's only keyed producer, and OpenCode stop has identical semantics.
  2. Rows are read then stopped one at a time; a drain race between the read and the
     stop is resolved INSIDE stop_run (queued->claimed falls through to interrupt), so
     no stop is silently lost. An authority refusal on one row is bucketed with
     ``error`` and does not fail the batch.
  3. ``cancelled`` covers outcome cancelled AND interrupted terminals (run_projection
     maps both); only ``stopping`` implies an agent still winding down.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_ACTIVE_ADMISSIONS_SQL = (
    "SELECT admission_id, request_id, status FROM session_admissions "
    "WHERE principal_id='api' AND target_session_id=? AND status IN ({}) "
    "ORDER BY seq")
_ALL_STATUSES = "'queued','started'"
_QUEUED_ONLY_STATUSES = "'queued'"


def active_api_admissions(authority: Any, session_id: str, queued_only: bool) -> list:
    """The session's not-yet-settled api admissions, oldest first (drain order).
    ``queued_only`` leaves the executing turn alone: a queue observer the OWUI
    stall-watchdog abandoned must retract its own pending input without stopping
    an agent its user never asked to stop."""
    with authority.db._read_ctx() as conn:
        return conn.execute(
            _ACTIVE_ADMISSIONS_SQL.format(_QUEUED_ONLY_STATUSES if queued_only else _ALL_STATUSES),
            (session_id,)).fetchall()


async def cancel_admissions(adapter_self: Any, rows: list) -> dict:
    """Stop each row through the shared authority path; one row's refusal never fails
    the batch (the caller sees it as ``already_settled`` + ``error``, and it stays loud
    in agent.log)."""
    from gateway.platforms.api_server_authority_runs import stop_run
    from persistence.core.errors import AuthorityRefusal as RuntimeStoreError

    cancelled: list[dict] = []
    stopping: list[dict] = []
    already_settled: list[dict] = []
    for row in rows:
        entry = {"admission_id": row["admission_id"], "request_id": row["request_id"],
                 "from": row["status"]}
        try:
            result = await stop_run(adapter_self, row["request_id"])
        except RuntimeStoreError as exc:
            entry["error"] = str(getattr(exc, "reason", exc))
            logger.warning("[api_server] response cancel: authority refused admission %s (%s)",
                           row["admission_id"], entry["error"])
            already_settled.append(entry)
            continue
        status = result.get("status") if isinstance(result, dict) else None
        entry["status"] = status or "unknown"
        if status == "stopping":
            stopping.append(entry)
        elif status in ("cancelled", "canceled", "interrupted"):
            cancelled.append(entry)
        else:
            # 'queued' (a claim flap stop_run already re-stopped) or a terminal outcome:
            # the row is settled as far as this request is concerned.
            already_settled.append(entry)
    # settled = nothing left executing. Cancelled rows are done; stopping rows are
    # the only outcome where an agent is still winding down.
    return {"settled": not stopping,
            "cancelled": cancelled, "stopping": stopping,
            "already_settled": already_settled}


async def handle_cancel_response(adapter_self: Any, request: Any) -> Any:
    """POST /v1/responses/{response_id}/cancel — see module docstring."""
    from aiohttp import web
    from gateway.platforms.api_server import _error_response

    auth_err = adapter_self._check_auth(request)
    if auth_err:
        return auth_err
    rid = request.match_info["response_id"]
    store = adapter_self._current_response_store()
    stored = store.get(rid)
    if stored is None:
        return _error_response(f"Response not found: {rid}", 404, code="response_not_found")
    session_id = stored.get("session_id")
    if not session_id:
        # A stored response with no session has nothing addressable to stop.
        return _error_response(f"Response {rid} carries no session id", 409,
                               code="cancel_not_supported")
    authority = getattr(adapter_self.gateway_runner, "session_authority", None)
    if authority is None:
        # Legacy in-process lane: SSE hangup already interrupts its agent there.
        return _error_response(
            "Run cancel is only supported under session authority", 409,
            code="cancel_not_supported")

    queued_only = request.query.get("scope") == "queued"
    rows = active_api_admissions(authority, session_id, queued_only)
    results = await cancel_admissions(adapter_self, rows)
    logger.info("[api_server] response cancel %s (session %s, scope=%s): %d cancelled, "
                "%d stopping, %d already settled", rid, session_id[:8],
                "queued" if queued_only else "all",
                len(results["cancelled"]), len(results["stopping"]),
                len(results["already_settled"]))
    return web.json_response({"object": "hermes.response.cancel",
                              "response_id": rid, "session_id": session_id,
                              "scope": "queued" if queued_only else "all", **results})


async def handle_cancel_session(adapter_self: Any, request: Any) -> Any:
    """POST /v1/sessions/{session_key}/cancel — the BOOT-WINDOW stop (patch #18).

    The OWUI pipe presses stop after its POST was admitted but before
    ``response.created`` was parsed, so no response id exists client-side. The one
    thing the pipe always holds is the session key it declared on that POST, and
    the just-cancelled send is the session's OLDEST active admission (its POST
    precedes everything else on the session). So the default cancels exactly one
    row, oldest first — a later message the user retyped after the stop queues
    behind it and is left alone. ``?scope=all`` is the blunt variant (every active
    row) for keyed clients that want the OpenCode-style full stop without ever
    having held a response id.

    Unknown/undeclared key -> 404 (the pipe treats that like "not committed yet"
    and retries once); session with nothing active -> 200 with empty buckets
    (the turn raced ahead and settled — the answer simply went unwatched)."""
    from aiohttp import web
    from gateway.platforms.api_server import _error_response

    auth_err = adapter_self._check_auth(request)
    if auth_err:
        return auth_err
    session_key = request.match_info["session_key"].strip()
    if not session_key:
        return _error_response("Session key required", 404, code="session_not_found")
    import asyncio
    session_id = await asyncio.to_thread(adapter_self._declared_conversation_session,
                                         session_key)
    if not session_id:
        return _error_response(f"No session bound to key: {session_key}", 404,
                               code="session_not_found")
    authority = getattr(adapter_self.gateway_runner, "session_authority", None)
    if authority is None:
        return _error_response(
            "Run cancel is only supported under session authority", 409,
            code="cancel_not_supported")

    all_rows = request.query.get("scope") == "all"
    rows = active_api_admissions(authority, session_id, queued_only=False)
    if not all_rows:
        rows = rows[:1]
    results = await cancel_admissions(adapter_self, rows)
    logger.info("[api_server] session cancel (key %s, session %s, scope=%s): "
                "%d cancelled, %d stopping, %d already settled",
                session_key, session_id[:8], "all" if all_rows else "first",
                len(results["cancelled"]), len(results["stopping"]),
                len(results["already_settled"]))
    return web.json_response({"object": "hermes.session.cancel",
                              "response_id": None, "session_key": session_key,
                              "session_id": session_id,
                              "scope": "all" if all_rows else "first", **results})
