"""Fork patches #16 + #18 — response-scoped and session-key-scoped cancel over
HTTP (api_server_response_cancel.py).

Kept as a fork test file so a future ``hermes-full-update`` rebase flags it alongside
the integration anchors if upstream ever ships a responses-lane cancel (at which point
this patch should be dropped, not rebased). Pure unit level: the authority is a stub
whose ``db._read_ctx`` runs the module's SQL against in-memory sqlite, and
``api_server_authority_runs.stop_run`` is monkeypatched (the module resolves it by
attribute at call time, exactly like the upstream stop route does).
"""

import asyncio
import contextlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gateway.platforms.api_server_authority_runs as authority_runs
import gateway.platforms.api_server_response_cancel as rc
from persistence.core.errors import AuthorityRefusal as RuntimeStoreError

SESSION = "session-under-test"
OTHER = "some-other-session"


class _Store:
    def __init__(self, entries=None):
        self.entries = entries or {}

    def get(self, rid):
        return self.entries.get(rid)


class _DB:
    def __init__(self, conn):
        self.conn = conn

    def _read_ctx(self):
        return contextlib.nullcontext(self.conn)


class _Runner:
    def __init__(self, authority):
        self.session_authority = authority


class _Adapter:
    def __init__(self, store=None, authority=None, auth_err=None, keys=None):
        self._store = store if store is not None else _Store()
        self.gateway_runner = _Runner(authority)
        self._auth_err = auth_err
        self._keys = keys

    def _check_auth(self, request):
        return self._auth_err

    def _current_response_store(self):
        return self._store

    def _declared_conversation_session(self, key):
        return (self._keys or {}).get(key)


class _Request:
    def __init__(self, rid, query=None):
        self.match_info = {"response_id": rid}
        self.query = query or {}


class _SessionRequest:  # POST /v1/sessions/{session_key}/cancel
    def __init__(self, key, query=None):
        self.match_info = {"session_key": key}
        self.query = query or {}


def _conn(rows):
    """In-memory session_admissions carrying (status, principal, session) per row id."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE session_admissions (seq INTEGER PRIMARY KEY AUTOINCREMENT,"
                 " admission_id TEXT, request_id TEXT, principal_id TEXT,"
                 " target_session_id TEXT, status TEXT, outcome TEXT)")
    for admission_id, request_id, principal, session, status, outcome in rows:
        conn.execute("INSERT INTO session_admissions (admission_id, request_id, principal_id,"
                     " target_session_id, status, outcome) VALUES (?,?,?,?,?,?)",
                     (admission_id, request_id, principal, session, status, outcome))
    conn.commit()
    return conn


def _seed_authority(*rows):
    return type("A", (), {"db": _DB(_conn(list(rows)))})()


def _handler(adapter, rid):
    return asyncio.run(rc.handle_cancel_response(adapter, _Request(rid)))


def _body(response):
    return json.loads(response.body)


_STOPPED = []


async def _fake_stop_run_ok(adapter, run_id):
    _STOPPED.append(run_id)
    if run_id.startswith("q"):
        return {"run_id": run_id, "status": "cancelled"}  # run_projection after cancel_queued
    return {"run_id": run_id, "status": "stopping", "admission_id": "a-" + run_id}


def _with_stop_run(fn, rows):
    """Swap the shared authority stop path for one test, restore after (mirrors
    run_fork_tests' clean() discipline between cases)."""
    global _STOPPED
    _STOPPED = []
    saved = authority_runs.stop_run
    authority_runs.stop_run = fn
    try:
        return rows()
    finally:
        authority_runs.stop_run = saved


def _base_adapter(authority, rid="resp_x"):
    return _Adapter(store=_Store({rid: {"response": {}, "session_id": SESSION}}),
                    authority=authority)


def test_auth_error_passes_through():
    sentinel = object()
    adapter = _Adapter(authority=None, auth_err=sentinel)
    result = asyncio.run(rc.handle_cancel_response(adapter, _Request("resp_x")))
    assert result is sentinel


def test_unknown_response_is_404():
    adapter = _Adapter(authority=_seed_authority())
    resp = _handler(adapter, "resp_never_stored")
    assert resp.status == 404
    assert "response_not_found" in resp.body.decode()


def test_legacy_mode_is_409():
    adapter = _Adapter(store=_Store({"resp_x": {"session_id": SESSION}}), authority=None)
    resp = _handler(adapter, "resp_x")
    assert resp.status == 409
    assert "cancel_not_supported" in resp.body.decode()


def test_response_without_session_is_409():
    adapter = _Adapter(store=_Store({"resp_x": {"response": {}}}), authority=_seed_authority())
    resp = _handler(adapter, "resp_x")
    assert resp.status == 409
    assert "cancel_not_supported" in resp.body.decode()


def test_active_rows_stop_in_order_others_untouched():
    authority = _seed_authority(
        ("a-q1", "q1", "api", SESSION, "queued", None),
        ("a-s1", "s1", "api", SESSION, "started", None),
        ("a-t1", "t1", "api", SESSION, "terminal", "completed"),
        ("a-other", "z9", "api", OTHER, "queued", None),
        ("a-cron", "z8", "cron-owner", SESSION, "queued", None))

    def go():
        body = _body(_handler(_base_adapter(authority), "resp_x"))
        assert _STOPPED == ["q1", "s1"]  # drain order, settled/others never touched
        assert [e["request_id"] for e in body["cancelled"]] == ["q1"]
        assert [e["request_id"] for e in body["stopping"]] == ["s1"]
        assert body["already_settled"] == []
        assert body["settled"] is False  # an agent is still winding down
        assert body["session_id"] == SESSION and body["response_id"] == "resp_x"
        assert body["object"] == "hermes.response.cancel"
        assert body["scope"] == "all"
    _with_stop_run(_fake_stop_run_ok, go)


def test_queued_scope_never_touches_the_executing_row():
    authority = _seed_authority(
        ("a-q1", "q1", "api", SESSION, "queued", None),
        ("a-s1", "s1", "api", SESSION, "started", None))

    def go():
        resp = asyncio.run(rc.handle_cancel_response(
            _base_adapter(authority), _Request("resp_x", query={"scope": "queued"})))
        body = _body(resp)
        assert _STOPPED == ["q1"]  # the started row is not even offered
        assert body["scope"] == "queued"
        assert [e["request_id"] for e in body["cancelled"]] == ["q1"]
        assert body["stopping"] == []
        assert body["settled"] is True  # nothing of ours still runs
    _with_stop_run(_fake_stop_run_ok, go)


def test_nothing_active_is_settled_noop():
    authority = _seed_authority(("a-t1", "t1", "api", SESSION, "terminal", "completed"))
    body = _body(_handler(_base_adapter(authority), "resp_x"))
    assert body["settled"] is True
    assert body["cancelled"] == [] and body["stopping"] == []
    assert body["already_settled"] == []


def test_refused_row_is_contained_not_fatal():
    authority = _seed_authority(
        ("a-q1", "q1", "api", SESSION, "queued", None),
        ("a-s1", "s1", "api", SESSION, "started", None))

    async def flaky(adapter, run_id):
        if run_id == "q1":
            raise RuntimeStoreError("not_found")
        return await _fake_stop_run_ok(adapter, run_id)

    def go():
        body = _body(_handler(_base_adapter(authority), "resp_x"))
        refused = body["already_settled"]
        assert [e["request_id"] for e in refused] == ["q1"]
        assert refused[0]["error"] == "not_found"
        assert [e["request_id"] for e in body["stopping"]] == ["s1"]
        assert body["settled"] is False
    _with_stop_run(flaky, go)


def test_flap_statuses_land_in_already_settled():
    authority = _seed_authority(("a-s1", "s1", "api", SESSION, "started", None))

    async def flap(adapter, run_id):
        return {"run_id": run_id, "status": "completed"}

    def go():
        body = _body(_handler(_base_adapter(authority), "resp_x"))
        assert body["settled"] is True
        assert body["already_settled"][0]["status"] == "completed"
    _with_stop_run(flap, go)


# ---- fork patch #18: session-key-scoped stop (boot window) -------------------
# The pipe presses stop after POST-accepted-but-before-created, holding only the
# declared session key. The route stops that leg = the session's OLDEST active
# admission; anything the user retyped meanwhile queues behind it and survives.

KEY = "owui-abc123-g1"


def _keyed_adapter(authority, keys=None):
    return _Adapter(authority=authority, keys=keys if keys is not None else {KEY: SESSION})


def test_session_route_unknown_key_is_404():
    resp = asyncio.run(rc.handle_cancel_session(
        _keyed_adapter(_seed_authority(), keys={}), _SessionRequest(KEY)))
    assert resp.status == 404
    assert "session_not_found" in resp.body.decode()


def test_session_route_legacy_mode_is_409():
    resp = asyncio.run(rc.handle_cancel_session(
        _Adapter(authority=None, keys={KEY: SESSION}), _SessionRequest(KEY)))
    assert resp.status == 409
    assert "cancel_not_supported" in resp.body.decode()


def test_session_route_stops_oldest_row_only():
    authority = _seed_authority(
        ("a-s1", "s1", "api", SESSION, "started", None),          # the booting leg
        ("a-q2", "q2", "api", SESSION, "queued", None),           # retyped message
        ("a-t1", "t1", "api", SESSION, "terminal", "interrupted"))

    def go():
        resp = asyncio.run(rc.handle_cancel_session(
            _keyed_adapter(authority), _SessionRequest(KEY)))
        body = _body(resp)
        assert _STOPPED == ["s1"]  # exactly one row: the oldest, never the newer queue
        assert body["object"] == "hermes.session.cancel"
        assert body["scope"] == "first" and body["response_id"] is None
        assert body["session_id"] == SESSION and body["session_key"] == KEY
        assert [e["request_id"] for e in body["stopping"]] == ["s1"]
        assert body["settled"] is False
    _with_stop_run(_fake_stop_run_ok, go)


def test_session_route_scope_all_stops_every_active_row():
    authority = _seed_authority(
        ("a-s1", "s1", "api", SESSION, "started", None),
        ("a-q2", "q2", "api", SESSION, "queued", None))

    def go():
        resp = asyncio.run(rc.handle_cancel_session(
            _keyed_adapter(authority), _SessionRequest(KEY, query={"scope": "all"})))
        body = _body(resp)
        assert _STOPPED == ["s1", "q2"]
        assert body["scope"] == "all"
    _with_stop_run(_fake_stop_run_ok, go)


def test_session_route_nothing_active_is_empty_200():
    # The boot leg raced ahead and settled (or was never admitted): the pipe's
    # retry trigger is "all buckets empty", so the wire must say exactly that.
    authority = _seed_authority(("a-t1", "t1", "api", SESSION, "terminal", "completed"))
    resp = asyncio.run(rc.handle_cancel_session(
        _keyed_adapter(authority), _SessionRequest(KEY)))
    body = _body(resp)
    assert resp.status == 200 and body["settled"] is True
    assert body["cancelled"] == [] and body["stopping"] == [] and body["already_settled"] == []
