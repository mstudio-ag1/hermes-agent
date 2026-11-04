"""Fork tests for patch #17: api_turn_stop_copy (stop-honest boundary copy)."""
import sys, os
sys.path.insert(0, os.path.expanduser("~/.hermes/hermes-agent"))

from gateway.platforms.api_turn_stop_copy import (
    STOPPED_TURN_NOTICE, notice,
)
from agent.turn_failure_copy import FAILED_TURN_NOTICE, PARTIAL_FAILED_TURN_NOTICE

_USER = [{"role": "user", "content": "do a thing"}]
_TOOL = [{"role": "user", "content": "do a thing"},
         {"role": "assistant", "tool_calls": [{"id": "1"}]},
         {"role": "tool", "content": "ran"}]


def test_plain_failure_keeps_upstream_copy():
    # no interrupt markers at all -> byte-identical upstream copy
    assert notice(_USER, {"completed": False, "failed": True}) == FAILED_TURN_NOTICE


def test_system_cause_keeps_upstream_copy():
    # a NAMED system stop must not take the new copy (the restart boundary
    # replacement matches the exact upstream text later)
    r = {"completed": False, "interrupted": True, "interrupt_message": "Gateway restarting"}
    assert notice(_USER, r) == FAILED_TURN_NOTICE


def test_user_stop_gets_stopped_copy():
    r = {"completed": False, "interrupted": True, "interrupt_message": "Stop requested"}
    assert notice(_USER, r) == STOPPED_TURN_NOTICE


def test_user_stop_stamp_from_agent_survives_clear():
    class Agent:
        _stop_copy_cause = "Stop requested"
        _interrupt_message = None
    a = Agent()
    r = {"completed": False, "interrupted": True}  # exit owner cleared the standard slot
    assert notice(_USER, r, a) == STOPPED_TURN_NOTICE
    assert a._stop_copy_cause is None  # consumed once


def test_user_stop_with_tool_activity_warns_about_side_effects():
    r = {"completed": False, "interrupted": True, "interrupt_message": "Stop requested"}
    assert notice(_TOOL, r) == PARTIAL_FAILED_TURN_NOTICE


def test_garbage_inputs_fail_open():
    assert notice(None, None) == FAILED_TURN_NOTICE
    assert notice(_USER, "not-a-dict") == FAILED_TURN_NOTICE
