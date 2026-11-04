"""Fork copy: an honest transcript boundary for a USER-STOPPED turn.

The api server's response-cancel route (api_server_response_cancel.py, fork
patch #16) interrupts through the durable authority, whose contract carries
no cause - so the turn settles interrupted and the shared failed-turn closer
would stamp the generic FAILED_TURN_NOTICE ("Your request was not processed.
Send it again..."). That copy is wrong twice over for a stop: the request WAS
processed (the agent worked until stopped), and the user must NOT resend -
the whole point of the stop+continue design is that the next message chains
from the cut-off turn and the agent resumes where it stopped.

The boundary row itself stays (display_kind=failed_turn): an open user-only
tail lets ``repair_message_sequence`` merge this request into an unrelated
future message (#107070); it is display-only and stripped before every
provider request, so the model never reads this copy either. A stopped turn
that streamed text already keeps the partial as its real boundary - this row
only appears when the stop landed before the first token, which is exactly
where OpenCode leaves its clean ``outcome: interrupted`` marker.

Integration (keep after hermes updates; grep "api_turn_stop_copy"):
  gateway/session_contract.py::            interrupt protocol gains message=None
  gateway/session_authority.py::           interrupt stamps agent._stop_copy_cause
  gateway/platforms/api_server_authority_runs.py:: stop_run names _INTERRUPT_REASON_STOP
  agent/conversation_loop.py::_hmwa_fork_notice + the boundary row's content call
  gateway/run_turn_persistence.py::_hmwa_failed_turn_notice consults notice()
"""

STOPPED_TURN_NOTICE = (
    "The user stopped this response mid-turn. The conversation continues from "
    "here; do not restart or resend - wait for the next message."
)

# Positive match only: the copy changes when the stop names itself as the
# user's Stop (gateway/run.py _INTERRUPT_REASON_STOP - used by /stop, the
# Desktop/TUI stop button, and the response-cancel route). Every other or
# unnamed cause keeps the upstream copy, so the restart path's later
# boundary replacement (which matches the exact upstream text) never misses.
_USER_STOP_REASONS = frozenset({"stop requested"})


def notice(turn_messages, result, agent=None):
    """The failed-turn boundary copy: STOPPED_TURN_NOTICE for a positively
    user-stopped turn, else the shared upstream copy unchanged."""
    from agent.turn_failure_copy import failed_turn_notice
    try:
        res = result if isinstance(result, dict) else {}
        cause = res.get("interrupt_message")
        if cause is None and agent is not None:
            # The authority stop stamps this attribute before clearing the
            # standard slot; consumed once, whichever closer reads first.
            cause = getattr(agent, "_stop_copy_cause", None)
            try:
                agent._stop_copy_cause = None
            except Exception:
                pass
        if cause is None and agent is not None and res.get("interrupted"):
            cause = getattr(agent, "_interrupt_message", None)
        if str(cause or "").strip().lower() in _USER_STOP_REASONS:
            from agent.turn_failure_copy import PARTIAL_FAILED_TURN_NOTICE
            for row in turn_messages or ():
                if isinstance(row, dict) and (
                        row.get("role") == "tool"
                        or (row.get("role") == "assistant" and row.get("tool_calls"))):
                    return PARTIAL_FAILED_TURN_NOTICE  # side effects may have run
            return STOPPED_TURN_NOTICE
    except Exception:
        pass
    return failed_turn_notice(turn_messages)
