"""Fork patch #15 — clarify_one (tools/clarify_one_tool.py).

Schema-shape guarantees (structurally single-question, no multi_select, 2-3
choices), the handler's validation battery, and delegation through the global
clarify core (qid/decoration/result wire shape ride the shared path).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.clarify_one_tool import CLARIFY_ONE_SCHEMA, clarify_one_tool


def _cb(seen):
    def callback(questions):
        seen.append(questions)
        answers = {}
        for q in questions:
            opts = q["choices_offered"]
            answers[q["qid"]] = opts[0] if opts else "custom answer"
        return {"answers": answers, "outcome": "submitted"}
    return callback


def test_schema_shape_is_structurally_single_question():
    props = CLARIFY_ONE_SCHEMA["parameters"]["properties"]
    assert set(props) == {"question", "choices", "choice_details"}
    assert CLARIFY_ONE_SCHEMA["parameters"]["required"] == ["question"]
    assert props["choices"]["minItems"] == 2 and props["choices"]["maxItems"] == 3
    assert props["choice_details"]["items"]["type"] == "string"
    assert "multi_select" not in json.dumps(CLARIFY_ONE_SCHEMA)
    assert CLARIFY_ONE_SCHEMA["parameters"]["properties"]["choices"]["items"]["type"] == "string"


def test_single_question_delegates_to_global_core():
    seen = []
    result = json.loads(clarify_one_tool("Which env?", ["staging", "prod"], callback=_cb(seen)))
    assert len(seen) == 1 and len(seen[0]) == 1 and seen[0][0]["qid"] == "q0"
    assert seen[0][0]["choices"][0] == "staging (Recommended)"  # decoration rides the core
    assert result["outcome"] == "submitted"
    assert result["responses"][0]["status"] == "answered"
    assert result["responses"][0]["user_response"] == "staging"


def test_open_ended_question_passes_without_choices():
    seen = []
    result = json.loads(clarify_one_tool("Any preferences?", None, callback=_cb(seen)))
    assert seen[0][0]["choices"] is None
    assert result["responses"][0]["status"] == "answered"
    assert result["responses"][0]["user_response"] == "custom answer"


def test_blank_and_oversize_questions_are_rejected():
    assert "non-empty" in clarify_one_tool("  ", ["a", "b"], callback=_cb([]))
    assert "500" in clarify_one_tool("q" * 501, ["a", "b"], callback=_cb([]))


def test_single_option_and_long_options_are_rejected():
    assert "not a decision" in clarify_one_tool("Pick?", ["only"], callback=_cb([]))
    assert "80 characters" in clarify_one_tool("Pick?", ["ok", "x" * 81], callback=_cb([]))


def test_missing_callback_reports_unavailable():
    assert "not available" in clarify_one_tool("Which env?", ["staging", "prod"])


# ---- choice_details (card option descriptions; validated, never core-bound) --

def test_aligned_choice_details_pass_and_core_stays_string_only():
    seen = []
    result = json.loads(clarify_one_tool(
        "Which color?", ["blue", "green"],
        choice_details=["the classic widget color", "matches the new casing spec"],
        callback=_cb(seen)))
    # The core receives EXACTLY what it did before: decorated string choices,
    # one question — desktop/CLI/messenger rendering cannot observe details.
    assert seen[0][0]["choices"] == ["blue (Recommended)", "green"]
    assert "choice_details" not in seen[0][0]
    assert result["outcome"] == "submitted"
    assert result["responses"][0]["user_response"] == "blue"


def test_details_without_choices_are_rejected():
    assert "no choices" in clarify_one_tool(
        "Any preferences?", None, choice_details=["nonsense"], callback=_cb([]))


def test_misaligned_details_are_rejected():
    assert "BY POSITION" in clarify_one_tool(
        "Pick?", ["a", "b", "c"], choice_details=["only one line"], callback=_cb([]))


def test_non_string_details_are_rejected():
    assert "array of strings" in clarify_one_tool(
        "Pick?", ["a", "b"], choice_details=[42], callback=_cb([]))


def test_oversize_details_are_rejected():
    assert "240" in clarify_one_tool(
        "Pick?", ["a", "b"],
        choice_details=["x" * 241, ""], callback=_cb([]))
