"""Check the M0.5 diagnostic scores without checkpoints or a GPU."""

import pytest

from scripts.diagnose_loop_fuel_math import (
    analyze,
    cues,
    start_metrics,
    summarize,
    trace_starts,
)


def example(last, answer):
    return {"trace": ["-3=12", f"{last}={answer}"], "answer": f" {answer}", "depth": 2}


@pytest.mark.parametrize(
    ("last", "answer", "edited_state", "edited_answer"),
    [("+5", 17, 13, 18), ("-5", 7, 13, 8), ("*3", 36, 13, 39), ("/3", 4, 15, 5)],
)
def test_cues_only_supply_intended_values(last, answer, edited_state, edited_answer):
    row = example(last, answer)
    prompts, implied = cues(row)
    assert prompts == {
        "last_op": f" {last}=",
        "prior_and_op": f" -3=12 -> {last}=",
        "edited_prior": f" -3={edited_state} -> {last}=",
        "copy": f" -3=12 -> {last}={answer} |",
    }
    assert implied == str(edited_answer)
    assert trace_starts(row) == {"first_sign": " -", "first_op": " -3="}
    row["prompt"] = "There were 15 books. They lost 3."
    assert trace_starts(row, include_initial=True)["initial_and_op"] == " +0=15 -> -3="


def test_answer_credit_does_not_imply_exact_trace():
    row = example("*3", 36)
    trace = " -3=13 -> *3=36 | 36"
    m = analyze(row, trace, trace, {})
    assert m["trace_allowed"] and m["last_state_repeated"]
    assert not m["direct"] and not m["exact_trace"] and m["first_error"] == "value"
    correct = analyze(row, " -3=12 -> *3=36 | 36", " -3=12 ->", {})
    assert correct["exact_trace"] and correct["trace_allowed"] and not correct["direct"]
    wrong_op = analyze(row, " +3=12 -> *3=36 | 36", " +3=12 ->", {})
    assert wrong_op["first_error"] == "operation"


def test_first_calculation_can_be_correct_even_if_model_stops_early():
    row = example("*3", 36)
    early = start_metrics(row, " +0=15 -> -3=", "12 | 12")
    assert early["first_step_correct"] and early["ends_after_first"]
    assert not early["trace_allowed"] and not early["exact_trace"]
    complete = start_metrics(row, " -", "3=12 -> *3=36 | 36")
    assert complete["first_step_correct"] and not complete["ends_after_first"]
    assert complete["trace_allowed"] and complete["exact_trace"]


def test_pair_credit_requires_both_answers_and_excludes_singles():
    first, second = example("*3", 36), example("*2", 24)
    a = analyze(first, " 36", " 36", {})
    b = analyze(second, " 24", " 24", {})
    repeated = analyze(second, " 36", " 36", {})
    summary = summarize([[a, b], [a, repeated], [b]])
    assert summary["n_rows"] == 5 and summary["n_pairs"] == 2
    assert summary["direct"] == 4 and summary["both_direct"] == 1
    assert summary["same_nonempty_prediction"] == 1
    assert summary["exact_numeric"] == 5 and summary["has_trace"] == 0
