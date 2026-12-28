from collections import defaultdict

import pytest

from scripts.loop_fuel.schema import TOKENIZER
from scripts.tool_curriculum import DISCOVER, encode_turn, fixtures, teacher, tokenizer
from shared.evaluation.context import runner
from shared.evaluation.context.worlds import INTERFACES, prompt


@pytest.mark.parametrize("number", [0, 1])
def test_shared_training_fixture_edits(number):
    groups = defaultdict(list)
    for case in fixtures(number):
        groups[case["edit"]].append(case)
        assert (
            teacher(runner.render([("User", prompt(case))]), case["track"])
            == "RUN\n" + DISCOVER[case["track"]]
        )
    assert set(groups) == {"base", "change", "control"}
    for cases in groups.values():
        assert {c["track"] for c in cases} == set(INTERFACES)
        assert all(
            c["files"] == cases[0]["files"]
            and c["tables"] == cases[0]["tables"]
            and c["answer"] == cases[0]["answer"]
            for c in cases
        )
    assert (
        groups["control"][0]["answer"]
        == groups["base"][0]["answer"]
        != groups["change"][0]["answer"]
    )
    assert len({c["task"] for cases in groups.values() for c in cases}) == 1


def test_sql_teacher_reads_evidence_and_rejects_worker_failures():
    start = (
        "User\nHow many units are recorded for aisle 3?\nAssistant\nRUN\n"
        + DISCOVER["sqlite"]
    )
    observation = '\nTool\nok\n| {"rows":[["parcel_0001","schema"]],"truncated":false}\nAssistant\n'
    query = teacher(start + observation, "sqlite")
    assert query == "RUN\nSELECT SUM(units) FROM parcel_0001 WHERE aisle=3"
    for n in [19, 26]:
        text = (
            start
            + observation
            + query
            + '\nTool\nok\n| {"rows":[['
            + str(n)
            + ']],"truncated":false}\nAssistant\n'
        )
        assert teacher(text, "sqlite") == f"FINAL\n{n}"
    with pytest.raises(ValueError, match="worker observation"):
        teacher(start + "\nTool\nexit=1\n| failure\nAssistant\n", "sqlite")


def test_tool_turn_masks_history_and_observation():
    if not TOKENIZER.exists():
        pytest.skip("tokenizer absent")
    tok = tokenizer()
    row = {
        "prompt": "User\nFind the count\nAssistant\nRUN\nSELECT 3\nTool\nok\n| 3\nAssistant\n",
        "completion": "FINAL\n3",
    }
    x, y, w, mask = encode_turn(tok, row)
    n = len(runner.tokens(tok, row["prompt"]))
    assert all(v == 0 for v in w[: n - 1]) and all(w[n - 1 :])
    assert [k for k, v in zip(y, mask, strict=True) if v] == runner.tokens(
        tok, row["completion"]
    ) + [tok.token_to_id("<|eos|>")]
    assert len(x) == len(w)
