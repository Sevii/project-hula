"""All fifteen rounds, decisive first choices, and offline browser parity."""

import json
import shutil
import subprocess
from dataclasses import asdict
from itertools import permutations
from pathlib import Path

import pytest

from arcade import GAMES, observe, play
from arcade.games import feedback

ROOT = Path(__file__).parent
EXAMPLES = {
    "crate": ("EN", "NESWSEEESEN", "SENWNEEENES"),
    "rail": ("GF", "BGF", "AGF"),
    "code": ("124", "342532", "412413"),
    "shell": ("B", "C", "D"),
    "forge": ("AC", "BCAC", "CBCA"),
}


def test_all_rounds_solvable():
    for game, paths in EXAMPLES.items():
        for stage, path in enumerate(paths):
            steps = iter(path)
            row = play(game, stage, lambda prompt, choices, seq=steps: next(seq))
            assert row["result"] == "won" and row["moves"] == path
            with pytest.raises(ValueError):
                observe(game, stage, path + path[-1])


def reachable(game, stage):
    """Each public state is Markov within a level. Preserve first action for tests."""
    todo = [""]
    seen = set()
    while todo:
        prefix = todo.pop()
        state = observe(game, stage, prefix)
        yield prefix, state
        key = (prefix[:1], state.prompt)
        if state.result or key in seen:
            continue
        seen.add(key)
        todo.extend(prefix + c for c in state.choices)


@pytest.mark.parametrize("game", ["crate", "rail", "shell", "forge"])
def test_twins_force_opposite_openings(game):
    first = []
    for stage in (1, 2):
        valid = {p[0] for p, s in reachable(game, stage) if s.result == "won"}
        assert len(valid) == 1
        first.append(valid.pop())
    assert first[0] != first[1]


def test_code_information():
    codes = ["".join(p) for p in permutations("12345", 3)]
    for stage, level in enumerate(GAMES["code"]["rounds"]):
        initial = observe("code", stage)
        assert level["secret"] not in initial.prompt
        candidates = [
            c
            for c in codes
            if all(
                feedback(g, c) == feedback(g, level["secret"]) for g in level["clues"]
            )
        ]
        assert len(candidates) == [1, 5, 4][stage]
        probe = EXAMPLES["code"][stage][:3]
        assert len({feedback(probe, c) for c in candidates}) == len(candidates)
        if stage == 1:
            # A valid information-seeking probe need not be a possible answer.
            assert all(
                len({feedback(p, c) for c in candidates}) < 5 for p in candidates
            )
    assert observe("code", 1, "12").choices == "345"
    with pytest.raises(ValueError):
        observe("code", 1, "11")


def test_traps_and_limits():
    assert observe("crate", 1, "E").result == "corner"
    assert observe("crate", 1, "W" * 11).result == "timeout"
    assert observe("rail", 1, "G").result == "collision"
    assert observe("rail", 1, "AA").result == "misroute"
    assert "Value 7 Target 38 Moves left 2" in observe("forge", 1, "BD").prompt
    with pytest.raises(ValueError):
        play("shell", 1, lambda *_: "AB")


@pytest.mark.skipif(not shutil.which("node"), reason="Browser parity needs Node")
def test_offline_replay():
    cases = []
    expected = []
    for game, spec in GAMES.items():
        for stage in range(len(spec["rounds"])):
            for prefix, state in reachable(game, stage):
                cases.append([game, stage, prefix])
                expected.append(asdict(state))
    script = "\n".join(
        (ROOT / name).read_text()
        for name in ("levels.js", "rules.js", "art.js", "shrew16.js")
    )
    script += """
    const assert = require("node:assert/strict");
    checkReplay(shrew16);
    assert.throws(() => checkReplay({...shrew16, episodes:shrew16.episodes.slice(1)}));
    assert.throws(() => observe("code", 1, "11"));
    assert.throws(() => observe("shell", 1, "AB"));
    const cases = JSON.parse(require("node:fs").readFileSync(0,"utf8"));
    console.log(JSON.stringify(cases.map(([game,stage,moves]) => {
      const s = observe(game,stage,moves);
      const art = draw[game]({...s, chosen:moves}, levels[game].rounds[stage], moves);
      assert(!/undefined|NaN/.test(art));
      return {prompt:s.prompt,choices:s.choices,result:s.result};
    })));
    """
    proc = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(proc.stdout) == expected
