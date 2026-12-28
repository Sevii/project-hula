"""Train-only public decisions for a separately labeled imitation experiment."""

import json
from collections import Counter, deque

from ..expedition import Expedition, action_values, outcomes
from .manifest import load


def examples(entries, *, brief=False):
    """Traverse all optimal branches. Label tied optima together without hidden IDs."""
    for entry in entries:
        if entry.split != "train":
            continue
        pending = deque([Expedition(entry.island, 0).start])
        seen = set()
        while pending:
            state = pending.popleft()
            if state in seen or state.done:
                continue
            seen.add(state)
            q = action_values(state)
            best = max(q.values())
            if best == 0:
                continue
            targets = "".join(a for a, v in q.items() if v == best)
            # Forced moves and all-tied choices have no action preference.
            if len(targets) < len(state.actions):
                yield (
                    entry.tier,
                    {
                        "text": state.brief() if brief else state.prompt(),
                        "actions": state.actions,
                        "optimal_actions": targets,
                    },
                )
            for action in targets:
                pending.extend(outcomes(state, action))


def export(path, out, *, brief=False):
    checksum, entries = load(path)
    out.mkdir(parents=True)
    counts = Counter()
    ties = Counter()
    with (out / "decisions.jsonl").open("x") as f:
        for tier, row in examples(entries, brief=brief):
            counts[tier] += 1
            ties[tier] += int(len(row["optimal_actions"]) > 1)
            print(json.dumps(row), file=f)
    report = {
        "manifest": checksum,
        "source": "train",
        "brief": brief,
        "examples": dict(counts),
        "multiple_optima": dict(ties),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
