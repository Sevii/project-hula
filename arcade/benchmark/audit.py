"""Check case identities, reserved examples, scoring range and solvability."""

from collections import Counter

from maze_loop_fuel.layouts import layout_id, pack, reserved
from shared.evaluation.maze import generate

from .. import GAMES, chance, expedition
from ..chance import catalog
from ..rl import islands, manifest
from . import puzzles
from .runner import _start
from .suite import CHECKSUM, TITLES, cases


def audit():
    seen = {g: puzzles.reserved(g) for g in GAMES}
    seen.update({g: catalog.reserved(g) for g in chance.NAMES})
    seen["maze"] = reserved()[0]
    seen["expedition"] = manifest.RESERVED.copy()
    counts = {}
    shell = Counter()
    for split in ("dev", "test"):
        rows = cases(split)
        counts[split] = dict(Counter(r["game"] for r in rows))
        for r in rows:
            game, tier, params = r["game"], r["tier"], r["params"]
            if game in GAMES:
                key = puzzles.key(game, params)
                if game == "code":
                    possible = puzzles.secrets(params)
                    if len(possible) != tier or not puzzles.probe(possible):
                        raise ValueError(f"Unsolvable clues in {r['id']}")
                else:
                    plan = puzzles.shortest(game, params)
                    if not plan or len(plan) != params.get("limit", 1):
                        raise ValueError(f"Incorrect move budget in {r['id']}")
                    if game == "shell":
                        shell[split, tier, plan] += 1
            elif game == "maze":
                board = generate(tier + 2, params["seed"], 0)
                key = layout_id(pack(board, "")[0])
                if board.start not in board.distances_to_goal():
                    raise ValueError("Unreachable goal")
            else:
                state = _start(game, tier, params)
                if game == "expedition":
                    key = islands.family(state.map)
                    if len(state.map) != tier + 2:
                        raise ValueError("Wrong island tier")
                    q = expedition.action_values(state)
                else:
                    key = catalog.family(state)
                    q = chance.action_values(state)
                if len(set(q.values())) < 2:
                    raise ValueError(f"Uninformative opening in {r['id']}")
            if key in seen[game]:
                raise ValueError(f"Repeated or reserved family in {r['id']}")
            seen[game].add(key)
    for tier in range(1, 6):
        if any(shell["test", tier, k] != 2 for k in "ABCD"):
            raise ValueError("Unbalanced test positions")
    return {"suite": CHECKSUM, "games": len(TITLES), "counts": counts}
