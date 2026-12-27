"""Versioned train and evaluation rosters shared by both policy types."""

from collections import defaultdict
from random import Random

from scripts.loop_fuel.schema import check, digest, fingerprint
from shared.evaluation.maze import generate, suite

from ..layouts import layout_id, pack, reserved, unpack
from ..reuse import DEST, PARENT, SEED
from ..reuse.positions import rows, sample
from .environment import Start

BOARDS_SHA = "08ffce1cd6e29cb8d318206efb826d66e204010e3c7b9c9a3042be659d1cd3bf"
REWARDS_SHA = "a321915f82a242ddb5b52c902d1d28ef82b076255eb20f4a4469a2082d045849"
EVAL_SPLITS = ("fresh", "tiny", "val", "long", "control")


def _pairs(packed):
    return [Start(*unpack(data), paired=True) for pair in packed for data in pair]


def batch_id(starts):
    return fingerprint([pack(s.board, s.prefix) for s in starts])


class Roster:
    def __init__(self, pilot=PARENT, reuse=DEST):
        from ..evaluate import fresh

        self.pilot, self.reuse = pilot, reuse
        path = pilot / "boards.jsonl"
        check(digest(path) == BOARDS_SHA, "Expected the audited 1729 pilot boards")
        self.excluded = reserved()[0]
        self.holdout = defaultdict(list)
        self.train_ids = set()
        for record in rows(path):
            pair = record["boards"]
            self.excluded.update(layout_id(b[0]) for b in pair)
            if record["split"] == "train":
                self.train_ids.add(fingerprint(pair))
            else:
                self.holdout[record["split"]].append(pair)
        self.fresh = fresh(pilot, 128)
        self.excluded.update(layout_id(pack(b, "")[0]) for b in self.fresh)

    def training_pairs(self):
        path = self.reuse / "train/rewards.jsonl"
        if path.exists():
            check(digest(path) == REWARDS_SHA, "Unexpected Maze Reuse reward roster")
            pairs = [[item["board"] for item in pair] for pair in rows(path)]
        else:
            # Desktop snapshots may have only the audited pilot. Repeat the v1
            # sampler and the initial shuffle from reuse.build.tasks in memory.
            sampled = sample(self.pilot)["train"]
            Random(f"{SEED}-train").shuffle(sampled)
            pairs = [[pack(t.board, t.moves) for t in pair] for pair in sampled]
        ids = {fingerprint(pair) for pair in pairs}
        check(
            fingerprint(pairs) == "f9d7063a43fce0282da1ace05efff313",
            "Training starts or order differ from Maze Reuse v1",
        )
        check(
            len(ids) == len(pairs) == 600 and ids <= self.train_ids,
            "Expected 600 complete, distinct training pairs",
        )
        return pairs

    def schedule(self, *, steps, seed, batch_size, source):
        """Generate the entire schedule before sampling any policy. Batch units
        are whole games or pairs. Each group sees the same starts in the same order.
        """
        check(steps > 0 and batch_size > 0, "Empty schedule")
        check(source in ("games", "pairs", "mixed"), "Invalid training source")
        rng = Random(seed)
        used = self.excluded.copy()
        pairs = self.training_pairs() if source != "games" else []
        deck = []
        game_steps = (steps + 1) // 2 if source == "mixed" else steps
        batches = []
        for step in range(steps):
            if source == "pairs" or (source == "mixed" and step % 2):
                chosen = []
                for _ in range(batch_size):
                    if not deck:
                        deck = pairs.copy()
                        rng.shuffle(deck)
                    chosen.append(deck.pop())
                batches.append(_pairs(chosen))
                continue
            index = step // 2 if source == "mixed" else step
            size = 4 + (3 * index // game_steps)
            batch = []
            for _ in range(batch_size):
                for _ in range(10000):
                    board = generate(size, rng.getrandbits(48), rng.randrange(4))
                    key = layout_id(pack(board, "")[0])
                    if key not in used:
                        used.add(key)
                        batch.append(Start(board))
                        break
                else:
                    raise ValueError(f"Exhausted {size}x{size} layouts")
            batches.append(batch)
        return batches

    def evaluation(self, split, limit=None):
        check(split in EVAL_SPLITS, "Unknown evaluation split")
        check(limit is None or limit > 0, "Expected a positive evaluation limit")
        if split in ("fresh", "tiny"):
            games = self.fresh[:36] if split == "fresh" else suite()
            return [Start(b) for b in games[:limit]]
        return _pairs(self.holdout[split][:limit])
