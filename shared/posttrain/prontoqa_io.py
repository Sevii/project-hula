"""Read held-out PrOntoQA examples for reference checks and validation."""

import json
from pathlib import Path

from shared.posttrain.verifiers.prontoqa import require


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def held_out(folder: Path):
    """Join by ID so file ordering cannot hide a missing or mismatched key."""
    keys = {}
    for key in rows(folder / "keys.jsonl"):
        pid = key["problem_id"]
        require("question" not in key and pid not in keys, "malformed or duplicate key")
        keys[pid] = key
    for prompt in rows(folder / "prompts.jsonl"):
        require(set(prompt) == {"problem_id", "question"}, "unexpected prompt fields")
        pid = prompt["problem_id"]
        require(pid in keys, "duplicate prompt or missing answer key")
        yield keys.pop(pid) | prompt
    require(not keys, "unmatched answer keys")
