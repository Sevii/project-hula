"""Check the matched Mantis benchmark protocol without requiring checkpoints."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models

from scripts.eval_mantis_lua_pairs import score, select_pairs, summarize
from shared.queue.manifest import load_manifest


def test_lua_sample_is_balanced_and_order_independent(tmp_path):
    path = tmp_path / "pairs.jsonl"
    rows = [
        {"pair_id": f"{f}_{i}", "family": f, "a": {"answer": "1"}, "b": {"answer": "2"}}
        for f in ["state", "loop"]
        for i in range(4)
    ]

    def write(items):
        path.write_text("\n".join(json.dumps(row) for row in items))

    write(rows)
    chosen = select_pairs(path, 2)
    assert Counter(r["family"] for r in chosen) == {"state": 2, "loop": 2}
    write(reversed(rows))
    assert select_pairs(path, 2) == chosen
    with pytest.raises(ValueError, match="enough pairs"):
        select_pairs(path, 5)
    write(rows + [rows[0]])
    with pytest.raises(ValueError, match="Invalid pair"):
        select_pairs(path, 1)
    rows[0]["b"]["answer"] = " 1"
    write(rows)
    with pytest.raises(ValueError, match="Invalid pair"):
        select_pairs(path, 1)


def test_lua_pair_grades_require_eos_and_both_answers():
    tok = Tokenizer(models.WordLevel({"q": 0, "<|eos|>": 1, "2": 2, "3": 3}))
    outputs = iter([[2, 1], [2], [3, 1], [2, 1]])

    def generate(ids, *, max_new_tokens, cycles_answer, eos_id):
        assert ids.tolist() == [[0]]
        assert (max_new_tokens, cycles_answer, eos_id) == (12, 9, 1)
        return torch.tensor([next(outputs)])

    model = SimpleNamespace(generate_asymmetric=generate)
    hits = [score(model, tok, "cpu", 9, {"prompt": "q", "answer": v}) for v in ("2", "2", "3", "2")]
    assert hits == [True, False, True, True]
    result = summarize([sum(hits[:2]), sum(hits[2:])])
    assert result["paired_acc"] == 0.5 and result["single_acc"] == 0.75


def test_pilot_matches_raw_checkpoints_and_settings():
    manifest = load_manifest(Path("queues/mantis_prime_1b_benchmarks.yaml"))
    pilots = [job.cmd for job in manifest.jobs if job.cmd[2] == "shared.evaluation.math_lua"]
    assert len(pilots) == 2
    assert pilots[0][6:-1] == pilots[1][6:-1]
    assert all(cmd[5].endswith("/ckpt_final.pt") for cmd in pilots)
    assert all(cmd[cmd.index("--depth") + 1] == "9" for cmd in pilots)
    for job in manifest.jobs:
        cmd = job.cmd
        if "--checkpoints" in cmd:
            i = cmd.index("--checkpoints")
            assert set(cmd[i + 1 : i + 3]) == {run[5] for run in pilots}


def test_posttraining_jobs_match_prime_protocol():
    queues = Path("queues")
    prime = load_manifest(queues / "mantis_prime_1b_posttrain_benchmarks.yaml")
    jobs = [
        job
        for group in ("pilots", "benchmarks")
        for job in load_manifest(queues / f"mantis_hive_raptor_1b_posttrain_{group}.yaml").jobs
    ]
    assert len({job.artifact for job in jobs}) == len(jobs) == 12
    by_name = {job.name: job for job in jobs}
    for arch in ("mantis_hive", "mantis_raptor"):
        for reference in prime.jobs:
            job = by_name[reference.name.replace("mantis_prime", arch)]
            assert job.cmd == [part.replace("mantis_prime", arch) for part in reference.cmd]
            assert job.artifact == reference.artifact.replace("mantis_prime", arch)
            assert job.group == reference.group == "gpu"
