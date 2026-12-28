"""Development roster, control pairs, budget limits, replay and isolated interfaces."""

import base64
import hashlib
import json
import os
import re
import sqlite3

import pytest
from tokenizers import Tokenizer

from shared.evaluation.context import bundle, cli, runner, runs, worlds
from shared.evaluation.context.reading import reviewed_books
from shared.evaluation.context.sandbox import Runtime
from shared.evaluation.context.worker.database import query


@pytest.fixture(scope="module")
def tok():
    if not bundle.TOKENIZER.is_file():
        pytest.skip("Local Hula tokenizer required")
    return Tokenizer.from_file(str(bundle.TOKENIZER))


@pytest.fixture(scope="module")
def cases():
    return bundle.generate(1729, [])


def script(*lines):
    replies = iter(lines)

    def answer(text, cap, code):
        return {"text": next(replies), "new_tokens": 1, "stop": "eos"}

    return answer


def test_roster(cases, tok, tmp_path):
    path = tmp_path / "pack"
    manifest = bundle.build(path, 1729, bundle.TOKENIZER)
    assert manifest["roster"] == bundle.fingerprint(cases)
    meta, loaded = bundle.load(path, bundle.TOKENIZER)
    assert meta == manifest
    assert sum(meta["counts"].values()) == 1000
    assert len({c["group"] for c in cases}) == 240
    assert cli.audit(loaded, tok, 2028)["synthetic"] > 1500
    with pytest.raises(ValueError, match="fit"):
        cli.audit(loaded, tok, 1024)
    with pytest.raises(FileExistsError):
        bundle.build(path, 1729, bundle.TOKENIZER)
    f = path / "cases.jsonl"
    f.write_text(f.read_text().replace('"base"', '"modified"', 1))
    with pytest.raises(ValueError, match="digest"):
        bundle.load(path, bundle.TOKENIZER)


def test_every_branch(cases, tok):
    for c in cases:
        if c["track"] != "conversation":
            continue
        for path in c["paths"]:
            item = runner.episode(c, script(*(a for _, a in path)), tok, 2028)
            assert item["success"] and len(item["turns"]) == len(path)
            runs.replay(c, item, tok, 2028, False)
        assert runner.episode(c, script(path[-1][1]), tok, 2028, fixed=True)["success"]


def test_one_retry(cases, tok):
    case = next(c for c in cases if c["family"] == "workshop")
    correct = [a for _, a in case["paths"][1]]
    assert runner.episode(case, script("?", *correct), tok, 2028)["success"]
    assert (
        runner.episode(case, script("?", "?"), tok, 2028)["status"]
        == "unresolved_choice"
    )
    item = runner.episode(case, script(correct[0], "?", "?", *correct[2:]), tok, 2028)
    assert not item["success"] and item["turns"][-1]["correct"]


def test_tools_budget_and_feedback(cases, tok):
    case = next(c for c in cases if c["track"] == "bash")

    class Fake:
        def observe(self, c, body):
            assert body == "ls"
            return "ok\n" + ("long output " * 300)

    item = runner.episode(
        case, script("RUN\nls", "FINAL\n" + case["answer"]), tok, 2028, Fake()
    )
    assert item["success"]
    assert item["turns"][0]["observation"].endswith("[truncated]")
    assert runs.replay(case, item, tok, 2028, False) == item
    assert (
        runner.episode(case, script("?", "?"), tok, 2028)["status"] == "invalid_format"
    )
    assert runner.episode(case, script(), tok, 1)["status"] == "budget"

    def truncated(*args):
        return {"text": "RUN\nls", "new_tokens": 1, "stop": "limit"}

    assert runner.episode(case, truncated, tok, 2028)["attempts"] == 2


def test_review_packet(tmp_path):
    p = tmp_path / "book.jsonl"
    text = "The expedition returned on Tuesday."
    row = {
        "authoring_model": "Luna",
        "split": "dev",
        "passage": text,
        "passage_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "reviewer": "reader",
        "work": "Fixture",
        "edition": "1",
        "source": "local",
        "rights": "original",
        "stem": "Which day?",
        "options": ["Sun", "Mon", "Tue", "Wed", "Thu"],
        "answer": "C",
        "blind_answer": "C",
        "evidence": ["Tuesday"],
    }

    def write():
        p.write_text("".join(json.dumps(dict(row, id=str(i))) + "\n" for i in range(3)))

    write()
    assert bundle.validate(bundle.generate(1729, reviewed_books(p)))["books"] == 3
    row["blind_answer"] = "D"
    write()
    with pytest.raises(ValueError, match="review"):
        reviewed_books(p)


def test_replay_resume_and_comparison(cases, tok, tmp_path):
    output = tmp_path / "run"
    selected = [c for c in cases if c["track"] == "synthetic"][:3]
    cfg = {"bundle": {}, "context": 2028, "fixed": False}
    result = runs.run(
        output,
        selected,
        tok,
        cfg,
        script(*(c["answer"] for c in selected)),
        None,
        False,
    )
    assert result["correct"] == 3
    assert runs.run(output, selected, tok, cfg, script(), None, True) == result
    assert runs.verify(output, cases, tok, {}) == result
    with pytest.raises(ValueError, match="Resume"):
        runs.run(output, selected, tok, dict(cfg, context=4096), script(), None, True)
    f = next((output / "items").glob("*.json"))
    item = json.loads(f.read_text())
    item["success"] = False
    bundle.save(f, item)
    with pytest.raises(ValueError, match="Replay mismatch"):
        runs.verify(output, cases, tok, {})


def test_missing_checkpoints(tmp_path):
    with pytest.raises(ValueError, match="waiting"):
        runs.preflight({a: tmp_path / a for a in cli.ARCHES}, "hash", 2028)


def test_sql_fixtures(cases):
    db = sqlite3.connect(":memory:")
    for c in cases:
        if c["track"] != "sqlite":
            continue
        db.deserialize(base64.b64decode(worlds.payload(c)))
        family = c["family"]
        task = c["task"]
        number = re.search(r"\d+", task)[0]
        keys = re.findall(r"\b[A-Z]\b", task)
        if family == "count":
            sql = f"SELECT count(*) FROM inventory WHERE folder='batch{number}' AND filename LIKE '%.csv'"
        elif family == "retries":
            sql = f"SELECT count(DISTINCT a.request) FROM service_{number} a JOIN service_{number} b USING(request) WHERE a.status='timeout' AND b.status='ok' AND a.minute<b.minute"
        elif family == "join":
            sql = f"SELECT name FROM managers JOIN batch{number} USING(code) WHERE depot='{keys[0]}'"
        elif family == "balance":
            sql = f"SELECT sum(shipped-returned) FROM batch{number} WHERE depot IN ('{keys[0]}','{keys[1]}')"
        else:
            sql = f"SELECT shipped FROM batch{number} WHERE depot='{keys[0]}'"
        assert str(db.execute(sql).fetchone()[0]) == c["answer"]
    db.close()


def test_sql_guard():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE x(v)")
    assert query(db, "SELECT count(*) FROM x")["rows"] == [(0,)]
    for sql in [
        "DROP TABLE x",
        "ATTACH ':memory:' AS other",
        "INSERT INTO x VALUES(1)",
        "SELECT 1; SELECT 2",
    ]:
        with pytest.raises(sqlite3.Error):
            query(db, sql)


@pytest.mark.skipif(
    not os.environ.get("HULA_CONTEXT_RUNTIME"), reason="requires built images"
)
def test_containers(cases):
    runtime = Runtime(os.environ["HULA_CONTEXT_RUNTIME"])
    assert set(runtime.probe(cases)) == set(worlds.INTERFACES)
    samples = {c["track"]: c for c in cases if c["family"] == "count"}
    for lang, cmd in [
        ("sqlite", "DROP TABLE inventory"),
        ("lua", "return os.execute('true')"),
        ("bash", "test -w /"),
    ]:
        assert runtime.execute(samples[lang], cmd)[0] != "ok"
    for lang, case in samples.items():
        folder = re.search(r"batch[0-9]+", case["task"])[0]
        code = {
            "bash": f"ls {folder}/*.csv | wc -l",
            "lua": f"local n=0 for _,f in ipairs(ls()) do if f:match('^{folder}/.*%.csv$') then n=n+1 end end return n",
            "sqlite": f"SELECT count(*) FROM inventory WHERE folder='{folder}' AND filename LIKE '%.csv'",
        }[lang]
        status, text = runtime.execute(case, code)
        assert status == "ok", text
        assert (
            str(json.loads(text)["rows"][0][0] if lang == "sqlite" else text)
            == case["answer"]
        )


def test_queued_trial_matches_roster(cases):
    from pathlib import Path

    from shared.queue.manifest import load_manifest

    manifest = load_manifest(Path("queues/mantis_context_trial.yaml"))
    prep, trial = manifest.toposort_jobs()
    assert trial.depends_on == [prep.name]
    args = cli.parser().parse_args(trial.cmd[4:])
    assert args.expected_roster == bundle.fingerprint(cases)
    assert {str(getattr(args, arch)) for arch in cli.ARCHES}.issubset(
        trial.requires_paths
    )


def test_all_three_runs_use_same_episodes(monkeypatch, tmp_path, tok):
    # Exercise the coordinator without fabricating a trained checkpoint or calling a container.
    folder = tmp_path / "inputs"
    bundle.build(folder, 1729, bundle.TOKENIZER)
    out = tmp_path / "trial"
    path = folder / "manifest.json"
    args = cli.parser().parse_args(
        [
            "trial",
            "--bundle",
            str(folder),
            "--out",
            str(out),
            "--prime",
            str(path),
            "--hive",
            str(path),
            "--raptor",
            str(path),
        ]
    )
    monkeypatch.setattr(
        cli,
        "preflight",
        lambda paths, *_: {a: bundle.digest(p) for a, p in paths.items()},
    )

    class FakeRuntime:
        def __init__(self, *args):
            self.images = {}

        def probe(self, *args):
            pass

    monkeypatch.setattr(cli, "Runtime", FakeRuntime)
    monkeypatch.setattr(
        cli,
        "native",
        lambda *args: (
            lambda text, cap, code: {
                "text": "FINAL\nnone" if code else "?",
                "stop": "eos",
                "new_tokens": 3,
            }
        ),
    )
    report = cli.dispatch(args)
    assert list(report["results"]) == list(cli.ARCHES)
    for result in report["results"].values():
        assert result["episodes"] == 1000 and result["correct"] == 0
    ids = [
        json.loads((out / arch / "run.json").read_text())["ids"] for arch in cli.ARCHES
    ]
    assert ids[0] == ids[1] == ids[2]
    assert len(set(ids[0])) == 1000
