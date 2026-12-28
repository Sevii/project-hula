"""Pilot training-only stock investigations through the real Hula context runner."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from random import Random

from scripts.loop_fuel.overlap import normalize, tokenizer
from scripts.loop_fuel.schema import (
    ROOT,
    TOKENIZER,
    TOKENIZER_SHA,
    check,
    digest,
    encode,
    fingerprint,
)
from scripts.run_m5_alignment_sft import _collate, _encode_pair
from shared.evaluation.context import bundle, runner
from shared.evaluation.context.sandbox import Runtime
from shared.evaluation.context.worlds import INTERFACES, prompt

VERSION = "tool_demonstrations_pilot_v1"
BUDGET = 2028
SEED = 241228
DEST = ROOT / "data/loop_fuel" / VERSION
DISCOVER = {
    "sqlite": "SELECT name, sql FROM sqlite_schema WHERE type='table' ORDER BY name",
    "bash": "ls",
    "lua": "return table.concat(ls(), '\\n')",
}


def fixtures(number):
    """Bind all interfaces and edits to one family before rendering."""
    tag = f"parcel_{number:04d}"
    group = f"{VERSION}/{tag}"
    rng = Random(f"{SEED}-{tag}")
    records = [[k, 1 + (k - 1) % 4, rng.randint(10, 90)] for k in range(1, 13)]
    field = "aisle" if number % 2 else "bin_id"
    key = rng.randint(1, 4)
    task = (
        f"How many units in total are recorded for {field} {key}? Return the integer."
    )
    for edit in bundle.EDITS:
        rows = [r.copy() for r in records]
        # Row key and the first row from the matching aisle coincide.
        if edit == "change":
            rows[key - 1][2] += 7
        if edit == "control":
            rows[key % 4][2] += 11
        value = sum(q for i, a, q in rows if (i if field == "bin_id" else a) == key)
        csv = "bin_id,aisle,units\n" + "".join(f"{i},{a},{q}\n" for i, a, q in rows)
        for track in INTERFACES:
            yield {
                "id": fingerprint([group, edit, track]),
                "group": group,
                "family": "parcel_" + field,
                "track": track,
                "edit": edit,
                "task": task,
                "answer": str(value),
                "tables": {tag: ["bin_id INTEGER, aisle INTEGER, units INTEGER", rows]},
                "files": {tag + ".csv": csv},
            }


def teacher(text, track):
    """Read the public transcript only. Never receive the fixture or its answer."""
    parts = text.split("\nTool\n")
    if len(parts) == 1:
        return "RUN\n" + DISCOVER[track]
    status, sep, observation = parts[-1].removesuffix("\nAssistant\n").partition("\n| ")
    check(
        status == "ok" and sep and "[truncated]" not in observation,
        "worker observation failed",
    )
    if len(parts) == 3:
        if track == "sqlite":
            result = json.loads(observation)
            check(
                not result["truncated"] and len(result["rows"]) == 1,
                "unexpected SQL result",
            )
            value = str(result["rows"][0][0])
        else:
            value = observation.strip()
        check(re.fullmatch("[0-9]+", value), "expected a number")
        return "FINAL\n" + value
    check(len(parts) == 2, "unexpected tool turn")
    field, key = re.search(r"recorded for (bin_id|aisle) ([1-4])\?", parts[0]).groups()
    if track == "sqlite":
        name = json.loads(observation)["rows"][0][0]
        check(re.fullmatch(r"parcel_\d{4}", name), "unexpected table")
        return f"RUN\nSELECT SUM(units) FROM {name} WHERE {field}={key}"
    filename = observation.strip()
    check(re.fullmatch(r"parcel_\d{4}\.csv", filename), "unexpected file")
    if track == "bash":
        col = 1 if field == "bin_id" else 2
        return (
            f"RUN\nawk -F, 'NR>1 && ${col}=={key} {{n+=$3}} END {{print n}}' {filename}"
        )
    column = "i" if field == "bin_id" else "a"
    return (
        f'RUN\nlocal n=0\nfor i,a,q in read("{filename}"):gmatch("(%d+),(%d+),(%d+)") do\n'
        f" if tonumber({column})=={key} then n=n+tonumber(q) end\nend\nreturn n"
    )


def demonstrate(case, tok, runtime):
    turns = []

    def policy(text, cap, is_tool):
        check(is_tool, "expected a tool")
        body = teacher(text, case["track"])
        size = len(runner.tokens(tok, body)) + 1
        check(size <= cap, "action cap exceeded")
        turns.append({"prompt": text, "completion": body})
        return {"text": body, "new_tokens": size, "stop": "eos"}

    result = runner.episode(case, policy, tok, BUDGET, runtime=runtime)
    check(
        result["success"] and result["attempts"] == 2 and len(turns) == 3,
        "incorrect demonstration",
    )
    for item, step in zip(turns, result["turns"], strict=True):
        check(
            bundle.fingerprint(item["prompt"]) == step["prompt_hash"],
            "wrong runner prefix",
        )
        check(
            len(runner.tokens(tok, item["prompt"])) == step["prompt_tokens"],
            "prefix length mismatch",
        )
    return turns


def encode_turn(tok, row):
    """Mask every prompt token, including all previous actions and observations."""
    eos = tok.token_to_id("<|eos|>")
    encoded = _encode_pair(tok, row["prompt"], row["completion"], eos, BUDGET)
    check(encoded is not None, "overlong turn")
    x, y, w, mask = encoded
    prefix = runner.tokens(tok, row["prompt"])
    check(
        x[: len(prefix)] == prefix and not any(w[: len(prefix) - 1]), "unmasked context"
    )
    check(
        [v for v, m in zip(y, mask, strict=True) if m]
        == runner.tokens(tok, row["completion"]) + [eos],
        "wrong loss targets",
    )
    return encoded


def disposable_step(tok, rows):
    """Check gradient flow through one SQL investigation on disposable weights."""
    import torch

    from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    cfg = MantisRaptorModelConfig(
        vocab_size=tok.get_vocab_size(),
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=4,
        d_expert=16,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=8,
        anchor_bottleneck=8,
        compare_rank=8,
        sinkhorn_iters=3,
    )
    model = MantisRaptorTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0)
    x, y, w, mask = _collate(
        [encode_turn(tok, r) for r in rows],
        tok.token_to_id("<|pad|>"),
        torch.device("cpu"),
    )
    check(torch.equal(w.bool(), mask), "padding contributes loss")
    before = model.tok_emb.weight.detach().clone()
    logits, _, _ = model(
        x, cycles=9, intra_doc_mask=False, use_flex_mask=False, track_load=False
    )
    loss = torch.nn.functional.cross_entropy(logits[mask], y[mask])
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    delta = float((model.tok_emb.weight.detach() - before).abs().max())
    check(delta > 0 and torch.isfinite(loss), "no finite update")
    return {
        "model": "reduced-width Raptor",
        "cycles": 9,
        "steps": 1,
        "saved_weights": False,
        "targets": int(mask.sum()),
        "loss": float(loss.detach()),
        "grad_norm": float(norm),
        "max_embedding_change": delta,
    }


def build(out, runtime):
    check(not out.exists(), "refusing to overwrite tool data")
    tok = tokenizer()
    meta, protected = bundle.load(ROOT / "data/eval/context_v1/trial", TOKENIZER)
    check(
        meta["roster"]
        == "c5d08cb8110d20e01a4d58e1d0e7630a462b3e91db1cc696618cc633767d95ec",
        "changed context roster",
    )
    forbidden = {normalize(prompt(c)) for c in protected if c["track"] in INTERFACES}
    images = runtime.probe(protected)
    rows = []
    index = []
    seen = {}
    first_sql = None
    for number in (0, 1):
        answers = {}
        for case in fixtures(number):
            check(normalize(prompt(case)) not in forbidden, "protected task")
            turns = demonstrate(case, tok, runtime)
            check(turns == demonstrate(case, tok, runtime), "live replay mismatch")
            track, edit = case["track"], case["edit"]
            answers[track, edit] = turns[-1]["completion"]
            if track == "sqlite" and first_sql is None:
                first_sql = turns
            for row in turns:
                encode_turn(tok, row)
                check(
                    seen.setdefault(row["prompt"], row["completion"])
                    == row["completion"],
                    "conflicting target",
                )
            index.append(
                {
                    "family": case["group"],
                    "track": track,
                    "edit": edit,
                    "case_sha256": bundle.fingerprint(case),
                    "start": len(rows),
                    "length": len(turns),
                }
            )
            rows.extend(turns)
        for edit in bundle.EDITS:
            check(len({answers[t, edit] for t in INTERFACES}) == 1, "tool disagreement")
        check(
            answers["sqlite", "base"]
            == answers["sqlite", "control"]
            != answers["sqlite", "change"],
            "bad intervention",
        )
    step = disposable_step(tok, first_sql)
    out.mkdir(exist_ok=False, parents=True)
    for filename, records in (("turns.jsonl", rows), ("index.jsonl", index)):
        with (out / filename).open("x") as stream:
            for r in records:
                print(encode(r), file=stream)
    result = {
        "version": VERSION,
        "seed": SEED,
        "stage": "sft_v1/tools",
        "source": "Hula synthetic parcel inventory",
        "workers": images,
        "runtime": runtime.runtime,
        "tokenizer_sha256": TOKENIZER_SHA,
        "renderer_sha256": digest(Path(runner.__file__)),
        "generator_sha256": digest(Path(__file__)),
        "excluded_context_roster": meta["roster"],
        "families": 2,
        "episodes": len(index),
        "by_track": dict(Counter(r["track"] for r in index)),
        "turns": len(rows),
        "distinct_prompts": len(seen),
        "replayed_episodes": len(index),
        "disposable_update": step,
        "files": {p.name: digest(p) for p in sorted(out.glob("*.jsonl"))},
    }
    (out / "manifest.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", choices=("docker", "podman"), default="podman")
    p.add_argument("--out", type=Path, default=DEST)
    args = p.parse_args()
    print(json.dumps(build(args.out, Runtime(args.runtime)), indent=2))
