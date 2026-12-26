"""M0.5 matched-panel word-math diagnosis. No model changes or training."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import load_model_from_ckpt
from models.trapdoor24.icot import _parse_final_answer_token
from scripts.eval_loop_fuel_bridge import RUN, bridge_inputs
from scripts.loop_fuel.overlap import tokenizer
from scripts.loop_fuel.schema import MATH, check, digest, sides
from scripts.prepare_icot_data import render_icot_target

CHECKPOINTS = {
    "teacher_cot": 1000,
    "phase2b_end": 3000,
    "final": 4000,
    "final_ema": 4000,
}


def cues(row):
    """Construct matched continuations. Only the copy control includes the last result."""
    trace = row["trace"]
    full, _ = render_icot_target(trace, row["answer"], 0)
    last, _ = render_icot_target(trace, row["answer"], len(trace) - 1)
    visible = full.rsplit("=", 1)[0] + "="
    hidden = last.rsplit("=", 1)[0] + "="
    prior, final_op = visible.rsplit(" -> ", 1)
    prefix, state = prior.rsplit("=", 1)
    sign, operand = final_op[0], int(final_op[1:-1])
    answer = int(row["answer"])
    # Perturb the penultimate register. For division, keep the quotient integral.
    delta = operand if sign == "/" else 1
    edit = prefix + "=" + str(int(state) + delta) + " -> " + final_op
    implied = answer + (operand if sign == "*" else 1)
    return {
        "last_op": hidden,
        "prior_and_op": visible,
        "edited_prior": edit,
        "copy": full,
    }, str(implied)


def analyze(row, raw, direct, probes):
    expected = row["answer"].strip()
    tokens = direct.split()
    got = tokens[0] if tokens and "->" not in direct and "|" not in direct else ""
    allowed = _parse_final_answer_token(raw)
    body, sep, _ = raw.strip().rpartition("|")
    steps = body.strip().split(" -> ") if sep else []
    gold = row["trace"]
    first_error = "none"
    for i, step in enumerate(gold):
        if i >= len(steps):
            first_error = "missing_step"
            break
        if steps[i] != step:
            first_error = (
                "value" if steps[i].split("=")[0] == step.split("=")[0] else "operation"
            )
            break
    if len(steps) > len(gold) and first_error == "none":
        first_error = "extra_step"
    return {
        "depth": row["depth"],
        "operation": gold[-1][0],
        "digits": len(expected),
        "trace_allowed": allowed == expected,
        "direct": got == expected,
        "exact_numeric": bool(re.fullmatch(r"[0-9]+", raw.strip())),
        "exact_answer": raw.strip() == expected,
        "has_trace": bool(sep),
        "exact_trace": steps == gold,
        "first_error": first_error,
        "last_state_repeated": bool(
            steps and allowed and steps[-1].split("=")[-1] == allowed
        ),
        "prediction": got,
        "starts_with_right_digit": got[:1] == expected[:1],
        **probes,
    }


def summarize(groups):
    rows = [r for g in groups for r in g]
    pairs = [g for g in groups if len(g) == 2]

    def hits(field):
        return sum(r[field] for r in rows)

    def breakdown(field):
        return {
            v: {
                "n": len(sub),
                "direct": sum(r["direct"] for r in sub),
                "trace_allowed": sum(r["trace_allowed"] for r in sub),
            }
            for v in sorted({r[field] for r in rows})
            if (sub := [r for r in rows if r[field] == v])
        }

    return {
        "n_rows": len(rows),
        "n_pairs": len(pairs),
        **{k: hits(k) for k, v in rows[0].items() if isinstance(v, bool)},
        "both_direct": sum(all(r["direct"] for r in p) for p in pairs),
        "both_trace_allowed": sum(all(r["trace_allowed"] for r in p) for p in pairs),
        "same_nonempty_prediction": sum(
            bool(a["prediction"]) and a["prediction"] == b["prediction"]
            for a, b in pairs
        ),
        "first_error": Counter(r["first_error"] for r in rows),
        "by_depth": breakdown("depth"),
        "by_last_operation": breakdown("operation"),
        "by_digits": breakdown("digits"),
    }


def continuation(model, tok, row):
    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    prompt = encode(row["prompt"])

    def generate(prefix, cap):
        x = torch.tensor([prompt + encode(prefix)], device="cuda")
        return model.generate_asymmetric(
            x, max_new_tokens=cap, r_burrow_answer=12, eos_id=tok.token_to_id("<|eos|>")
        )[0].tolist()

    return generate


def measure(model, tok, row, probe):
    generate = continuation(model, tok, row)

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True)

    # The M0 trace-allowed and direct protocols share a greedy prefix.
    ids = generate("", 48)
    controls = {}
    if probe:
        prefix, implied = cues(row)
        for key, text in prefix.items():
            gen = decode(generate(text, 6)).strip()
            match = re.match(r"([0-9]+)(?:\s|$)", gen)
            got = match[1] if match else ""
            controls[key] = got == row["answer"].strip()
            if key == "edited_prior":
                controls["follows_edit"] = got == implied
    return analyze(row, decode(ids), decode(ids[:8]), controls)


def trace_starts(row, include_initial=False):
    """Supply a sign or operation. Optionally restate the question's starting quantity."""
    operation = row["trace"][0].split("=")[0]
    starts = {"first_sign": " " + operation[0], "first_op": " " + operation + "="}
    if include_initial:
        initial = re.search(r"[1-9]\d*", row["prompt"].split(". ")[0])[0]
        starts["initial_and_op"] = f" +0={initial} ->" + starts["first_op"]
    return starts


def start_metrics(row, prefix, completion):
    # Exclude the supplied identity step. Score the first result even if the
    # model returns it immediately instead of continuing to the next step.
    raw = prefix.split(" ->")[-1] + completion
    result = analyze(row, raw, "", {})
    first = re.split(r"\s|\|", raw.strip(), maxsplit=1)[0]
    return {
        "n": 1,
        "first_step_correct": first == row["trace"][0],
        "ends_after_first": result["has_trace"] and "->" not in raw.split("|")[0],
        **{k: result[k] for k in ("has_trace", "trace_allowed", "exact_trace")},
    }


@torch.inference_mode()
def probe_starts(run, output, name):
    gate, _, holdout = bridge_inputs(run)
    checkpoint = run / f"ckpt_{name}.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    check(not output.exists(), f"refusing to overwrite {output}")
    model, state = load_model_from_ckpt(checkpoint, "cuda", kernel_backend="custom")
    check(state["step"] == CHECKPOINTS[name], "unexpected checkpoint step")
    del state
    tok = tokenizer()
    counts = {}
    for i, group in enumerate(holdout, 1):
        for row in sides(group):
            generate = continuation(model, tok, row)
            for key, prefix in trace_starts(row, name == "final_ema").items():
                completion = tok.decode(generate(prefix, 48), skip_special_tokens=True)
                counts.setdefault(key, Counter()).update(
                    start_metrics(row, prefix, completion)
                )
        if i % 50 == 0:
            print(i, counts, flush=True)
    report = {
        "checkpoint_sha256": digest(checkpoint),
        "val_sha256": gate["val_sha256"],
        "r_burrow": 12,
        "cues": counts,
    }
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


@torch.inference_mode()
def diagnose(run, output):
    gate, _, holdout = bridge_inputs(run)
    tok = tokenizer()
    output.parent.mkdir(parents=True, exist_ok=True)
    check(not output.exists(), f"refusing to overwrite {output}")
    partial = output.with_suffix(".partial")
    report = {"val_sha256": gate["val_sha256"], "r_burrow": 12, "checkpoints": {}}
    for name, step in CHECKPOINTS.items():
        path = run / f"ckpt_{name}.pt"
        model, state = load_model_from_ckpt(path, "cuda", kernel_backend="custom")
        check(state["step"] == step, "unexpected checkpoint step")
        del state
        groups = []
        for i, g in enumerate(holdout, 1):
            groups.append(
                [measure(model, tok, row, name == "final_ema") for row in sides(g)]
            )
            if i % 50 == 0:
                print(name, i, flush=True)
        del model
        full, monitor = summarize(groups), summarize(groups[:40])
        if name == "final_ema":
            check(
                full["direct"] / full["n_rows"] == gate["families"][MATH]["row_acc"],
                "M0 direct mismatch",
            )
            check(
                full["both_direct"] / full["n_pairs"]
                == gate["families"][MATH]["paired_acc"],
                "M0 pair mismatch",
            )
        if name == "teacher_cot":
            check(
                monitor["trace_allowed"] / monitor["n_rows"] == 0.60,
                "teacher slice mismatch",
            )
            teacher = groups
        if name == "final_ema":
            transitions = Counter()
            for left, right in zip(teacher, groups, strict=True):
                for a, b in zip(left, right, strict=True):
                    transitions[
                        f"teacher_{int(a['trace_allowed'])}_direct_{int(b['direct'])}"
                    ] += 1
            report["matched_rows"] = transitions
        report["checkpoints"][name] = {
            "step": step,
            "sha256": digest(path),
            "full": full,
            "monitor": monitor,
        }
        print(name, full, flush=True)
        partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--trace-starts",
        nargs="?",
        const="final_ema",
        choices=tuple(CHECKPOINTS),
        help="Run only the trace initiation controls on one saved checkpoint",
    )
    args = parser.parse_args()
    if args.trace_starts:
        output = (
            args.output or args.run / f"m05/start_controls_{args.trace_starts}.json"
        )
        probe_starts(args.run, output, args.trace_starts)
    else:
        diagnose(args.run, args.output or args.run / "m05/word_math.json")
