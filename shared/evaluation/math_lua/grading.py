"""Pure text parsers and per-item grade dispatch. Free generation never sees a key."""

import re
from decimal import Decimal

from shared.benchmarks.sampling import strip_think, summarize_voting

from .suite import BBH, CHOICE_LABELS, CONSTANT, LUA

NUMBER = r"(?:[+-]?\$?|\$[+-])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
FINAL = re.compile(rf"(?:^|(?:####|\bthe answer is)\s*)({NUMBER})\.?$", re.IGNORECASE)
LOOSE = re.compile(rf"(?<![\w,.$+-])({NUMBER})(?!\w|[,.]\d)")
MARKER = re.compile(r"####|\bthe answer is\b", re.IGNORECASE)


def number(text):
    """Require a complete final answer and reject conflicting explicit claims."""
    if not text.strip():
        return None
    lines = text.strip().splitlines()
    if MARKER.search("\n".join(lines[:-1])) or len(MARKER.findall(lines[-1])) > 1:
        return None
    match = FINAL.search(lines[-1].strip())
    return decimal(match[1]) if match else None


def decimal(token):
    return Decimal(token.replace(",", "").replace("$", ""))


def choices(task):
    if task == BBH[0]:
        return ("True", "False")
    return (*CHOICE_LABELS, "(D)") if task.startswith("swap") else CHOICE_LABELS


def label(task, text, three_shot=False):
    if three_shot:
        parts = re.split(r"\bthe answer is\b", text, flags=re.IGNORECASE)
        if len(parts) < 2:
            return None
        text = parts[-1]
    value = text.strip().removesuffix(".").strip().upper()
    for choice in choices(task):
        if value in {choice.upper(), choice.strip("()")}:
            return choice
    return None


def grade(item, key, gen, *, sandbox=None, three_shot=False, strip_thinking=False):
    task = item["task"]
    raw_text = gen["completion"]
    text = strip_think(raw_text) if strip_thinking else raw_text
    failed = "limit" if gen["stop"] == "limit" else "empty" if not text.strip() else None
    if task in LUA or task == "lua_expression":
        if sandbox is None or not sandbox.info["available"]:
            return {"status": "unavailable", "correct": None, "valid": None}
        source = item["prompt"] + text
        if task == "lua_expression":
            source = item["prompt"] + "(" + text + ")\nend"
        status, passed = (failed, 0) if failed else sandbox.evaluate(source, key)
        available = status != "unavailable"
        return {
            "status": status,
            "correct": int(status == "pass") if available else None,
            "valid": int(status in {"pass", "assertion", "runtime"}) if available else None,
            "assertions": key["assertions"],
            "passed": passed if available else None,
        }

    target = key["answer"]
    extras = {}
    if task in BBH or task.startswith("swap"):
        parsed = None if failed else label(task, text, three_shot)
        if task in BBH:
            extras["constant"] = int(CONSTANT[task] == target)
            if not three_shot:
                scores = gen["choice_logp"]
                ranked = max(choices(task), key=scores.get)
                extras["rank_hit"] = int(ranked == target)
                if "option_order" in item:
                    extras.update(
                        source_id=item["source_id"], option_order=item["option_order"], ranked=ranked
                    )
    elif task == "gsm8k":
        target = Decimal(target)
        parsed = None if failed else number(text)
        matches = LOOSE.findall(text)
        extras["last_number_hit"] = int(bool(matches) and not failed and decimal(matches[-1]) == target)
    else:
        parsed = int(text) if not failed and re.fullmatch(r"[+-]?[0-9]+", text.strip()) else None
        target = int(target)
    correct = parsed == target
    status = failed or ("invalid" if parsed is None else "pass" if correct else "wrong")
    result = dict(
        status=status,
        correct=int(correct),
        valid=int(parsed is not None),
        prediction=str(parsed) if parsed is not None else None,
        **extras,
    )
    if gen.get("samples"):
        sample_outcomes = [
            grade(item, key, s, sandbox=sandbox, three_shot=three_shot, strip_thinking=strip_thinking)
            for s in gen["samples"]
        ]
        result.update(summarize_voting(sample_outcomes, ks=(4, 8)))
    return result
