"""One episode at a time. Policies receive only the rendered transcript and budget."""

from collections import Counter, defaultdict
from statistics import mean

from .bundle import EDITS, fingerprint
from .worlds import INTERFACES, prompt

ACTION_LIMIT = 8
FINAL_RESERVE = 64


def render(log):
    return "".join(f"{role}\n{text}\n" for role, text in log) + "Assistant\n"


def tokens(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def bounded(tok, text, limit):
    ids = tokens(tok, text)
    if len(ids) <= limit:
        return text
    suffix = "\n[truncated]"
    return (
        tok.decode(
            ids[: max(0, limit - len(tokens(tok, suffix)) - 1)],
            skip_special_tokens=False,
        )
        + suffix
    )


def episode(case, policy, tok, budget, runtime=None, fixed=False):
    log, turns = [], []
    track = case["track"]
    attempts = 0

    def generate(cap, minimum=1):
        text = render(log)
        size = len(tokens(tok, text))
        room = budget - size
        if room < minimum:
            return None
        allowed = min(cap, room)
        output = policy(text, allowed, track in INTERFACES)
        if not 0 <= output["new_tokens"] <= allowed:
            raise ValueError("Policy exceeded generation cap")
        turns.append(
            dict(
                prompt_hash=fingerprint(text), prompt_tokens=size, cap=allowed, **output
            )
        )
        log.append(("Assistant", output["text"]))
        return output["text"].strip()

    def finish(reason, success=False):
        return {
            "id": case["id"],
            "track": track,
            "family": case["family"],
            "group": case["group"],
            "edit": case["edit"],
            "success": success,
            "status": reason,
            "turns": turns,
            "attempts": attempts,
        }

    if track == "conversation":
        paths = case["paths"]
        start = 0
        resolved = True
        if fixed:
            start = len(paths[0]) - 1
            for q, a in paths[0][:start]:
                log.extend([("User", q), ("Assistant", a)])
        for i in range(start, len(paths[0])):
            log.append(("User", paths[0][i][0]))
            # The first decision selects the branch. Never insert a reference answer.
            for retry in range(2):
                response = generate(20)
                if response is None:
                    return finish("budget")
                matches = [
                    path
                    for path in paths
                    if response.casefold() == path[i][1].casefold()
                ]
                turns[-1]["correct"] = bool(matches)
                if matches:
                    paths = matches
                    break
                if retry == 0 and i < len(paths[0]) - 1:
                    log.append(
                        (
                            "User",
                            "Please reconsider. Reply with just the requested word or number.",
                        )
                    )
                else:
                    break
            if not matches and i == 0:
                return finish("unresolved_choice")
            resolved = resolved and bool(matches)
        # A correct final answer does not undo an unresolved earlier turn.
        return finish("correct" if resolved else "wrong", resolved)

    if track not in INTERFACES:
        log.append(("User", case["prompt"]))
        response = generate(8)
        if response is None:
            return finish("budget")
        correct = response.upper() == case["answer"]
        return finish("correct" if correct else "wrong", correct)

    log.append(("User", prompt(case)))
    malformed = 0
    while True:
        remaining = budget - len(tokens(tok, render(log)))
        final_only = attempts == ACTION_LIMIT or remaining < FINAL_RESERVE + 48
        if final_only:
            log.append(
                ("User", "Finish now. Reply FINAL then your answer on the next line.")
            )
        # Preserve space for the next observation, the final cue and the answer.
        response = generate(
            FINAL_RESERVE if final_only else min(128, remaining - FINAL_RESERVE - 40)
        )
        if response is None:
            return finish("budget")
        header, sep, body = response.partition("\n")
        body = body.strip()
        complete = turns[-1]["stop"] != "limit"
        if header == "FINAL" and sep and body and complete:
            correct = body.casefold() == case["answer"].casefold()
            return finish("correct" if correct else "wrong", correct)
        if final_only:
            return finish("attempt_limit" if attempts == ACTION_LIMIT else "budget")
        attempts += 1
        if header == "RUN" and body and complete:
            malformed = 0
            result = runtime.observe(case, body)
        else:
            malformed += 1
            if malformed == 2:
                return finish("invalid_format")
            result = (
                "Invalid format. First line RUN or FINAL, then content. End the turn."
            )
        space = budget - len(tokens(tok, render(log))) - FINAL_RESERVE - 32
        observation = bounded(tok, result, min(128, max(space, 12)))
        turns[-1]["observation"] = observation
        log.append(("Tool", observation))


def summarize(items):
    tracks = defaultdict(list)
    groups = defaultdict(dict)
    for item in items:
        tracks[item["track"]].append(item)
        if item["edit"] in EDITS:
            groups[item["track"], item["group"]][item["edit"]] = item["success"]
    report = {}
    for track, rows in sorted(tracks.items()):
        turns = [turn for row in rows for turn in row["turns"]]
        triples = [
            g for (t, _), g in groups.items() if t == track and set(g) == set(EDITS)
        ]
        report[track] = {
            "episodes": len(rows),
            "correct": sum(r["success"] for r in rows),
            "accuracy": mean(r["success"] for r in rows),
            "status": dict(Counter(r["status"] for r in rows)),
            "matched_groups": len(triples),
            "all_three": sum(all(g.values()) for g in triples),
            "prompt_tokens": sum(t["prompt_tokens"] for t in turns),
            "generated": sum(t["new_tokens"] for t in turns),
            "peak_context": max(
                (t["prompt_tokens"] + t["new_tokens"] for t in turns), default=0
            ),
            "attempts": sum(r["attempts"] for r in rows),
        }
        if track == "conversation":
            report[track]["final_correct"] = sum(
                r["status"] in {"correct", "wrong"} and r["turns"][-1]["correct"]
                for r in rows
            )
            report[track]["perfect"] = sum(
                bool(r["turns"])
                and r["success"]
                and all(t["correct"] for t in r["turns"])
                for r in rows
            )
    suites = {}
    for name, labels in (
        ("conversation", ("conversation",)),
        ("reading", ("books", "synthetic")),
        ("sandbox", INTERFACES),
    ):
        scores = [report[label]["accuracy"] for label in labels if label in report]
        if scores:
            suites[name] = mean(scores)
    return {
        "episodes": len(items),
        "correct": sum(r["success"] for r in items),
        "tracks": report,
        "suites": suites,
        "macro_accuracy": mean(suites.values()) if len(items) == 1000 else None,
    }
