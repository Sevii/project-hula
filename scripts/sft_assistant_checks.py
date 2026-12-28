"""Conservative text checks for each turn in an assistant conversation."""

import re
from fractions import Fraction

from scripts import generate_assistant_sft as gen

SMALL = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
]
COUNT = r"(?:\d{1,4}|" + "|".join(SMALL) + r")"
LIMIT = re.compile(
    rf"\b(under|less than|fewer than|at most|no more than|exactly) ({COUNT}) words?\b|\b({COUNT}) words (?:maximum|or fewer|or less)\b",
    re.IGNORECASE,
)
WORDS = re.compile(r"\b\w+(?:[’'-]\w+)*\b")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
NUM = r"\d{1,9}(?:\.\d{1,6})?"
EQUATION = re.compile(
    rf"(?<![\d.,:/])({NUM})\s*([×*/÷+−-])\s*({NUM})\s*=\s*(-?{NUM})(?![\d%:,]|\.\d)"
)
QUOTE = r"""["'“‘]([^"'”’\n]{1,80})["'”’]"""


def number(value):
    return int(value) if value.isdigit() else SMALL.index(value.casefold())


def arithmetic(answer):
    """Only stand-alone binary equalities. Do not evaluate generated expressions."""
    for line in answer.splitlines():
        line = re.sub(r"[$€£](?=\d)", "", line)
        for m in EQUATION.finditer(line):
            before = line[: m.start()].rstrip()
            if before and before[-1] in "+-×÷*/−=^(.%":
                continue
            if re.match(r"\s*[+×÷*/−^%-]", line[m.end() :]):
                continue
            if re.match(
                r"\s*(?:remainder|rem\b|r\s*\d)", line[m.end() :], re.IGNORECASE
            ):
                continue
            a, b, c = map(Fraction, (m[1], m[3], m[4]))
            op = m[2]
            if op in "/÷" and b == 0:
                continue
            expected = (
                a + b
                if op == "+"
                else a - b
                if op in "−-"
                else a * b
                if op in "*×"
                else a / b
            )
            yield m[0], expected, c


def constraints(user, answer, flag, ran):
    text = user.casefold()
    lines = [line for line in answer.splitlines() if line.strip()]
    for m in LIMIT.finditer(user):
        ran.append("word_limit")
        n = number(m[2] or m[3])
        mode = (m[1] or "").casefold()
        strict = mode in ("under", "less than", "fewer than")
        per_line = re.search(r"\b(?:each|both lines)\b[^.?!]{0,65}$", text[: m.start()])
        units = lines if per_line else [answer]
        for unit in units:
            cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", unit, flags=re.MULTILINE)
            count = sum(bool(WORDS.search(w)) for w in cleaned.split())
            if count > n - strict or (mode == "exactly" and count != n):
                flag(
                    "review",
                    "word_limit",
                    f"{count} words against “{m[0]}”. Check scope and word boundaries.",
                )
                break
    for m in re.finditer(
        rf"\b(?:exactly |give me |write |as |use )({COUNT}) (lines|bullet points|bullets)\b",
        text,
    ):
        ran.append("list_size")
        n = number(m[1])
        count = (
            len(lines)
            if m[2] == "lines"
            else sum(bool(re.match(r"^\s*[-*•]\s+", line)) for line in lines)
        )
        if count != n:
            flag("review", "list_size", f"Found {count} {m[2]}, requested {n}.")
    for m in re.finditer(
        r"\b(start (?:your reply |the .*? )?with|include|use|(?:do|must) not (?:include|use)|avoid) (?:the (?:word|phrase) )?"
        + QUOTE,
        user,
        re.IGNORECASE,
    ):
        ran.append("literal_constraint")
        action = m[1].casefold()
        phrase = m[2].strip().rstrip(".,").casefold()
        if not phrase:
            continue
        negative = " not " in action or action == "avoid"
        present = bool(
            re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", answer.casefold())
        )
        if action.startswith("start"):
            present = answer.lstrip(" *#").casefold().startswith(phrase)
        if present == negative:
            flag("review", "literal_constraint", f"Check the instruction “{m[0]}”.")
    if "active voice" in text:
        ran.append("active_voice")
        match = re.search(
            r"\b(?:was|were|is|are|been|be)\s+(?:\w+ed|sent|held|led|done|made|written|given|taken)\b",
            answer,
            re.IGNORECASE,
        )
        if match:
            flag(
                "review",
                "passive_voice",
                f"Possible passive construction “{match[0]}” in active-voice rewrite.",
            )


def validate_assistant(record, check, flag, ran):
    messages = record["messages"]
    intent = record["primary_intent"]
    if check.get("requires_revision"):
        ran.append("requires_revision")
        if " ".join(messages[1]["content"].split()) == " ".join(
            messages[-1]["content"].split()
        ):
            flag("fail", "unchanged_followup", "The follow-up repeats the first reply.")
    if check.get("ordered_terms"):
        ran.append("ordered_terms")
        remaining = messages[-1]["content"].casefold()
        for term in check["ordered_terms"]:
            _, found, remaining = remaining.partition(term.casefold())
            if not found:
                flag(
                    "fail",
                    "ordered_terms",
                    "Required items are missing or out of order.",
                )
                break
    if check.get("shorter_than_first"):
        ran.append("shorter_than_first")
        if len(messages[-1]["content"].split()) >= len(messages[1]["content"].split()):
            flag(
                "fail",
                "shorter_than_first",
                "Revision must be shorter than the first reply.",
            )
    history = ""
    for i in range(0, len(messages), 2):
        user, answer = messages[i]["content"], messages[i + 1]["content"]
        final = i + 2 == len(messages)
        rules = check["checks"] if final else check.get("first_checks", {})
        if final:
            required = {
                "extraction": "exact",
                "json": "json_value",
                "clarification": "question",
            }.get(intent)
            if required and required not in rules:
                flag("grader", "missing_target", f"Missing {required} check.")
        if rules:
            ran.append("declared_rules")
            if "exact" in rules:
                ran.append("exact")
            if "json_value" in rules:
                ran.append("json")
        try:
            gen.check(answer, rules)
        except gen.Retry as exc:
            flag("fail", "declared_rule", f"Turn {i // 2 + 1} failed check ({exc}).")
        if intent not in {"json", "extraction"}:
            constraints(user, answer, flag, ran)
        history += "\n" + user
        if intent in {
            "rewrite",
            "summary",
            "uncertainty",
            "multi_turn",
            "constraints",
            "extraction",
            "json",
        }:
            ran.append("year_grounding")
            added = set(YEAR.findall(answer)) - set(YEAR.findall(history))
            if added:
                flag(
                    "review",
                    "new_year",
                    f"Turn {i // 2 + 1} adds a possible year ({', '.join(sorted(added))}).",
                )
        if i and re.search(r"\b(shorten|shorter|more concise)\b", user, re.IGNORECASE):
            ran.append("shortening")
            if len(answer.split()) >= len(messages[i - 1]["content"].split()):
                flag(
                    "review",
                    "not_shorter",
                    "Follow-up requested shortening but word count did not decrease.",
                )
        for expression, expected, actual in arithmetic(answer):
            ran.append("arithmetic")
            if expected != actual:
                flag(
                    "review",
                    "arithmetic",
                    f"Check {expression}. Left side evaluates to {expected}.",
                )
        history += "\n" + answer
    criterion = check["criterion"]
    if (
        intent == "json"
        and isinstance(rules.get("json_value"), list)
        and all(isinstance(x, str) for x in rules["json_value"])
        and re.search(r"key names|object keys", user, re.IGNORECASE)
    ):
        flag(
            "review",
            "json_shape",
            "A string array has no object keys. Check whether the requested output is clear.",
        )
    if intent in ("rewrite", "summary"):
        # Check clock times separately from plain numbers that can be paraphrased.
        clock = r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d\b"

        def clocks(s):
            return {
                str(int(x.split(":")[0])) + ":" + x.split(":")[1]
                for x in re.findall(clock, s)
            }

        ran.append("clock_grounding")
        added = clocks(answer) - clocks(user)
        # A source time plus an explicit duration can justify an added end time.
        durations = set()
        for m in re.finditer(rf"\b({COUNT}) (hours?|minutes?)\b", user, re.IGNORECASE):
            durations.add(number(m[1]) * (60 if m[2].lower().startswith("hour") else 1))
        for base in clocks(user):
            h, mins = map(int, base.split(":"))
            for duration in durations:
                end = (60 * h + mins + duration) % 1440
                added.discard(f"{end // 60}:{end % 60:02}")
        if added:
            flag(
                "review",
                "new_time",
                "Check added or converted clock time(s) " + ", ".join(sorted(added)),
            )
    if intent == "uncertainty" and re.search(r"\bonly if\b", answer, re.IGNORECASE):
        flag(
            "review",
            "exclusive_claim",
            "Check whether the prompt justifies the answer's necessary condition.",
        )
    if intent == "clarification":
        # A question echoing the user instead of requesting missing data is suspect.
        ran.append("clarification_overlap")
        clean = " ".join(WORDS.findall(answer.casefold()))
        if len(clean.split()) >= 4 and clean in " ".join(
            WORDS.findall(user.casefold())
        ):
            flag(
                "review",
                "echoed_question",
                "The question repeats a phrase from the user verbatim.",
            )
    if (
        intent == "extraction"
        and rules.get("exact")
        and re.search(r"\(or\b", criterion, re.IGNORECASE)
    ):
        flag(
            "grader",
            "alternate_exact",
            "The grading note offers an alternative but the exact check does not.",
        )
    if intent == "multi_turn" and not rules:
        # Surface probable first-turn-only notes, not a blanket failure for open responses.
        request = messages[-2]["content"]
        terms = set(re.findall(r"\b[a-z]{5,}\b", request.casefold())) - set(
            re.findall(r"\b[a-z]{5,}\b", messages[0]["content"].casefold())
        )
        terms -= {
            "please",
            "still",
            "given",
            "could",
            "would",
            "there",
            "instead",
            "first",
            "again",
            "answer",
            "which",
            "before",
            "after",
        }
        ran.append("followup_rubric")
        if (
            terms
            and not any(t in criterion.casefold() for t in terms)
            and not re.search(
                r"follow.up|second (?:reply|turn)|revis|updated|final (?:answer|reply)",
                criterion,
                re.IGNORECASE,
            )
        ):
            flag(
                "grader",
                "followup_rubric",
                "No final check or clear reference to the follow-up in the grading note.",
            )
