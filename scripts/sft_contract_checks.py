"""Additional offline review signals for mismatches between requests, examples and tests."""

import calendar
import re
from datetime import date
from decimal import Decimal

from scripts import generate_lua_sft as lua
from scripts.sft_assistant_checks import COUNT, number


def lua_faults(request, source):
    """Construct faults only for recognizable reference patterns with explicit contracts."""
    if re.search(r"\btruthy\b", request, re.IGNORECASE):
        changed = re.sub(
            r"\bif (\w+\([^()\n]*\)) then", r"if \1 == true then", source, count=1
        )
        if changed != source:
            yield (
                "truthy_predicate",
                changed,
                "Tests accept treating only boolean true as truthy. Try zero or the empty string.",
            )
    if re.search(r"\bnew table\b", request, re.IGNORECASE):
        match = re.search(
            r"function\s+\w+\((\w+)\)\s+local (\w+) = (\{\})\s+for\b", source
        )
        if match and re.search(
            r"\breturn\s+" + re.escape(match[2]) + r"\s+end\s*$", source
        ):
            changed = source[: match.start(3)] + match[1] + source[match.end(3) :]
            yield (
                "aliased_result",
                changed,
                "Tests accept reusing the input as the output. Check identity and mutation.",
            )


def lua_contracts(record, check, wasm, flag, ran):
    kind = record["id"][0]
    user, answer = (m["content"] for m in record["messages"])
    request = re.sub(r"```.*?```", " ", user, flags=re.DOTALL).lower()
    tests = check.get("tests", "")
    ran.append("lua_contract")
    if (
        kind == "C"
        and re.search(
            r"(?:mapping|maps) [^.]*? to (?:\w+ )?(?:names|strings|numbers|integers)\b",
            request,
        )
        and re.search(r"\b(?:entry|value|record)(?:'s|’s|\.)\s*\w+", request)
    ):
        flag(
            "review",
            "scalar_record",
            "The mapping describes scalar values but the requested operation uses record fields.",
        )
    if (
        kind == "E"
        and "callback" in request
        and re.search(r"function\s*\(\w+\s*,\s*\w+", tests)
        and not re.search(
            r"\b(?:receiv\w*|arguments?|parameters?|with each)\b|\w+\(\w+,(?:\s*\w+,)*\s*\w+\)",
            request,
        )
    ):
        flag(
            "review",
            "callback_contract",
            "A private callback consumes multiple arguments. State what they are and their order.",
        )
    for fields in re.findall(r"\binteger\s+([\w`, ]{1,90}?)\s+fields?\b", request):
        if re.search(r"\b(?:each|with|table|has|is|a|an)\b", fields):
            continue
        for field in re.findall(r"\b[a-z_]\w*\b", fields):
            if field != "and" and re.search(
                r"\b" + field + r"""\s*=\s*["']""", tests, re.IGNORECASE
            ):
                flag(
                    "review",
                    "field_type",
                    f"The prompt lists {field} as an integer but the fixture supplies a string.",
                )
    if kind == "X" and "pcall(" in user and re.search(r"\berror\s*\(", user):
        state, out = lua.run_lua(lua.fenced(user), wasm)
        ran.append("pcall_output")
        if (
            state == "ok"
            and re.search(r"false\s+[^\n]*?:\d+: ", out)
            and re.search(r"\b(?:message|string)\b", answer, re.IGNORECASE)
            and not re.search(
                r"\b(?:line|location|prefix\w*|ends? (?:in|with)|source)\b|:\d+:",
                answer,
                re.IGNORECASE,
            )
        ):
            flag(
                "review",
                "error_location",
                "The protected call prints a location-prefixed error. Check whether the answer implies only the bare message.",
            )
    if kind == "T":
        for rule, faulty, reason in lua_faults(request, check["reference"]):
            ran.append(rule)
            state, _ = lua.run_lua(faulty + "\n" + answer, wasm)
            if state == "ok":
                flag("review", rule, reason, faulty)
            elif state == "syntax":
                flag(
                    "grader",
                    "invalid_probe",
                    f"The {rule} substitution failed to compile.",
                )
    if kind not in "IFE":
        return
    code = (
        lua.fenced(answer)
        if lua.answer_format(record["id"]) == "sentence_and_code"
        else answer
    )
    signature = re.search(r"\bfunction\s+(\w+)\s*\(([^)]*)\)", code)
    if not signature:
        return
    name, args = signature.groups()
    args = [arg.strip() for arg in args.split(",")]

    def probe(rule, test, detail):
        ran.append(rule)
        state, out = lua.run_lua(code + "\n" + test, wasm)
        if state != "ok":
            flag("review", rule, f"{detail} Lua returned {state} ({out[:90]}).", test)

    if (
        "trailing nil" in request
        and len(args) == 2
        and all(arg.isidentifier() for arg in args)
        and re.search(r"\breturn\s+" + re.escape(args[0]) + r"\s*\(", code)
    ):
        # A valid forwarder must preserve the count even when the last values are nil.
        truncated = f"""local function {name}({args[0]}, {args[1]})
  local t=table.pack({args[0]}({args[1]}))
  while t.n>0 and t[t.n]==nil do t.n=t.n-1 end
  return table.unpack(t,1,t.n)
end"""
        ran.append("return_arity")
        if lua.run_lua(truncated + "\n" + tests, wasm)[0] == "ok":
            flag(
                "grader",
                "return_arity",
                "Tests accept a forwarder that strips trailing nils. Count results with select or table.pack.",
                truncated,
            )
    elif "trailing nil" in request and not re.search(
        r"""select\s*\(\s*['"]#['"]|table\.pack\s*\(""", tests
    ):
        flag(
            "grader",
            "return_arity",
            "Assignment pads missing results with nil. Count the results with select or table.pack.",
        )
    if (
        len(args) == 1
        and "copy" in request
        and "row" in request
        and not re.search(
            r"\b(?:nested array|array of (?:\w+ )?arrays|dense rows|each row is (?:also )?(?:a new|an) array|rows of (?:numbers|strings))\b",
            request,
        )
        and (re.search(r"\bfor\s+\w+\s*=\s*1,\s*#\w+", code) or "pairs(" in code)
    ):
        probe(
            "row_fields",
            f'local t={{{{"a",tag="X",[7]=false}}}} local r={name}(t) assert(r[1]~=t[1] and r[1].tag=="X" and r[1][7]==false)',
            "A row copy lost named or sparse keys. Check whether rows are restricted to dense arrays.",
        )
    if (
        len(args) == 4
        and args[1] in ("row", "r")
        and args[2] in ("col", "column", "c")
        and ("sparse" in request or re.search(r"\{\s*nil\s*,", tests))
    ):
        probe(
            "sparse_length",
            f'local t={{"a"}} t[4]="b" assert({name}({{t}},1,4,"default")=="b")',
            "A sparse row has a populated column after a hole. The length operator may miss it.",
        )
    if (
        len(args) == 1
        and ".line" in code
        and ".width" in code
        and re.search(r"\bsum\w*\b", request)
        and not re.search(r"(?:grouped|sorted|contiguous) by line", request)
    ):
        probe(
            "interleaved_totals",
            f"local t={name}({{{{line=1,width=2}},{{line=2,width=7}},{{line=1,width=3}}}}) assert(t[1]==5 and t[2]==7)",
            "Line totals fail for interleaved records. Check whether grouping is required.",
        )


MONTHS = {name.lower(): n for n, name in enumerate(calendar.month_name) if n}
DATE = re.compile(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2})\b", re.IGNORECASE)
MONEY = re.compile(r"[£$€]\d+(?:\.\d{1,2})?")


def delay_check(user, answer, flag):
    late = re.search(
        rf"\b({COUNT})\s+(days?|weeks?)\s+(?:late|behind|after (?:its |the )?(?:target|deadline|planned|[A-Z][a-z]+ \d+))\b",
        answer,
        re.IGNORECASE,
    )
    if not late or re.search(
        r"\b(?:about|roughly|nearly|over|almost|approximately)\s*$",
        answer[: late.start()],
        re.IGNORECASE,
    ):
        return
    # A date range can supply a start and a finish before the stated target.
    dates = DATE.findall(answer)
    if len(dates) > 2:
        dates = DATE.findall(answer[: late.start()])[-2:]
    if len(dates) != 2 or not re.search(
        r"\b(?:planned|target|due|scheduled|deadline)\b", user, re.IGNORECASE
    ):
        return
    # The year is unknown. Avoid flagging a valid leap-year interpretation.
    spans = set()
    for year in (2023, 2024):
        try:
            a, b = (date(year, MONTHS[m.lower()], int(d)) for m, d in dates)
            spans.add(abs((a - b).days))
        except ValueError:
            continue
    claimed = number(late[1]) * (7 if late[2].lower().startswith("week") else 1)
    if spans and claimed not in spans and max(spans) < 180:
        days = " or ".join(map(str, sorted(spans)))
        flag(
            "review",
            "delay_duration",
            f"The dates imply {days} calendar days. Check the stated delay of {claimed} days.",
        )


def allocation_check(user, answer, flag):
    """Check unambiguous equal shares of whole items against stated inventories."""
    people = re.search(
        rf"\b(?:between|among) (?:the )?({COUNT}) (?:people|of us|children|volunteers)\b",
        user,
        re.IGNORECASE,
    )
    if not people:
        return
    n = number(people[1])
    for count, noun in re.findall(rf"\b({COUNT}) (\w+s)\b", user.lower()):
        if noun in {"people", "volunteers", "minutes", "hours", "pages", "days"}:
            continue
        share = re.search(
            rf"\b({COUNT}) {re.escape(noun)} (?:each|per person)\b",
            answer,
            re.IGNORECASE,
        )
        if share and re.search(
            r"\b(?:about|around|roughly|approximately)\s*$",
            answer[: share.start()],
            re.IGNORECASE,
        ):
            continue
        if share and n * number(share[1]) > number(count):
            flag(
                "review",
                "allocation_total",
                f"Equal shares would need {n * number(share[1])} {noun}, more than the {number(count)} available.",
            )


def assistant_contracts(record, check, flag, ran):
    messages = record["messages"]
    intent = record["primary_intent"]
    user, answer = (m["content"] for m in messages[-2:])
    ran.append("assistant_contract")
    if intent == "rewrite":
        promise = r"\b(?:we|i)(?: will|['’]ll) (?:provide|share|send|post|issue|give|notify|inform|update|keep|let)\b"
        if re.search(promise, answer, re.IGNORECASE) and not re.search(
            promise
            + r"|\b(?:notify|inform|keep you posted|follow up|(?:post|send|share|provide) (?:an |further )?update|update at)\b",
            user,
            re.IGNORECASE,
        ):
            flag(
                "review",
                "new_commitment",
                "Check for a new promise to notify or provide a future update.",
            )
    if (
        intent == "summary"
        and re.search(
            r"\b(?:just|only) (?:the )?(?:core |main )?(?:disagreement|dispute|debate|difference|conflict)\b",
            user,
            re.IGNORECASE,
        )
        and re.search(
            r"\b(?:next (?:week|meeting|review|steps)|no decision|follow.up|action items|meeting ended)\b",
            answer,
            re.IGNORECASE,
        )
    ):
        flag(
            "review",
            "summary_scope",
            "The request asks only for the dispute. Check for meeting outcomes and next steps.",
        )
    if intent in {"uncertainty", "rewrite", "summary"}:
        delay_check(user, answer, flag)
    if re.search(
        r"\b(?:split|divide|share)\b.*\b(?:fairly|evenly|equally)\b",
        user,
        re.IGNORECASE | re.DOTALL,
    ):
        ran.append("allocation")
        allocation_check(user, answer, flag)
        if re.search(
            r"\b(?:per person|each|extra|extras)\b", answer, re.IGNORECASE
        ) and re.search(
            r"\b(?:about|around|roughly|approximately) \d+ (?!minutes?|hours?|percent|pages?)(?:[a-z]+ )?[a-z]+s\b",
            answer,
            re.IGNORECASE,
        ):
            flag(
                "review",
                "uneven_split",
                "Check that whole items and extra duties are allocated exactly once.",
            )
    if intent == "multi_turn":
        budget = re.search(
            r"(?:only|at most|up to|limited to|budget (?:of|is))\s*([£$€]\d+(?:\.\d+)?)",
            user,
            re.IGNORECASE,
        )
        if budget:
            limit = budget[1]
            rate = re.compile(
                r"\bper (\w+) per (session|day|week|month)\b", re.IGNORECASE
            )
            rates = dict(rate.findall(messages[0]["content"].lower()))
            for person, period in rate.findall(
                messages[1]["content"].lower().replace("*", "")
            ):
                if person in rates and rates[person] != period:
                    flag(
                        "review",
                        "budget_rate",
                        f"The plan changes from per {person} per {rates[person]} to per {person} per {period}. Verify the quantities and budget.",
                    )
                    break
            if limit not in MONEY.findall(check["criterion"] + str(check["checks"])):
                flag(
                    "grader",
                    "budget_followup",
                    "Check the new spending limit of "
                    + limit
                    + " in the final reply and the follow-up rubric.",
                )
            for cost in re.findall(
                r"(?:total(?: cost)?|that[’']s|spend)\s*(?:is|of|:|=)?\s*([£$€]\d+(?:\.\d+)?)",
                answer,
                re.IGNORECASE,
            ):
                if cost[0] == limit[0] and Decimal(cost[1:]) > Decimal(limit[1:]):
                    flag(
                        "review",
                        "budget_overrun",
                        f"Check {cost} against the follow-up spending limit {limit}.",
                    )
            if re.search(
                r"\b(?:next week['’]s budget|(?:first )?week or two)\b",
                answer,
                re.IGNORECASE,
            ) and not re.search(r"\bnext week\b", user, re.IGNORECASE):
                flag(
                    "review",
                    "budget_assumption",
                    "Check how many sessions supplies cover and whether new funds are promised.",
                )
        for msg in messages[1::2]:
            for count, unit, total in re.findall(
                rf"\b({COUNT}) [a-z ]{{1,50}}? at [£$€](\d+(?:\.\d+)?) each costs? [£$€](\d+(?:\.\d+)?)",
                msg["content"],
                re.IGNORECASE,
            ):
                ran.append("unit_cost")
                if number(count) * Decimal(unit) != Decimal(total):
                    flag(
                        "review",
                        "unit_cost",
                        "Quantity times unit cost differs from the stated line total.",
                    )
