"""Offline Lua checks. Use only the existing pinned, isolated Lua 5.4 worker."""

import re

from scripts import generate_lua_sft as lua
from scripts import review_sft_sample as reviewed


def mutation(source):
    """Try one small boundary change. Avoid comments, quoted strings and long strings."""
    if "[[" in source or "[=" in source:
        return None
    inverse = {">=": ">", "<=": "<", "<": "<=", ">": ">="}
    for n, line in enumerate(source.splitlines(keepends=True), 1):
        if any(s in line for s in ("'", '"', "--")):
            continue
        match = re.search(r"(?<![<>])([<>]=?)(?![<>])", line)
        if match:
            before = match[1]
            after = inverse[before]
            lines = source.splitlines(keepends=True)
            lines[n - 1] = line[: match.start()] + after + line[match.end() :]
            return "".join(lines), f"line {n}, {before} changed to {after}"
    return None


def lua_text(key, user, answer, flag):
    """Text indicators are for triage, never definite rejection."""
    kind = key[0]
    request = (
        user.split("```")[0] + " " + user.split("```")[-1] if "```" in user else user
    )
    if kind == "T" and re.search(
        r"(?i)(?:^|[.!?]\s+)(?:please )?(?:write|define|implement|create) (?:a |the )?(?:lua (?:5\.4 )?)?function\b",
        request,
    ):
        flag(
            "review",
            "conflicting_task",
            "Requests implementation as well as tests. Check the intended output.",
        )
    if (
        kind == "C"
        and re.search(r"(?i)\bstable (?:sort|order)", request)
        and re.search(r"(?i)preserve|original|insert|added", answer)
    ):
        flag(
            "review",
            "stable_ties",
            "Does the request for stability already specify how to handle ties?",
        )
    if kind == "I":
        # The hidden fixture may require two singular/plural field names.
        fields = set(re.findall(r"\b\w+\.(\w+)\b", answer))
        for name in sorted(fields):
            if name + "s" in fields and not re.search(
                r"\." + re.escape(name) + r"\b", user
            ):
                flag(
                    "review",
                    "field_names",
                    f"Code expects distinct fields .{name} and .{name}s. Check the public schema.",
                )
    if kind in "IFE":
        if re.search(r"\band\s+\w+\([^)]*\)\s+or\b", answer):
            flag(
                "review",
                "false_fallback",
                "A false or nil callback result triggers the fallback.",
            )
        if (
            re.search(r"(?i)followed by (?:one|a) (?:explanatory )?sentence", request)
            and lua.answer_format(key) == "sentence_and_code"
        ):
            flag(
                "review",
                "format_order",
                "Check the requested order of the explanation and code.",
            )
        if (
            re.search(r"(?i)\b(?:first|last|preserv\w* (?:the )?\w* ?order)\b", request)
            and re.search(r"\bpairs\(", answer)
            and "table.sort" not in answer
        ):
            flag(
                "review",
                "unordered_pairs",
                "Check whether iteration order affects the promised result.",
            )
        if (
            kind == "E"
            and re.search(r"\bcopy\b", request, re.IGNORECASE)
            and re.search(r"return\s*\{\s*\w+\s*=", answer)
            and not re.search(r"\bpairs\(", answer)
        ):
            flag(
                "review",
                "copy_fields",
                "The result is built from selected fields. Check for dropped metadata.",
            )
        if kind == "F" and re.search(
            r'\.\w+\s*\.\.\s*["\'][^"\']+["\']\s*\.\.\s*\w+\.\w+', answer
        ):
            flag(
                "review",
                "composite_key",
                "Check whether string conversion or delimiters can merge distinct records.",
            )


def validate_lua(record, check, wasm, flag, ran):
    key = record["id"]
    kind = key[0]
    user, answer = (m["content"] for m in record["messages"])
    row = {**check, "user": user, "assistant": answer}
    lua_text(key, user, answer, flag)
    if kind == "C":
        if answer.count("?") != 1 or not answer.endswith("?"):
            flag("fail", "clarification_format", "Expected a single question.")
        return
    if kind == "X":
        src = lua.fenced(user)
        ran.append("explanation_run")
        status, out = lua.run_lua(src, wasm)
        if "corrected_example" in check:
            ran.append("corrected_example")
            fixed, printed = lua.run_lua(check["corrected_example"], wasm)
            if fixed != "ok" or printed != check["corrected_output"]:
                flag(
                    "fail",
                    "correction_failed",
                    "Corrected snippet failed its output check.",
                )
        if status != "ok":
            flag(
                "review",
                "snippet_error",
                f"Lua {status} ({out[:120]}). Check the explanation against the failing line.",
            )
        else:
            match = re.search(
                r"(?i)\bprints?\s+[`'\"]?(\d+)\b\s*[`'\"]?\s+instead of", user
            )
            if match and out.split() and match[1] != out.split()[0]:
                flag(
                    "review",
                    "trace_premise",
                    f"Question assumes {match[1]}. Lua prints {out[:60]!r}.",
                )
            if key in reviewed.OUTPUT and out != reviewed.OUTPUT[key]:
                flag(
                    "review",
                    "explanation_output",
                    "Snippet output differs from the sample reference.",
                )
        return
    ran.append("lua_replay")
    lua.verify(key, row, wasm)
    if kind == "P":
        return
    if kind == "T":
        code, tests = check["reference"], answer
        if "additional_mutant" in check:
            ran.append("extra_mutant")
            state, detail = lua.run_lua(check["additional_mutant"] + "\n" + tests, wasm)
            if state == "ok":
                flag(
                    "grader",
                    "missed_mutant",
                    "Assertions accept the additional faulty function.",
                )
            elif state == "syntax":
                flag("fail", "invalid_probe", detail)
        if key in reviewed.FAULTS:
            ran.append("sample_mutant")
            # Reuse the fault, independent of the sample's recorded decision.
            match = re.search(r"function\s+\w+\s*\([^)]*\)", code)
            if match:
                mutant = (
                    code[: match.end()]
                    + "\n"
                    + reviewed.FAULTS[key]
                    + "\n"
                    + code[match.end() :]
                )
                status, _ = lua.run_lua(mutant + "\n" + tests, wasm)
                if status == "ok":
                    flag(
                        "review",
                        "missed_test_fault",
                        "Submitted assertions missed an independent fault: "
                        + reviewed.FAULTS[key],
                    )
                elif status == "syntax":
                    flag("grader", "invalid_probe", "Could not insert sample fault.")
    else:
        code = (
            lua.fenced(answer)
            if lua.answer_format(key) == "sentence_and_code"
            else answer
        )
        if key == "I30":
            code = "local M=(function()\n" + code + "\nend)()"
        tests = check["tests"]
        if "fault_substitution" in check:
            ran.append("targeted_mutation")
            old, new = check["fault_substitution"]
            faulty = code.replace(old, new, 1)
            if not old or faulty == code:
                flag(
                    "fail",
                    "invalid_probe",
                    "Fault substitution did not change the answer.",
                )
            else:
                state, detail = lua.run_lua(faulty + "\n" + tests, wasm)
                if state != "error" or "assertion failed" not in detail:
                    flag(
                        "fail",
                        "targeted_mutation",
                        "Expected an assertion failure on the targeted fault.",
                    )
        if kind == "E" and not check.get("structural_review"):
            ran.append("edit_original")
            original = lua.fenced(user)
            if lua.run_lua(original + "\n" + tests, wasm)[0] == "ok":
                flag(
                    "grader",
                    "edit_unchanged_passes",
                    "The starting function passes every supplied test for the edit.",
                )
        for probe in (
            check.get("additional_lua_fresh_state"),
            reviewed.PROBES.get(key),
        ):
            if probe:
                ran.append("independent_assertions")
                status, out = lua.run_lua(code + "\n" + probe, wasm)
                if status != "ok":
                    flag(
                        "review",
                        "counterexample",
                        f"Additional probe returned {status} ({out[:100]}). Check the contract.",
                        probe,
                    )
        if key in reviewed.FOLLOWUP:
            ran.append("iterator_recall")
            probe = (
                "local it="
                + reviewed.FOLLOWUP[key]
                + "\nassert(it()~=nil and it()==nil)\nassert(it()==nil, 'iterator resumed')"
            )
            if lua.run_lua(code + "\n" + probe, wasm)[0] != "ok":
                flag(
                    "review",
                    "iterator_recall",
                    "Check for a result after the first nil.",
                    probe,
                )
    variant = mutation(code)
    if variant:
        mutant, description = variant
        ran.append("boundary_mutation")
        try:
            status, _ = lua.run_lua(mutant + "\n" + tests, wasm)
        except lua.Retry as exc:
            # An injected loop-bound change can itself cause nontermination.
            # The unmodified answer already passed in a separate process.
            if str(exc) != "Lua timeout":
                raise
            ran.append("mutant_timeout")
            return
        if status == "ok":
            label = "review" if kind == "T" else "grader"
            flag(
                label,
                "boundary_survived",
                f"Tests still pass with {description}. Check whether the change matters for allowed inputs.",
            )
        elif status == "syntax":
            flag("grader", "invalid_probe", "Boundary variation did not compile.")
