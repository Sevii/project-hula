"""Canonical zero-CoT execution scoring for both rollouts and held-out evaluation."""


def check_lua_exec(answer: str, raw_text: str, eos_hit: bool) -> str:
    if not eos_hit:
        return "cap_hit"
    value = raw_text.strip(" \t")
    if not value or "\n" in value or "\r" in value:
        return "multiline_or_empty"
    return "exact_match" if value == answer.strip(" \t") else "wrong_value"
