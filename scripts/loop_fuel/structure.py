"""Canonical forms for the frozen BBH Boolean and hula-synth Lua subsets."""

import ast
import re

from .schema import check


def boolean_key(expr):
    """Preserve grouping, literals and argument order. Never execute the expression."""
    try:
        return ast.dump(ast.parse(expr.strip(), mode="eval").body)
    except SyntaxError as exc:
        raise ValueError("malformed Boolean expression") from exc


def bbh_expression(prompt):
    _, marker, question = prompt.partition("\nQ: ")
    check(marker and question.endswith(" is\nA:"), "unknown BBH Boolean wrapper")
    return question.removesuffix(" is\nA:")


# In these six generators every other identifier is a local variable, parameter
# or helper. Distinguish strings, numbers and operators from renamable tokens.
_FIXED = frozenset(
    [
        "local",
        "do",
        "end",
        "for",
        "in",
        "if",
        "then",
        "elseif",
        "else",
        "and",
        "or",
        "not",
        "function",
        "return",
        "true",
        "false",
        "nil",
        "table",
        "insert",
        "remove",
        "ipairs",
        "tostring",
        "string",
        "sub",
    ]
)
_TOKEN = re.compile(
    r'"(?:[^"\\]|\\.)*"|'
    r"'(?:[^'\\]|\\.)*'|--[^\n]*|[a-zA-Z_]\w*|\d+|//|\.\.|[=<>~]=|\S"
)


def lua_key(code):
    """Compare hula-synth code after a consistent, bijective identifier rename."""
    names = {}
    result = []
    for match in _TOKEN.finditer(code):
        token = match.group()
        if token.startswith("--"):
            continue
        if token.isidentifier() and token not in _FIXED:
            token = names.setdefault(token, len(names))
        result.append(token)
    check(result, "empty Lua program")
    return tuple(result)
