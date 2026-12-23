"""Trusted task oracles. Generated code is never executed by this module."""

from itertools import accumulate, groupby, pairwise
from math import factorial

NUM = [13, 0, 1, 2, 17, 20, 100, 999]
TEXT = ["aba", "", "X", "this Is it", "42", "a a", "abba", " aa  "]
SEQ = [[1, 1, 2], [], [0], [-1, 2, 0], [3, 3, 3, 3], [0, -5, -5, 2, 0], [1, 2, 3], [-1, -2]]
# Round robin across domains within each tier. Quick takes the first four in each.
TASKS = [
    (NUM, "last_digit", "Return the last digit of a nonnegative integer.", lambda x: x % 10),
    (TEXT, "backwards", "Reverse this string.", lambda x: x[::-1]),
    (SEQ, "first_value", "First integer, or zero if empty.", lambda x: x[0] if x else 0),
    (SEQ, "net_steps", "Start at zero and add each signed step. Return the final position.", sum),
    (NUM, "even", "Is this integer even?", lambda x: x % 2 == 0),
    (TEXT, "upper", "Convert this string to uppercase.", str.upper),
    (SEQ, "largest", "Maximum element, or zero if empty.", lambda x: max(x, default=0)),
    (SEQ, "after_one", "Start at 1 and subtract every list element.", lambda x: 1 - sum(x)),
    (NUM, "square", "Square this integer.", lambda x: x * x),
    (TEXT, "trim", "Remove surrounding whitespace.", str.strip),
    (SEQ, "without_first", "Drop the first item.", lambda x: x[1:]),
    (SEQ, "toggle", "A light starts off. Toggle once per list item. Is it on?", lambda x: len(x) % 2 == 1),
    (NUM, "tens", "Return the tens digit of this nonnegative integer.", lambda x: x // 10 % 10),
    (TEXT, "spaces", "Count literal spaces.", lambda x: x.count(" ")),
    (SEQ, "nonzero", "Keep only nonzero integers in order.", lambda x: list(filter(bool, x))),
    (SEQ, "clock", "Start at hour 0. Apply signed hour changes on a 24 hour clock.", lambda x: sum(x) % 24),
    (NUM, "half", "Divide this integer by two rounding down.", lambda x: x // 2),
    (TEXT, "is_palindrome", "Does this string equal its reverse?", lambda x: x == x[::-1]),
    (SEQ, "unique_count", "How many distinct integers?", lambda x: len(set(x))),
    (
        SEQ,
        "turns",
        "Start facing 0. Turn one quarter turn per item, counting modulo four.",
        lambda x: len(x) % 4,
    ),
    (NUM, "cube", "Cube this integer.", lambda x: x**3),
    (TEXT, "initial", "First character or the empty string.", lambda x: x[:1]),
    (SEQ, "sorted_copy", "Sort the integers ascending.", sorted),
    (SEQ, "net_parity", "Start at zero and add the integers. Is the result odd?", lambda x: sum(x) % 2 == 1),
    (NUM, "digit_sum", "Sum decimal digits of a nonnegative integer.", lambda x: sum(map(int, str(x)))),
    (
        TEXT,
        "vowel_count",
        "Count English vowels aeiou ignoring case.",
        lambda x: sum(c in "aeiou" for c in x.lower()),
    ),
    (SEQ, "positive_sum", "Sum only positive values.", lambda x: sum(n for n in x if n > 0)),
    (
        SEQ,
        "equal_neighbors",
        "Count adjacent equal pairs including overlaps.",
        lambda x: sum(a == b for a, b in pairwise(x)),
    ),
    (
        NUM,
        "factorial",
        "Factorial of the last decimal digit of a nonnegative integer.",
        lambda x: factorial(x % 10),
    ),
    (
        TEXT,
        "first_word",
        "First whitespace-delimited word or empty string.",
        lambda x: next(iter(x.split()), ""),
    ),
    (SEQ, "double_all", "Double each integer in order.", lambda x: [v * 2 for v in x]),
    (SEQ, "prefix_sums", "List running sums.", lambda x: list(accumulate(x))),
    (NUM, "ones", "Count ones in the binary representation of a nonnegative integer.", int.bit_count),
    (TEXT, "digits", "Keep only decimal digits as a string.", lambda x: "".join(filter(str.isdigit, x))),
    (SEQ, "rotate", "Move the first item to the end. Empty stays empty.", lambda x: x[1:] + x[:1]),
    (SEQ, "peak", "Highest running sum including initial zero.", lambda x: max(accumulate(x, initial=0))),
    (NUM, "triangle", "Sum integers from zero through x inclusive.", lambda x: x * (x + 1) // 2),
    (TEXT, "collapse", "Collapse whitespace into single spaces and strip.", lambda x: " ".join(x.split())),
    (SEQ, "dedupe", "Remove duplicates preserving first occurrences.", lambda x: list(dict.fromkeys(x))),
    (
        SEQ,
        "runs",
        "List the first item of each consecutive run of equal values.",
        lambda x: [k for k, _ in groupby(x)],
    ),
    (NUM, "reverse_digits", "Reverse decimal digits as a nonnegative integer.", lambda x: int(str(x)[::-1])),
    (TEXT, "first_index", "Index of first lowercase a or minus one.", lambda x: x.find("a")),
    (SEQ, "span", "Maximum minus minimum, zero for empty.", lambda x: max(x, default=0) - min(x, default=0)),
    (SEQ, "changes", "Count adjacent unequal pairs.", lambda x: sum(a != b for a, b in pairwise(x))),
    (NUM, "multiples", "Count positive multiples of 3 at most x.", lambda x: x // 3),
    (TEXT, "mirror", "Append the reverse of this string to itself.", lambda x: x + x[::-1]),
    (SEQ, "odd_positions", "List values at odd zero-based indices.", lambda x: x[1::2]),
    (
        SEQ,
        "increases",
        "Count strict increases between successive values.",
        lambda x: sum(a < b for a, b in pairwise(x)),
    ),
]


def problems():
    for i, (inputs, name, description, ref) in enumerate(TASKS):
        kind = "expression" if i < 24 else "body"
        prompt = (
            f'def {name}(x):\n    """{description} Example: {name}({inputs[0]!r}) -> {ref(inputs[0])!r}"""\n'
        )
        if kind == "expression":
            prompt += "    return"
        yield kind, {"name": name, "prompt": prompt, "tests": [[x, ref(x)] for x in inputs[1:]]}
