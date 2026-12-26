"""Prompt-derived solvers and generators for the four non-Lua pilot families."""

import ast
import json
import random
import re
from fractions import Fraction

from scripts.prepare_icot_data import (
    extract_prontoqa_state,
    gen_pointer_chasing_with_trace,
)
from shared.posttrain.verifiers import prontoqa

from .schema import BOOL, LOGIC, MATH, POINTER, PRONTO, check, digest, record

RULES = (
    "Every {x} is {p}",
    "Any {x} is {p}",
    "Any member of kind {x} is {p}",
    "Anything in class {x} is {p}",
    "When an individual is {a} {x}, it is {p}",
    "Whoever is {a} {x} is also {p}",
    "Anything that is {a} {x} must be {p}",
    "Whenever an object is {a} {x}, that object is {p}",
    "Given {a} {x}, it is necessarily {p}",
    "Being {a} {x} means being {p}",
    "To be {a} {x} is to be {p}",
    "A creature is {p} whenever it is {a} {x}",
)
PATTERNS = [
    re.compile(t.format(a="(?P<a>an?)", x="(?P<x>[a-z]+)", p="(?P<p>.+)"))
    for t in RULES
]
TRIGGER = "\nAnswer:"


def article(noun):
    return "an" if noun[0] in "aeiou" else "a"


def paraphrase(question, indices):
    choices = iter(indices)

    def render(match):
        x, p = match.groups()
        return RULES[next(choices)].format(a=article(x), x=x, p=p)

    return re.sub(r"\bEvery ([a-z]+) is ([^.]+)", render, question) + TRIGGER


def logic(prompt, *, explicit_positive=False):
    """Invert each rule separately, retaining its position and original wording."""
    check(prompt.endswith(TRIGGER), "invalid answer trigger")
    check(
        not re.search(r"\bEach |\bIf someone |, then they are ", prompt, re.IGNORECASE),
        "sealed template",
    )
    context, query = prompt.removesuffix(TRIGGER).split(".\nTrue or false: ")
    canonical, indices = [], []
    for clause in context.split(". "):
        if re.fullmatch(r"[A-Z][a-z]+ is an? [a-z]+", clause):
            canonical.append(clause)
            continue
        for i, pattern in enumerate(PATTERNS):
            if m := pattern.fullmatch(clause):
                x = m["x"]
                check(
                    m.groupdict().get("a", article(x)) == article(x), "invalid article"
                )
                canonical.append(f"Every {x} is {m['p']}")
                indices.append(i)
                break
        else:
            raise ValueError("unknown rule")
    question = ". ".join(canonical) + ".\nTrue or false: " + query
    check(paraphrase(question, indices) == prompt, "rule roundtrip")
    sol = prontoqa.solve(question)
    depth = len(sol.steps)
    check(
        prontoqa.partition(sol.family, depth) == "train",
        "reserved proof family or depth",
    )
    trace = [extract_prontoqa_state(sol.initial_fact)] + [
        extract_prontoqa_state(s["derived_fact"]) for s in sol.steps
    ]
    # Balance positive and negative conclusions ("is red" / "not red").
    # Bare red, fast, mean and kind are single tokens in the pinned vocabulary.
    if explicit_positive and not trace[-1].startswith("not "):
        trace[-1] = "is " + trace[-1]
    template = "mixed" if len(set(indices)) > 1 else f"rule_{indices[0]}"
    return record(
        LOGIC,
        depth,
        template,
        prompt,
        trace,
        f" {sol.answer}",
        rule_templates=indices,
        family_id=sol.family,
    ), sol


def logic_pairs():
    path = PRONTO / "train.jsonl"
    expected = json.loads((PRONTO / "manifest.json").read_text())["files"][
        "train.jsonl"
    ]
    check(digest(path) == expected, "PrOntoQA source changed")
    pending = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            other = pending.pop(row["pair_id"], None)
            if other is None:
                pending[row["pair_id"]] = row
            else:
                prontoqa.verify_pair(other, row)
                yield other["question"], row["question"], row["hops"]


EXPANDED_ENTITIES = (
    "Alex", "Blake", "Casey", "Dana", "Ellis", "Fay", "Glen", "Hana",
    "Ivan", "Jude", "Kira", "Liam", "Mina", "Noel", "Omar", "Pia",
    "Quinn", "Rory", "Sora", "Tess", "Uma", "Vera", "Wren", "Yuri",
)
EXPANDED_CLASSES = (
    "wumpus", "jompus", "rompus", "tumpus", "zumpus", "yumpus", "impus", "dumpus",
    "numpus", "vumpus", "lumpus", "grimpus", "shumpus", "brimpus", "flimpus", "stumpus",
    "glorpus", "snorpus", "klorpus", "plorpus", "trorpus", "drorpus", "frorpus", "crorpus",
    "blix", "drix", "frix", "grix", "krix", "plix", "snix", "trix",
    "bork", "dork", "frok", "glok", "krok", "plok", "snok", "trok",
    "meln", "peln", "reln", "seln", "teln", "veln", "weln", "zeln",
)
EXPANDED_PROPS = (
    "red", "blue", "cold", "warm", "tall", "fast", "slow", "loud",
    "bold", "calm", "kind", "mean", "rich", "wise", "soft", "firm",
)


def _canonical_prontoqa_pair(rng, hops):
    """Build a fresh verified 1-3 hop counterfactual PrOntoQA pair directly in canonical Every-form."""
    ent_a, ent_b = rng.sample(EXPANDED_ENTITIES, 2)
    cls_pick = rng.sample(EXPANDED_CLASSES, 2 * hops)
    left = tuple(cls_pick[:hops])
    right = tuple(cls_pick[hops:])
    prop = rng.choice(EXPANDED_PROPS)
    neg_left = rng.random() < 0.5
    query_neg = rng.random() < 0.5
    term_l = f"not {prop}" if neg_left else prop
    term_r = prop if neg_left else f"not {prop}"

    # Build Twin A clauses: subjects are fixed in every slot so `a.subjects == b.subjects`!
    clauses_a = [
        f"{ent_a} is {article(left[0])} {left[0]}",
        f"{ent_b} is {article(right[0])} {right[0]}",
    ]
    for i in range(hops - 1):
        clauses_a.append(f"Every {left[i]} is {article(left[i + 1])} {left[i + 1]}")
        clauses_a.append(f"Every {right[i]} is {article(right[i + 1])} {right[i + 1]}")
    clauses_a.append(f"Every {left[-1]} is {term_l}")
    clauses_a.append(f"Every {right[-1]} is {term_r}")

    # Twin B swaps target predicates at exactly one cut k in [0..hops-1], preserving all subjects
    # and terminal rules on left[-1] / right[-1] so `ent_a` lands on `right[-1]` (opposite answer!).
    k = rng.randrange(hops)
    clauses_b = list(clauses_a)
    if k == 0:
        clauses_b[0] = f"{ent_a} is {article(right[0])} {right[0]}"
        clauses_b[1] = f"{ent_b} is {article(left[0])} {left[0]}"
    else:
        idx = 2 + 2 * (k - 1)
        clauses_b[idx] = f"Every {left[k - 1]} is {article(right[k])} {right[k]}"
        clauses_b[idx + 1] = f"Every {right[k - 1]} is {article(left[k])} {left[k]}"

    order = list(range(len(clauses_a)))
    rng.shuffle(order)
    q_str = f"{ent_a} is {'not ' if query_neg else ''}{prop}."
    qa = ". ".join(clauses_a[i] for i in order) + ".\nTrue or false: " + q_str
    qb = ". ".join(clauses_b[i] for i in order) + ".\nTrue or false: " + q_str
    return qa, qb


def logic_pairs_expanded(target_pairs=90_000, seed=20261226):
    """Yield existing 50k verified PrOntoQA pairs plus fresh partition=='train' pairs up to target_pairs."""
    path = PRONTO / "train.jsonl"
    expected = json.loads((PRONTO / "manifest.json").read_text())["files"]["train.jsonl"]
    check(digest(path) == expected, "PrOntoQA source changed")
    seen_families = set()
    pending = {}
    yielded = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            other = pending.pop(row["pair_id"], None)
            if other is None:
                pending[row["pair_id"]] = row
            else:
                seen_families.add(row["family_id"])
                yielded += 1
                yield other["question"], row["question"], row["hops"]
                if yielded >= target_pairs:
                    return
    rng = random.Random(seed)
    while yielded < target_pairs:
        hops = rng.choice((1, 2, 3))
        qa, qb = _canonical_prontoqa_pair(rng, hops)
        sol_a = prontoqa.solve(qa)
        if prontoqa.partition(sol_a.family, hops) != "train" or sol_a.family in seen_families:
            continue
        sol_b = prontoqa.solve(qb)
        if sol_a.answer == sol_b.answer or sol_b.family != sol_a.family:
            continue
        seen_families.add(sol_a.family)
        yielded += 1
        yield qa, qb, hops


def pointer(prompt):
    m = re.fullmatch(
        r"PTR:((?: n\d{3}>n\d{3};)+) \| START=(n\d{3}) HOPS=([2-6]) =", prompt
    )
    check(m, "invalid pointer syntax")
    edges = re.findall(r"(n\d{3})>(n\d{3})", m[1])
    graph = dict(edges)
    check(
        len(edges) == len(graph) and all(u != v and v in graph for u, v in edges),
        "invalid graph",
    )
    path = [m[2]]
    depth = int(m[3])
    for _ in range(depth):
        check(path[-1] in graph, "missing edge")
        path.append(graph[path[-1]])
    check(len(set(path)) == len(path), "cycle in active path")
    return record(POINTER, depth, "ptr", prompt, path[1:-1], " " + path[-1]), (
        edges,
        path,
    )


def pointer_prompts(rng, depth, target, paired):
    p = gen_pointer_chasing_with_trace(rng, depth, target)["prompt"]
    if not paired:
        return [p]
    edges, path = pointer(p)[1]
    i = rng.randrange(depth)
    dst = rng.choice([node for node, _ in edges if node not in path])
    return [p, p.replace(f"{path[i]}>{path[i + 1]}", f"{path[i]}>{dst}")]


# A story supplies its initial state, four possible transitions and its question.
STORIES = (
    (
        "A shop opens with {} mugs",
        "It receives {} more",
        "It sells {}",
        "The stock grows by a factor of {}",
        "It keeps one of {} equal shares",
        "How many mugs remain?",
    ),
    (
        "Mia has {} cards",
        "Mia gets {} more",
        "Mia gives away {}",
        "Her collection grows to {} times its size",
        "She keeps one of {} equal piles",
        "How many cards does Mia have?",
    ),
    (
        "There are {} riders on a bus",
        "{} board",
        "{} get off",
        "The number of riders increases by a factor of {}",
        "Only one in {} riders stays",
        "How many riders are aboard?",
    ),
    (
        "A tank holds {} liters",
        "{} liters flow in",
        "{} liters drain away",
        "The volume increases by a factor of {}",
        "One of {} equal portions remains",
        "How many liters are left?",
    ),
    (
        "Start a game with {} points",
        "Earn {} points",
        "Lose {} points",
        "Multiply the score by {}",
        "Divide the score by {}",
        "What is the final score?",
    ),
    (
        "A team packs {} boxes per hour",
        "Its hourly rate rises by {}",
        "Its hourly rate drops by {}",
        "Its rate becomes {} times as high",
        "Its rate is divided by {}",
        "How many boxes per hour can it pack now?",
    ),
    (
        "Leo has saved {} dollars",
        "He deposits {} dollars",
        "He spends {} dollars",
        "His balance grows by a factor of {}",
        "He keeps one of {} equal shares",
        "What is his balance in dollars?",
    ),
    (
        "It takes {} minutes to walk a route",
        "A detour adds {} minutes",
        "A shortcut saves {} minutes",
        "The time increases by a factor of {}",
        "The time is divided by {}",
        "How many minutes does the route take now?",
    ),
    (
        "An orchard has {} trees",
        "Workers plant {} trees",
        "Workers remove {} trees",
        "The tree count grows by a factor of {}",
        "Only one out of every {} trees remains",
        "How many trees are there now?",
    ),
    (
        "A file contains {} lines",
        "Append {} lines",
        "Delete {} lines",
        "Replace the text with {} copies of itself",
        "Keep one of {} equal sections",
        "How many lines are in the file?",
    ),
    (
        "A recipe calls for {} grams of salt",
        "Add {} grams to that amount",
        "Reduce that amount by {} grams",
        "Scale the amount by a factor of {}",
        "Divide the amount by {}",
        "How many grams are needed?",
    ),
    (
        "The library has {} books on display",
        "Staff add {} books",
        "Staff remove {} books",
        "The display grows to {} times its size",
        "Staff keep one of {} equal groups on display",
        "How many books are on display?",
    ),
    (
        "A garden covers {} square meters",
        "Its area increases by {} square meters",
        "Its area decreases by {} square meters",
        "Its area increases by a factor of {}",
        "Its area is divided by {}",
        "What is its area in square meters?",
    ),
    (
        "A class has {} pencils",
        "The teacher adds {} pencils",
        "Students use up {} pencils",
        "The pencil count increases by a factor of {}",
        "One of {} equal bundles is kept",
        "How many pencils are left?",
    ),
    (
        "A video lasts {} seconds",
        "An edit adds {} seconds",
        "An edit cuts {} seconds",
        "Playback time increases by a factor of {}",
        "Playback time is divided by {}",
        "What is the new duration in seconds?",
    ),
)
TRIGGERS = ("Answer:", "Final answer:", "####")


def _fmt_frac(value: Fraction) -> str:
    """Format exact integer or terminating decimal (denominator in {1, 2, 4, 5, 10})."""
    if value.denominator == 1:
        return str(value.numerator)
    # Exact decimal without float rounding artifacts
    scale = 100 if value.denominator == 4 else 10
    scaled = int(value * scale)
    whole, frac = divmod(scaled, scale)
    s = f"{whole}.{frac:02d}" if scale == 100 else f"{whole}.{frac}"
    return s.rstrip("0").rstrip(".")


def math_prompts(rng, template, paired, *, allow_decimals=False):
    story = STORIES[template]
    use_dec = allow_decimals and rng.random() < 0.35
    if use_dec:
        initial = Fraction(rng.randint(4, 18), 2)
    else:
        initial = Fraction(rng.randint(6, 60))
    value, clauses = initial, [story[0].format(_fmt_frac(initial))]
    for _ in range(rng.randint(2, 5)):
        if use_dec:
            options = [(1, Fraction(rng.randint(1, 4)))]
            if value >= 3:
                options.append((2, Fraction(rng.randint(1, min(4, int(value) - 1)))))
            if value <= 4:
                options.append((3, Fraction(2)))
            if value >= 2 and (value / 2).denominator in (1, 2):
                options.append((4, Fraction(2)))
        else:
            options = [(1, Fraction(rng.randint(2, 15)))]
            if value >= 5:
                options.append((2, Fraction(rng.randint(2, int(value) - 2))))
            if value <= 40:
                options.append((3, Fraction(rng.randint(2, 4))))
            options.extend(
                (4, Fraction(i)) for i in (2, 3, 4) if value % i == 0 and value >= 2 * i
            )
        op, n = rng.choice(options)
        value = (value + n, value - n, value * n, value / n)[op - 1]
        clauses.append(story[op].format(_fmt_frac(n)))
    p = ". ".join([*clauses, story[-1]]) + "\n" + rng.choice(TRIGGERS)
    if not paired:
        return [p]
    pat = r"\d+(?:\.\d+)?" if allow_decimals else r"\d+"
    matches = list(re.finditer(pat, p))
    m = rng.choice(matches)
    bumped = _fmt_frac(Fraction(m[0]) + 1)
    return [p, p[: m.start()] + bumped + p[m.end() :]]


def word_math(prompt, *, allow_decimals=False):
    text, trigger = prompt.split("\n")
    clauses = text.split(". ")
    check(trigger in TRIGGERS and 4 <= len(clauses) <= 7, "invalid word problem")
    i = next((i for i, story in enumerate(STORIES) if clauses[-1] == story[-1]), None)
    check(i is not None, "unknown question")
    trace, edits = [], []
    num_pat = r"\d+(?:\.\d+)?" if allow_decimals else r"[1-9]\d*"
    allowed_denoms = (1, 2, 4, 5, 10) if allow_decimals else (1,)
    for pos, clause in enumerate(clauses[:-1]):
        num = re.search(num_pat, clause)
        check(num is not None, "invalid quantity")
        n = Fraction(num[0])
        check(n > 0 and n <= 500 and n.denominator in allowed_denoms, "invalid quantity")
        form = clause[: num.start()] + "{}" + clause[num.end() :]
        op = STORIES[i][:-1].index(form)
        check((pos == 0) == (op == 0), "invalid initial state")
        edits.append((op, n))
        if op == 0:
            value = n
            continue
        value = (value + n, value - n, value * n, value / n)[op - 1]
        check(
            value.denominator in allowed_denoms and Fraction(1, 4) <= value <= 500,
            "non-terminating or out of range",
        )
        if not allow_decimals:
            check(value >= 1, "non-integral or out of range")
        trace.append(f"{'+-*/'[op - 1]}{_fmt_frac(n)}={_fmt_frac(value)}")
    return record(MATH, len(trace), f"story_{i}", prompt, trace, f" {_fmt_frac(value)}"), (
        trigger,
        edits,
    )


def bool_prompts(rng, depth, paired):
    def tree(level):
        if level == 0:
            return rng.choice(("True", "False"))
        if level == 1 and rng.random() < 0.35:
            return f"({rng.randrange(10)} {rng.choice(['<', '>', '=='])} {rng.randrange(10)})"
        if rng.random() < 0.3:
            return f"(not {tree(level - 1)})"
        left, right = tree(level - 1), tree(rng.randrange(level))
        if rng.random() < 0.5:
            left, right = right, left
        return f"({left} {rng.choice(['and', 'or'])} {right})"

    p = "Evaluate: " + tree(depth) + TRIGGER
    if not paired:
        return [p]
    matches = list(re.finditer("True|False", p))
    check(matches, "no editable literal")
    m = rng.choice(matches)
    return [p, p[: m.start()] + ("False" if m[0] == "True" else "True") + p[m.end() :]]


def boolean(prompt, *, work=None):
    """Keep the complete reduction trace and measure separate short-circuit work."""
    check(
        prompt.startswith("Evaluate: ") and prompt.endswith(TRIGGER),
        "invalid Boolean prompt",
    )
    expr = prompt.removeprefix("Evaluate: ").removesuffix(TRIGGER)
    check(len(expr) <= 1024, "oversized tree")
    trace = []

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            return node.value, 0, str(node.value), 0, 0
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            a, d, text, visited, ops = visit(node.operand)
            value, reduction, syntax = not a, "!" + str(a)[0], f"(not {text})"
        elif isinstance(node, ast.BoolOp) and len(node.values) == 2:
            a, da, left, visited, ops = visit(node.values[0])
            b, db, right, right_depth, right_ops = visit(node.values[1])
            conj = isinstance(node.op, ast.And)
            # AND visits the right operand on True, OR on False.
            if a == conj:
                visited = max(visited, right_depth)
                ops += right_ops
            value, d = (a and b if conj else a or b), max(da, db)
            reduction = str(a)[0] + ("&" if conj else "|") + str(b)[0]
            syntax = f"({left} {'and' if conj else 'or'} {right})"
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            x, y = node.left, node.comparators[0]
            check(
                all(
                    isinstance(v, ast.Constant)
                    and type(v.value) is int
                    and 0 <= v.value < 10
                    for v in (x, y)
                ),
                "invalid comparison",
            )
            a, b = x.value, y.value
            choices = {
                ast.Lt: ("<", a < b),
                ast.Gt: (">", a > b),
                ast.Eq: ("==", a == b),
            }
            check(type(node.ops[0]) in choices, "unknown comparison")
            sign, value = choices[type(node.ops[0])]
            visited = ops = 0
            d, reduction, syntax = 0, f"{a}{sign}{b}", f"({a} {sign} {b})"
        else:
            raise ValueError("unsupported Boolean syntax")
        trace.append(f"{reduction}={str(value)[0]}")
        return value, d + 1, syntax, visited + 1, ops + 1

    try:
        value, depth, syntax, visited, ops = visit(ast.parse(expr, mode="eval").body)
    except SyntaxError as exc:
        raise ValueError("invalid expression") from exc
    check(
        syntax == expr and 2 <= depth <= 6, "noncanonical expression or reserved depth"
    )
    if work is not None:
        work["full_ops"] += len(trace)
        work["short_circuit_ops"] += ops
        work["skipped_subtree_rows"] += ops < len(trace)
        work["shallower_rows"] += visited < depth
        work["single_operation_rows"] += ops == 1
        work[f"visited_depth_{visited}"] += 1
    return record(BOOL, depth, "boolean", prompt, trace, f" {value}"), re.split(
        "(True|False)", expr
    )


SOLVERS = {LOGIC: logic, POINTER: pointer, MATH: word_math, BOOL: boolean}


def verify_edit(family, a, b):
    """Check one semantic edit after re-solving both prompts."""
    if family == LOGIC:
        check(
            a.family == b.family and a.query == b.query and a.subjects == b.subjects,
            "unmatched puzzle",
        )
        left, right = a.paths
        check(
            any(
                b.paths == (left[:k] + right[k:], right[:k] + left[k:])
                for k in range(len(left))
            ),
            "expected one proof swap",
        )
    elif family == POINTER:
        (edges, path), (other, other_path) = a, b
        check(path[0] == other_path[0], "different start")
        changes = [(u, v) for u, v in zip(edges, other, strict=True) if u != v]
        check(
            len(changes) == 1
            and changes[0][0][0] == changes[0][1][0] in path[:-1]
            and changes[0][1][1] not in path,
            "expected one active redirect",
        )
    elif family == MATH:
        check(
            a[0] == b[0] and [op for op, _ in a[1]] == [op for op, _ in b[1]],
            "different operations",
        )
        check(
            sum(x != y for x, y in zip(a[1], b[1], strict=True)) == 1,
            "expected one quantity change",
        )
    elif family == BOOL:
        check(
            a[::2] == b[::2] and sum(x != y for x, y in zip(a, b, strict=True)) == 1,
            "expected one literal flip",
        )
    else:
        raise ValueError("unhandled family")
