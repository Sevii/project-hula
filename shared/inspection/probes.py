"""Frozen 12-prompt diagnostic probe set for Logit Lens, Loop Effort, and Cross-Round Hop Tracing."""

from __future__ import annotations

from typing import Any


def get_diagnostic_probes() -> list[dict[str, Any]]:
    """Return 12 deterministic multi-domain prompts with optional hop-edge annotations."""
    return [
        {
            "id": "prose_1",
            "domain": "prose",
            "prompt": (
                "Water boils at 100 degrees Celsius at standard atmospheric pressure. "
                "When altitude increases, atmospheric pressure decreases, so the boiling point of water"
            ),
            "target": " decreases",
        },
        {
            "id": "prose_2",
            "domain": "prose",
            "prompt": (
                "The capital of France is Paris, and the capital of Japan is Tokyo. "
                "If a traveler flies from Paris to Tokyo, they arrive in"
            ),
            "target": " Japan",
        },
        {
            "id": "code_py",
            "domain": "code",
            "prompt": (
                "def sum_even(numbers):\n"
                "    total = 0\n"
                "    for value in numbers:\n"
                "        if value % 2 == 0:\n"
                "            total += value\n"
                "    return"
            ),
            "target": " total",
        },
        {
            "id": "code_rs",
            "domain": "code",
            "prompt": (
                "fn max_pair(alpha: i32, beta: i32) -> i32 {\n"
                "    if alpha > beta {\n"
                "        alpha\n"
                "    } else {\n"
                "        "
            ),
            "target": "beta",
        },
        {
            "id": "arith_add",
            "domain": "synth",
            "prompt": "CALC: 428 + 135 =",
            "target": " 563",
        },
        {
            "id": "arith_chain",
            "domain": "synth",
            "prompt": "CALC: ((12 + 15) - 7) =",
            "target": " 20",
        },
        {
            "id": "ptr_2hop",
            "domain": "synth",
            "prompt": (
                "PTR: n412>n708; n219>n605; n708>n331; n605>n844; n331>n219; n844>n412; "
                "| START=n412 HOPS=2 ="
            ),
            "target": " n331",
            "hop_edges": ["n412>n708;", "n708>n331;"],
        },
        {
            "id": "ptr_4hop",
            "domain": "synth",
            "prompt": (
                "PTR: n519>n804; n142>n677; n903>n251; n677>n438; n251>n712; n438>n903; "
                "n804>n315; n315>n519; n712>n142; | START=n142 HOPS=4 ="
            ),
            "target": " n251",
            "hop_edges": ["n142>n677;", "n677>n438;", "n438>n903;", "n903>n251;"],
        },
        {
            "id": "ptr_6hop",
            "domain": "synth",
            "prompt": (
                "PTR: n811>n204; n490>n623; n307>n915; n623>n748; n204>n539; n915>n182; "
                "n748>n307; n539>n811; n182>n456; n456>n490; | START=n490 HOPS=6 ="
            ),
            "target": " n456",
            "hop_edges": [
                "n490>n623;",
                "n623>n748;",
                "n748>n307;",
                "n307>n915;",
                "n915>n182;",
                "n182>n456;",
            ],
        },
        {
            "id": "gedit_base",
            "domain": "synth",
            "prompt": (
                "GRAPH: n301>n512; n744>n218; n512>n829; n218>n635; n829>n417; n635>n904; "
                "n417>n301; n904>n744; | EDIT: none | START=n301 HOPS=3 ="
            ),
            "target": " n417",
            "hop_edges": ["n301>n512;", "n512>n829;", "n829>n417;"],
        },
        {
            "id": "gedit_rel",
            "domain": "synth",
            "prompt": (
                "GRAPH: n301>n512; n744>n218; n512>n829; n218>n635; n829>n417; n635>n904; "
                "n417>n301; n904>n744; | EDIT: n512>n744 | START=n301 HOPS=3 ="
            ),
            "target": " n218",
            "hop_edges": ["n301>n512;", "n512>n744", "n744>n218;"],
        },
        {
            "id": "gedit_irr",
            "domain": "synth",
            "prompt": (
                "GRAPH: n301>n512; n744>n218; n512>n829; n218>n635; n829>n417; n635>n904; "
                "n417>n301; n904>n744; | EDIT: n635>n512 | START=n301 HOPS=3 ="
            ),
            "target": " n417",
            "hop_edges": ["n301>n512;", "n512>n829;", "n829>n417;"],
        },
    ]
