"""Unified Project Hula benchmark registry & inference helpers.

Bundles both Hula's original evaluation suites (`core`, `math-lua`, `instructions`, `maze`)
and the new external comparison benchmarks (`lm-eval`, `math500`, `hf-baseline`, `compare`)
under one consistent `hula-bench` namespace.
"""

from __future__ import annotations

from typing import Any

BENCHMARK_CATALOG: list[dict[str, Any]] = [
    {
        "name": "context",
        "category": "interactive-reasoning",
        "description": "Context trial: live conversations, reading, Lua, Bash and SQLite",
        "command": "uv run hula-bench context build",
    },
    {
        "name": "core",
        "category": "hula-legacy-bundled",
        "description": "Original Hula Quick (438) & Mid (4,464) retention/loop suite (synth, pointer grid, bAbI, Reasoning Gym, LAMBADA, BLiMP, HellaSwag-256, Python, private code)",
        "command": "uv run hula-bench core --suite quick --ckpt <ckpt>",
    },
    {
        "name": "math-lua",
        "category": "math-coding-logic",
        "description": "Frozen math_lua_v1 suite: GSM8K (1,319), BBH (750 + 3-shot), MBPP-Lua (397), HumanEval-Lua (161), diagnostics (96); supports greedy pass@1 + maj@k/pass@k sampling",
        "command": "uv run hula-bench math-lua run --ckpt <ckpt> --tokenizer <tok> --split full --lua wasm",
    },
    {
        "name": "math500",
        "category": "math",
        "description": "Frozen HuggingFaceH4/MATH-500 (500 test items, levels 1-5) with balanced \\boxed{} / canonical equivalence grading and pass@1, maj@4, maj@8, pass@8",
        "command": "uv run hula-bench math500 run --ckpt <ckpt> --tokenizer <tok> --split full --samples 8",
    },
    {
        "name": "lm-eval",
        "category": "external-parity",
        "description": "Zero-shot lm-evaluation-harness adapter for native Hula checkpoints (arc_easy, arc_challenge, hellaswag, piqa, winogrande, sciq)",
        "command": "uv run --with lm-eval hula-bench lm-eval --ckpt <ckpt> --tokenizer <tok>",
    },
    {
        "name": "instructions",
        "category": "instruction-following",
        "description": "Lua and general assistant instruction-following benchmark panel",
        "command": "uv run hula-bench instructions --ckpt <ckpt> --tokenizer <tok>",
    },
    {
        "name": "maze",
        "category": "problem-solving",
        "description": "Tiny MazeEval interactive 20-maze navigation and error-recovery benchmark",
        "command": "uv run hula-bench maze --ckpt <ckpt>",
    },
    {
        "name": "hf-baseline",
        "category": "external-parity",
        "description": "Evaluate a Hugging Face baseline (e.g. plasmova/Superintelligence-1) on Hula's MBPP-Lua, HumanEval-Lua, BBH, GSM8K, PrOntoQA, and Maze suites",
        "command": "uv run --with transformers --with accelerate hula-bench hf-baseline --model plasmova/Superintelligence-1",
    },
    {
        "name": "compare",
        "category": "reporting",
        "description": "Generate unified Markdown + JSON scoreboard comparing Hula checkpoints vs. Superintelligence-1 v1.1.0",
        "command": "uv run hula-bench compare --name <label> --lm-eval <json> --math-lua <dir> --math500 <dir>",
    },
]


def resolve_depth_kwargs(model: Any, depth: int | None = None) -> dict[str, Any]:
    """Map a model-agnostic `--depth` integer to each Hula architecture's recurrence kwargs."""
    from shared.model_api import MANTIS_ARCHES, evaluation_kwargs

    base = evaluation_kwargs(model)
    if depth is None:
        return base
    arch = getattr(model, "ARCH", "loop30")
    if arch in MANTIS_ARCHES:
        return {**base, "cycles": int(depth)}
    if arch == "trapdoor24":
        if getattr(model.cfg, "mode", "") == "ctrl_dense_1pass" and depth != 0:
            raise ValueError("Trapdoor-24M 1-pass control only supports --depth 0")
        return {**base, "r_burrow": int(depth)}
    if arch == "kestrel25":
        return {**base, "r_burrow": int(depth)}
    if arch == "gecko50":
        if getattr(model.cfg, "mode", "") == "ctrl_nonlooped" and depth != 1:
            raise ValueError("Gecko-50M non-looped control only supports --depth 1")
        return {**base, "n_passes": int(depth)}
    if arch == "shrew16":
        if getattr(model.cfg, "mode", "") == "ctrl_dense_1pass" and depth != 1:
            raise ValueError("Shrew-16M 1-pass control only supports --depth 1")
        return {**base, "n_passes": int(depth)}
    if arch == "probeloop50":
        return {**base, "n_rounds": int(depth)}
    if arch == "gemma48":
        return {**base, "passes": int(depth)}
    raise ValueError(f"--depth override is not supported for architecture {arch!r}")


__all__ = ["BENCHMARK_CATALOG", "resolve_depth_kwargs"]
