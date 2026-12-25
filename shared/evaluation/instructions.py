"""Independent instruction-following evaluation for Lua and general assistant tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.model_api import evaluation_kwargs, final_hidden
from shared.posttrain.format import encode_prompt_prefix, special_token_ids

GRADING_VERSION = "instructions-v1"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LUA_WORKER = ROOT / "scripts" / "lua_worker.mjs"
DEFAULT_LUA_WASM = ROOT / "data" / "lua_sft" / "lua.wasm"

LUA_INTENTS = ("implement", "fix", "edit", "test", "predict", "explain", "clarify")
ASSISTANT_INTENTS = (
    "instruction",
    "explanation",
    "summary",
    "rewrite",
    "extraction",
    "json",
    "multi_turn",
    "clarification",
    "uncertainty",
    "constraints",
)

GENERATION_CAPS: dict[str, int] = {
    "predict": 64,
    "extraction": 64,
    "json": 128,
}
DEFAULT_GENERATION_CAP = 640

FENCED_LUA_RE = re.compile(r"```lua\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
CONTROL_RE = re.compile(r"<\||</?think>|\x00", re.IGNORECASE)


def generation_cap_for_intent(intent: str) -> int:
    return GENERATION_CAPS.get(intent, DEFAULT_GENERATION_CAP)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate JSON key")
    return out


def strict_json_equal(a: Any, b: Any) -> bool:
    """Typed JSON structural equality (rejects bool/int or int/float conflation)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(strict_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(strict_json_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line, object_pairs_hook=unique_json_pairs))
    return rows


def load_panel_manifest(panel_dir: Path) -> dict[str, Any]:
    manifest_path = panel_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing panel manifest: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"), object_pairs_hook=unique_json_pairs)


def load_panel_prompts(panel_dir: Path, *, verify_hash: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load ONLY visible prompts (never touches keys.jsonl)."""
    manifest = load_panel_manifest(panel_dir)
    prompts_path = panel_dir / "prompts.jsonl"
    if verify_hash:
        expected = manifest.get("sha256", {}).get("prompts.jsonl")
        actual = sha256_file(prompts_path)
        if expected and actual != expected:
            raise ValueError(f"prompts.jsonl checksum mismatch: expected {expected}, got {actual}")
    prompts = _read_jsonl(prompts_path)
    seen: set[str] = set()
    for p in prompts:
        pid = p.get("id")
        if not isinstance(pid, str) or not pid or pid in seen:
            raise ValueError(f"Invalid or duplicate prompt id: {pid!r}")
        if "reference_answer" in p or "tests" in p or "rubric" in p or "checks" in p:
            raise ValueError(f"Private key field leaked into prompts.jsonl for {pid!r}")
        seen.add(pid)
    return prompts, manifest


def load_panel_keys(panel_dir: Path, *, verify_hash: bool = True) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load private answer keys and verify manifest hash."""
    manifest = load_panel_manifest(panel_dir)
    keys_path = panel_dir / "keys.jsonl"
    if verify_hash:
        expected = manifest.get("sha256", {}).get("keys.jsonl")
        actual = sha256_file(keys_path)
        if expected and actual != expected:
            raise ValueError(f"keys.jsonl checksum mismatch: expected {expected}, got {actual}")
    keys_list = _read_jsonl(keys_path)
    keys: dict[str, dict[str, Any]] = {}
    for k in keys_list:
        kid = k.get("id")
        if not isinstance(kid, str) or not kid or kid in keys:
            raise ValueError(f"Invalid or duplicate key id: {kid!r}")
        keys[kid] = k
    return keys, manifest


def verify_panel_join(
    prompts: list[dict[str, Any]],
    keys: dict[str, dict[str, Any]],
) -> None:
    """Require an exact one-to-one ID join between prompts and keys."""
    prompt_ids = {p["id"] for p in prompts}
    key_ids = set(keys.keys())
    if prompt_ids != key_ids:
        missing = sorted(prompt_ids - key_ids)[:5]
        extra = sorted(key_ids - prompt_ids)[:5]
        raise ValueError(f"Prompt/key ID mismatch: missing_keys={missing}, extra_keys={extra}")
    for p in prompts:
        k = keys[p["id"]]
        if k.get("dataset") != p.get("dataset") or k.get("primary_intent") != p.get("primary_intent"):
            raise ValueError(f"Metadata mismatch between prompt and key for {p['id']!r}")


# ---------------------------------------------------------------------------
# Isolated Lua 5.4 WASM runner & trusted grading harness
# ---------------------------------------------------------------------------

_LUA_TRUSTED_ENV_PREAMBLE = """
local __H_copy = function(tbl)
  local out = {}
  for k, v in pairs(tbl) do out[k] = v end
  return out
end
local __H_assert = assert
local __H_error = error
local __H_pcall = pcall
local __H_xpcall = xpcall
local __H_type = type
local __H_pairs = pairs
local __H_ipairs = ipairs
local __H_next = next
local __H_select = select
local __H_tonumber = tonumber
local __H_tostring = tostring
local __H_rawequal = rawequal
local __H_rawget = rawget
local __H_rawset = rawset
local __H_rawlen = rawlen
local __H_getmetatable = getmetatable
local __H_setmetatable = setmetatable
local __H_table = __H_copy(table)
local __H_string = __H_copy(string)
local __H_math = __H_copy(math)
local __H_utf8 = __H_copy(utf8)
local __H_coroutine = __H_copy(coroutine)
local __H_sub_env = {
  _VERSION = _VERSION,
  assert = assert, error = error, ipairs = ipairs, pairs = pairs,
  next = next, pcall = pcall, xpcall = xpcall, select = select,
  getmetatable = getmetatable, setmetatable = setmetatable,
  rawget = rawget, rawset = rawset, rawequal = rawequal, rawlen = rawlen,
  type = type, tonumber = tonumber, tostring = tostring, print = print,
  math = __H_copy(math), table = __H_copy(table), string = __H_copy(string),
  utf8 = __H_copy(utf8), coroutine = __H_copy(coroutine),
}
__H_sub_env._G = __H_sub_env
"""


def run_lua_wasm(
    source: str,
    wasm_path: Path = DEFAULT_LUA_WASM,
    *,
    worker_path: Path = DEFAULT_LUA_WORKER,
    timeout_s: float = 2.0,
) -> tuple[str, str]:
    """Run one Lua 5.4 chunk inside the pinned Wasmoon WASM worker.

    Returns (status, output) where status is one of:
      "ok", "syntax", "error", "timeout", "infra_unavailable".
    """
    node_bin = shutil.which("node")
    if not node_bin or not Path(wasm_path).is_file() or not Path(worker_path).is_file():
        return "infra_unavailable", f"Missing node={node_bin!r}, wasm={wasm_path}, worker={worker_path}"
    try:
        proc = subprocess.run(
            [node_bin, str(worker_path), str(wasm_path)],
            input=source,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", "")},
        )
    except subprocess.TimeoutExpired:
        return "timeout", "Lua execution timeout"
    except OSError as exc:
        return "infra_unavailable", f"OS error launching Lua worker: {exc}"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        if "memory limit" in err.lower():
            return "error", err
        return "infra_unavailable", f"Lua worker exited with {proc.returncode}: {err[:200]}"
    try:
        status, output = json.loads(proc.stdout)
    except (ValueError, TypeError) as exc:
        return "infra_unavailable", f"Malformed Lua worker JSON: {exc}"
    return str(status), str(output)


def _check_lua_syntax(code: str, wasm_path: Path, worker_path: Path, timeout_s: float) -> tuple[str, str]:
    """Compile-check a Lua snippet without executing it (also prevents lexical wrapper escape)."""
    return run_lua_wasm(f"if false then\n{code}\nend\n", wasm_path, worker_path=worker_path, timeout_s=timeout_s)


def _run_lua_code_with_tests(
    code: str,
    entry_name: str,
    tests: str,
    wasm_path: Path,
    worker_path: Path,
    timeout_s: float,
    *,
    is_module_return: bool = False,
) -> tuple[str, str]:
    """Execute submission in isolated _ENV, then run trusted tests outside submission _ENV."""
    syn_status, syn_msg = _check_lua_syntax(code, wasm_path, worker_path, timeout_s)
    if syn_status != "ok":
        return syn_status, syn_msg

    if is_module_return:
        bind_line = f"local {entry_name} = __H_sub_ret"
    else:
        bind_line = f"local {entry_name} = __H_sub_env[{json.dumps(entry_name)}]"

    harness = (
        _LUA_TRUSTED_ENV_PREAMBLE
        + "\nlocal __H_sub_ret = (function(_ENV)\n"
        + code
        + "\nend)(__H_sub_env)\n"
        + "local assert, error, pcall, xpcall, type = __H_assert, __H_error, __H_pcall, __H_xpcall, __H_type\n"
        + "local pairs, ipairs, next, select = __H_pairs, __H_ipairs, __H_next, __H_select\n"
        + "local tonumber, tostring, rawequal = __H_tonumber, __H_tostring, __H_rawequal\n"
        + "local rawget, rawset, rawlen = __H_rawget, __H_rawset, __H_rawlen\n"
        + "local getmetatable, setmetatable = __H_getmetatable, __H_setmetatable\n"
        + "local table, string, math, utf8, coroutine = __H_table, __H_string, __H_math, __H_utf8, __H_coroutine\n"
        + bind_line
        + "\n"
        + tests
        + "\n"
    )
    return run_lua_wasm(harness, wasm_path, worker_path=worker_path, timeout_s=timeout_s)


def _run_lua_tests_against_impl(
    impl_code: str,
    entry_name: str,
    submitted_tests: str,
    wasm_path: Path,
    worker_path: Path,
    timeout_s: float,
) -> tuple[str, str]:
    """Execute submitted test assertions against a trusted implementation with assertion counting."""
    syn_status, syn_msg = _check_lua_syntax(submitted_tests, wasm_path, worker_path, timeout_s)
    if syn_status != "ok":
        return syn_status, syn_msg

    harness = (
        _LUA_TRUSTED_ENV_PREAMBLE
        + "\n"
        + impl_code
        + "\n"
        + "local __H_assert_calls = 0\n"
        + "local function __H_counted_assert(v, ...)\n"
        + "  __H_assert_calls = __H_assert_calls + 1\n"
        + "  return __H_assert(v, ...)\n"
        + "end\n"
        + f"__H_sub_env[{json.dumps(entry_name)}] = {entry_name}\n"
        + "__H_sub_env.assert = __H_counted_assert\n"
        + "(function(_ENV)\n"
        + submitted_tests
        + "\nend)(__H_sub_env)\n"
        + "__H_assert(__H_assert_calls >= 1, 'no assertions executed')\n"
    )
    return run_lua_wasm(harness, wasm_path, worker_path=worker_path, timeout_s=timeout_s)


def _extract_lua_code(answer: str, output_format: str) -> tuple[str | None, str | None]:
    """Check Lua answer format and return (code, error_reason)."""
    if not answer or not answer.strip():
        return None, "empty_answer"
    if CONTROL_RE.search(answer):
        return None, "control_token"
    if output_format == "sentence_and_code":
        blocks = FENCED_LUA_RE.findall(answer)
        if len(blocks) != 1 or not blocks[0].strip():
            return None, "expected_single_lua_fence"
        if answer.lstrip().startswith("```") or not answer.rstrip().endswith("```"):
            return None, "expected_leading_sentence_and_closing_fence"
        return blocks[0], None
    if "```" in answer:
        return None, "unexpected_fence"
    return answer, None


def grade_lua_item(
    prompt: dict[str, Any],
    key: dict[str, Any],
    generation: dict[str, Any],
    *,
    wasm_path: Path = DEFAULT_LUA_WASM,
    worker_path: Path = DEFAULT_LUA_WORKER,
    timeout_s: float = 2.0,
    rubric_decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Grade one Lua item strictly from saved generation and private key."""
    intent = prompt["primary_intent"]
    raw = generation["raw_text"]
    eos = bool(generation["eos"])
    base: dict[str, Any] = {
        "id": prompt["id"],
        "dataset": "lua",
        "primary_intent": intent,
        "family_id": key["family_id"],
        "eos": eos,
        "stop": generation["stop"],
        "new_tokens": generation["new_tokens"],
    }
    if not eos or generation["stop"] != "eos":
        return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": False, "reason": "cap_hit"}

    if intent == "predict":
        if "```" in raw:
            return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": False, "reason": "unexpected_fence"}
        expected = key["expected_stdout"]
        ok = raw == expected
        return {
            **base,
            "grading_status": "machine_graded",
            "passed": ok,
            "format_ok": True,
            "reason": "ok" if ok else "stdout_mismatch",
        }

    if intent in ("explain", "clarify"):
        if not raw.strip() or CONTROL_RE.search(raw):
            return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": False, "reason": "empty_or_control"}
        if "```" in raw:
            return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": False, "reason": "unexpected_fence"}
        if intent == "clarify" and (raw.count("?") != 1 or not raw.strip().endswith("?")):
            return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": False, "reason": "expected_single_question"}
        if rubric_decision is not None and rubric_decision.get("passed") is not None:
            return {
                **base,
                "grading_status": "rubric_reviewed",
                "passed": bool(rubric_decision["passed"]),
                "format_ok": True,
                "reason": str(rubric_decision.get("reason", "rubric_reviewed")),
            }
        return {
            **base,
            "grading_status": "rubric_pending",
            "passed": None,
            "format_ok": True,
            "reason": "awaiting_blinded_rubric_review",
        }

    if intent == "test":
        code, fmt_err = _extract_lua_code(raw, "code")
        if fmt_err is not None or code is None:
            return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": False, "reason": fmt_err or "bad_format"}
        if "assert" not in code:
            return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": False, "reason": "missing_assert"}

        entry = key["entry_name"]
        for impl_name in ("reference", "alternate"):
            st, out = _run_lua_tests_against_impl(key[impl_name], entry, code, wasm_path, worker_path, timeout_s)
            if st == "infra_unavailable":
                return {**base, "grading_status": "infra_unavailable", "passed": None, "format_ok": True, "reason": out}
            if st != "ok":
                return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": True, "reason": f"{impl_name}_{st}:{out[:120]}"}

        st_mut, out_mut = _run_lua_tests_against_impl(key["mutant"], entry, code, wasm_path, worker_path, timeout_s)
        if st_mut == "infra_unavailable":
            return {**base, "grading_status": "infra_unavailable", "passed": None, "format_ok": True, "reason": out_mut}
        if st_mut != "error" or "assert" not in out_mut.lower():
            return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": True, "reason": f"mutant_survived:{st_mut}:{out_mut[:120]}"}
        return {**base, "grading_status": "machine_graded", "passed": True, "format_ok": True, "reason": "ok"}

    # implement / fix / edit
    out_fmt = key.get("output_format", "code")
    code, fmt_err = _extract_lua_code(raw, out_fmt)
    if fmt_err is not None or code is None:
        return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": False, "reason": fmt_err or "bad_format"}

    st, out = _run_lua_code_with_tests(
        code,
        key["entry_name"],
        key["tests"],
        wasm_path,
        worker_path,
        timeout_s,
        is_module_return=bool(key.get("is_module_return", False)),
    )
    if st == "infra_unavailable":
        return {**base, "grading_status": "infra_unavailable", "passed": None, "format_ok": True, "reason": out}
    if st != "ok":
        return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": True, "reason": f"lua_{st}:{out[:120]}"}
    return {**base, "grading_status": "machine_graded", "passed": True, "format_ok": True, "reason": "ok"}


# ---------------------------------------------------------------------------
# Assistant grading
# ---------------------------------------------------------------------------


def _check_assistant_rules(answer: str, rules: dict[str, Any], messages: list[dict[str, str]]) -> tuple[bool, str]:
    """Apply deterministic assistant rules. Returns (ok, reason)."""
    if not isinstance(answer, str) or not answer.strip() or CONTROL_RE.search(answer):
        return False, "empty_or_control"

    if "exact" in rules and answer != rules["exact"]:
        return False, "exact_mismatch"

    if "json_value" in rules:
        if "```" in answer:
            return False, "unexpected_fence_in_json"
        try:
            parsed = json.loads(answer, object_pairs_hook=unique_json_pairs)
        except ValueError as exc:
            return False, f"invalid_json:{exc}"
        if not strict_json_equal(parsed, rules["json_value"]):
            return False, "json_value_or_type_mismatch"

    if rules.get("requires_revision"):
        prior_assistants = [m["content"] for m in messages if m["role"] == "assistant"]
        if prior_assistants and " ".join(prior_assistants[-1].split()) == " ".join(answer.split()):
            return False, "stale_multiturn_reply"

    if rules.get("shorter_than_first"):
        prior_assistants = [m["content"] for m in messages if m["role"] == "assistant"]
        if prior_assistants and len(answer.split()) >= len(prior_assistants[-1].split()):
            return False, "not_shorter_than_first"

    if rules.get("ordered_terms"):
        remaining = answer.casefold()
        for term in rules["ordered_terms"]:
            _, found, remaining = remaining.partition(str(term).casefold())
            if not found:
                return False, f"missing_or_out_of_order:{term}"

    for group in rules.get("contains", []):
        if not any(word.casefold() in answer.casefold() for word in str(group).split("|")):
            return False, f"missing_required:{group}"

    for banned in rules.get("avoid", []):
        if str(banned).casefold() in answer.casefold():
            return False, f"forbidden_content:{banned}"

    if rules.get("question") and (answer.count("?") != 1 or not answer.strip().endswith("?")):
        return False, "expected_single_question"

    if "sentences" in rules:
        text = re.sub(r"(?i)\b(mr|mrs|ms|dr|prof)\.(?=\s+\w)", r"\1", answer.strip())
        text = re.sub(r"\b([aApP])\.[mM]\.(?=\s+[a-z])", r"\1m", text)
        sentences = re.split(r"(?<=[.?!])\s+", text)
        if len(sentences) != int(rules["sentences"]):
            return False, f"sentence_count:{len(sentences)}!={rules['sentences']}"

    if "lines" in rules:
        lines = answer.splitlines()
        if len(lines) != int(rules["lines"]):
            return False, f"line_count:{len(lines)}!={rules['lines']}"

    if "max_words" in rules and len(answer.split()) > int(rules["max_words"]):
        return False, f"word_limit:{len(answer.split())}>{rules['max_words']}"

    if "exact_words" in rules and len(answer.split()) != int(rules["exact_words"]):
        return False, f"exact_words:{len(answer.split())}!={rules['exact_words']}"

    if "start" in rules and not answer.startswith(str(rules["start"])):
        return False, "prefix_mismatch"

    if "verbs" in rules:
        lines = answer.splitlines()
        verbs = rules["verbs"]
        line_words = int(rules["line_words"])
        if len(lines) != len(verbs) or any(
            len(line.split()) != line_words or line.split()[0] != verb or not re.fullmatch(r"[A-Za-z ]+", line)
            for verb, line in zip(verbs, lines, strict=True)
        ):
            return False, "imperative_lines_mismatch"

    return True, "ok"


def grade_assistant_item(
    prompt: dict[str, Any],
    key: dict[str, Any],
    generation: dict[str, Any],
    *,
    rubric_decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Grade one Assistant item strictly from saved generation and private key."""
    intent = prompt["primary_intent"]
    raw = generation["raw_text"]
    eos = bool(generation["eos"])
    base: dict[str, Any] = {
        "id": prompt["id"],
        "dataset": "assistant",
        "primary_intent": intent,
        "family_id": key["family_id"],
        "eos": eos,
        "stop": generation["stop"],
        "new_tokens": generation["new_tokens"],
    }
    if not eos or generation["stop"] != "eos":
        return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": False, "reason": "cap_hit"}

    rules = key.get("checks", {})
    ok, reason = _check_assistant_rules(raw, rules, prompt["messages"])
    if not ok:
        return {**base, "grading_status": "machine_graded", "passed": False, "format_ok": False, "reason": reason}

    grading_mode = key.get("grading_mode", "machine")
    if grading_mode == "blinded_rubric":
        if rubric_decision is not None and rubric_decision.get("passed") is not None:
            return {
                **base,
                "grading_status": "rubric_reviewed",
                "passed": bool(rubric_decision["passed"]),
                "format_ok": True,
                "reason": str(rubric_decision.get("reason", "rubric_reviewed")),
            }
        return {
            **base,
            "grading_status": "rubric_pending",
            "passed": None,
            "format_ok": True,
            "reason": "awaiting_blinded_rubric_review",
        }

    return {**base, "grading_status": "machine_graded", "passed": True, "format_ok": True, "reason": "ok"}


def grade_item(
    prompt: dict[str, Any],
    key: dict[str, Any],
    generation: dict[str, Any],
    *,
    wasm_path: Path = DEFAULT_LUA_WASM,
    worker_path: Path = DEFAULT_LUA_WORKER,
    timeout_s: float = 2.0,
    rubric_decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if prompt["dataset"] == "lua":
        return grade_lua_item(
            prompt,
            key,
            generation,
            wasm_path=wasm_path,
            worker_path=worker_path,
            timeout_s=timeout_s,
            rubric_decision=rubric_decision,
        )
    if prompt["dataset"] == "assistant":
        return grade_assistant_item(prompt, key, generation, rubric_decision=rubric_decision)
    raise ValueError(f"Unsupported dataset: {prompt['dataset']!r}")


# ---------------------------------------------------------------------------
# Greedy generation & separate teacher-forced answer NLL
# ---------------------------------------------------------------------------


@torch.no_grad()
def greedy_generate_one(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_ids: list[int],
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Greedy decode from a fresh KV cache using shared model_api settings."""
    if not prompt_ids:
        raise ValueError("Empty prompt_ids")
    if len(prompt_ids) + max_new_tokens > model.cfg.max_seq_len:
        raise ValueError(
            f"Prompt ({len(prompt_ids)}) + cap ({max_new_tokens}) exceeds model max_seq_len ({model.cfg.max_seq_len})"
        )

    eos_id, _, _, _ = special_token_ids(tokenizer)
    eval_kw = evaluation_kwargs(model)
    use_bf16 = device.type == "cuda"
    cache_dtype = torch.bfloat16 if use_bf16 else torch.float32
    cache = model.make_cache(
        batch_size=1,
        max_seq_len=len(prompt_ids) + max_new_tokens,
        dtype=cache_dtype,
        device=device,
        **eval_kw,
    )

    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    emitted: list[int] = []
    stop = "limit"
    eos_hit = False
    t_start = time.perf_counter()
    t_prefilled = t_start

    for step in range(max_new_tokens):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            hidden, _ = final_hidden(model, x, cache=cache, **eval_kw)
            logits = F.linear(hidden[:, -1], model.tok_emb.weight)
        next_tok = int(logits.argmax(dim=-1).item())
        if step == 0:
            t_prefilled = time.perf_counter()
        emitted.append(next_tok)
        if next_tok == eos_id:
            eos_hit = True
            stop = "eos"
            break
        x = torch.tensor([[next_tok]], dtype=torch.long, device=device)

    t_end = time.perf_counter()
    answer_ids = emitted[:-1] if eos_hit else emitted
    raw_text = tokenizer.decode(answer_ids, skip_special_tokens=False)
    return {
        "prompt_tokens": len(prompt_ids),
        "token_ids": emitted,
        "new_tokens": len(emitted),
        "raw_text": raw_text,
        "eos": eos_hit,
        "stop": stop,
        "prefill_s": t_prefilled - t_start,
        "decode_s": t_end - t_prefilled,
    }


@torch.no_grad()
def teacher_forced_answer_nll(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_ids: list[int],
    reference_answer: str,
    device: torch.device,
) -> tuple[float, int]:
    """Compute summed FP32 cross-entropy over reference answer tokens + EOS (uncached)."""
    eos_id, _, _, _ = special_token_ids(tokenizer)
    ans_ids = list(tokenizer.encode(reference_answer, add_special_tokens=False).ids)
    target_ids = ans_ids + [eos_id]
    seq = prompt_ids + target_ids[:-1]
    if len(seq) > model.cfg.max_seq_len:
        raise ValueError(f"Reference sequence length {len(seq)} exceeds max_seq_len {model.cfg.max_seq_len}")
    eval_kw = evaluation_kwargs(model)
    use_bf16 = device.type == "cuda"
    x = torch.tensor([seq], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        hidden, _ = final_hidden(model, x, **eval_kw)
    sup_h = hidden[0, len(prompt_ids) - 1 :]
    logits = F.linear(sup_h, model.tok_emb.weight)
    loss_sum = F.cross_entropy(
        logits.float(),
        torch.tensor(target_ids, dtype=torch.long, device=device),
        reduction="sum",
    )
    return float(loss_sum.item()), len(target_ids)


def generate_panel(
    model: torch.nn.Module,
    tokenizer: Any,
    panel_dir: Path,
    device: torch.device,
    *,
    verify_hash: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate greedy completions for every prompt in panel_dir WITHOUT reading keys.jsonl."""
    prompts, manifest = load_panel_prompts(panel_dir, verify_hash=verify_hash)
    model.eval()
    generations: list[dict[str, Any]] = []
    for p in prompts:
        _, prompt_ids = encode_prompt_prefix(p["id"], p["messages"], tokenizer)
        cap = int(p.get("max_new_tokens", generation_cap_for_intent(p["primary_intent"])))
        gen = greedy_generate_one(model, tokenizer, prompt_ids, cap, device)
        generations.append(
            {
                "id": p["id"],
                "dataset": p["dataset"],
                "split": p["split"],
                "primary_intent": p["primary_intent"],
                "max_new_tokens": cap,
                **gen,
            }
        )
    return generations, manifest


def evaluate_panel(
    model: torch.nn.Module,
    tokenizer: Any,
    panel_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    ckpt_meta: dict[str, Any] | None = None,
    wasm_path: Path = DEFAULT_LUA_WASM,
    worker_path: Path = DEFAULT_LUA_WORKER,
    timeout_s: float = 2.0,
    rubric_decisions: dict[str, dict[str, Any]] | None = None,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Generate (prompts-only), save raw generations, grade against keys, and score teacher-forced NLL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Strictly prompt-only generation
    generations, manifest = generate_panel(model, tokenizer, panel_dir, device, verify_hash=verify_hash)
    gen_path = out_dir / "generations.jsonl"
    gen_path.write_text(
        "".join(json.dumps(g, ensure_ascii=False) + "\n" for g in generations),
        encoding="utf-8",
    )

    # 2. Load keys ONLY after raw generations are persisted
    prompts, _ = load_panel_prompts(panel_dir, verify_hash=verify_hash)
    keys, _ = load_panel_keys(panel_dir, verify_hash=verify_hash)
    verify_panel_join(prompts, keys)

    gen_by_id = {g["id"]: g for g in generations}
    graded_rows: list[dict[str, Any]] = []
    for p in prompts:
        pid = p["id"]
        k = keys[pid]
        g = gen_by_id[pid]
        grade = grade_item(
            p,
            k,
            g,
            wasm_path=wasm_path,
            worker_path=worker_path,
            timeout_s=timeout_s,
            rubric_decision=(rubric_decisions or {}).get(pid),
        )
        # Separate teacher-forced reference answer NLL
        _, prompt_ids = encode_prompt_prefix(pid, p["messages"], tokenizer)
        ref_nll, ref_tokens = teacher_forced_answer_nll(model, tokenizer, prompt_ids, k["reference_answer"], device)
        grade["target_nll"] = ref_nll
        grade["target_tokens"] = ref_tokens
        grade["target_nll_per_token"] = ref_nll / max(1, ref_tokens)
        graded_rows.append(grade)

    grades_path = out_dir / "grades.jsonl"
    grades_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in graded_rows),
        encoding="utf-8",
    )

    summary = summarize_grades(
        graded_rows,
        panel_manifest=manifest,
        inference=evaluation_kwargs(model),
        ckpt_meta=ckpt_meta,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Aggregation & paired family-cluster bootstrap comparison
# ---------------------------------------------------------------------------


def _aggregate_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    decided = [r for r in rows if r["passed"] is not None]
    passed = sum(1 for r in decided if r["passed"])
    failed = sum(1 for r in decided if not r["passed"])
    rubric_pending = sum(1 for r in rows if r["grading_status"] == "rubric_pending")
    infra_unavail = sum(1 for r in rows if r["grading_status"] == "infra_unavailable")
    eos_count = sum(1 for r in rows if r["eos"])
    cap_count = sum(1 for r in rows if r["stop"] == "limit")
    nll_sum = sum(float(r.get("target_nll", 0.0)) for r in rows)
    tok_sum = sum(int(r.get("target_tokens", 0)) for r in rows)
    return {
        "total": total,
        "decided": len(decided),
        "passed": passed,
        "failed": failed,
        "pass_rate_decided": (passed / len(decided)) if decided else None,
        "pass_rate_all": (passed / total) if total else None,
        "rubric_pending": rubric_pending,
        "infra_unavailable": infra_unavail,
        "eos_count": eos_count,
        "eos_rate": (eos_count / total) if total else None,
        "cap_count": cap_count,
        "cap_rate": (cap_count / total) if total else None,
        "target_nll_sum": nll_sum,
        "target_tokens": tok_sum,
        "target_nll_per_token": (nll_sum / tok_sum) if tok_sum > 0 else None,
    }


def summarize_grades(
    rows: list[dict[str, Any]],
    *,
    panel_manifest: dict[str, Any] | None = None,
    inference: dict[str, Any] | None = None,
    ckpt_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_dataset: dict[str, Any] = {}
    for ds in sorted({r["dataset"] for r in rows}):
        ds_rows = [r for r in rows if r["dataset"] == ds]
        intents: dict[str, Any] = {}
        for intent in sorted({r["primary_intent"] for r in ds_rows}):
            intents[intent] = _aggregate_group([r for r in ds_rows if r["primary_intent"] == intent])
        by_dataset[ds] = {
            "overall": _aggregate_group(ds_rows),
            "by_intent": intents,
        }
    return {
        "grading_version": GRADING_VERSION,
        "panel_version": (panel_manifest or {}).get("version"),
        "panel_split": (panel_manifest or {}).get("split"),
        "panel_hashes": (panel_manifest or {}).get("sha256", {}),
        "inference": inference or {},
        "ckpt_meta": ckpt_meta or {},
        "overall": _aggregate_group(rows),
        "datasets": by_dataset,
    }


def _family_cluster_bootstrap_ci(
    paired_rows: list[tuple[dict[str, Any], dict[str, Any]]],
    metric_fn,
    *,
    n_boot: int = 2000,
    seed: int = 1729,
) -> list[float] | None:
    """95% percentile CI by resampling whole family_id clusters within a dataset."""
    by_fam: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for b, p in paired_rows:
        by_fam[str(b["family_id"])].append((b, p))
    families = sorted(by_fam.keys())
    if not families:
        return None
    rng = random.Random(seed)
    samples: list[float] = []
    n_fam = len(families)
    for _ in range(n_boot):
        chosen = [by_fam[families[rng.randrange(n_fam)]] for _ in range(n_fam)]
        flat = [pair for cluster in chosen for pair in cluster]
        val = metric_fn(flat)
        if val is not None:
            samples.append(val)
    if not samples:
        return None
    samples.sort()
    lo = samples[int(0.025 * (len(samples) - 1))]
    hi = samples[int(0.975 * (len(samples) - 1))]
    return [lo, hi]


def _delta_pass_rate(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> float | None:
    decided = [(b, p) for b, p in pairs if b["passed"] is not None and p["passed"] is not None]
    if not decided:
        return None
    return sum(int(bool(p["passed"])) - int(bool(b["passed"])) for b, p in decided) / float(len(decided))


def _delta_nll_per_token(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> float | None:
    toks = sum(int(b.get("target_tokens", 0)) for b, _ in pairs)
    if toks <= 0:
        return None
    diff = sum(float(p.get("target_nll", 0.0)) - float(b.get("target_nll", 0.0)) for b, p in pairs)
    return diff / float(toks)


def compare_instruction_runs(
    baseline_dir: Path,
    primary_dir: Path,
    *,
    n_boot: int = 2000,
    seed: int = 1729,
) -> dict[str, Any]:
    """Compare two evaluated instruction runs strictly paired by ID with family-resampling CIs."""
    base_sum = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    prim_sum = json.loads((primary_dir / "summary.json").read_text(encoding="utf-8"))
    if base_sum.get("panel_hashes") != prim_sum.get("panel_hashes"):
        raise ValueError("Cannot compare runs from different frozen panel hashes")
    if base_sum.get("inference") != prim_sum.get("inference"):
        raise ValueError(
            f"Inference settings differ: baseline={base_sum.get('inference')} vs primary={prim_sum.get('inference')}"
        )

    base_rows = {r["id"]: r for r in _read_jsonl(baseline_dir / "grades.jsonl")}
    prim_rows = {r["id"]: r for r in _read_jsonl(primary_dir / "grades.jsonl")}
    if set(base_rows.keys()) != set(prim_rows.keys()):
        raise ValueError("Paired comparison requires identical item ID sets")

    ids = sorted(base_rows.keys())
    all_pairs = [(base_rows[i], prim_rows[i]) for i in ids]

    def summarize_pairs(pairs: list[tuple[dict[str, Any], dict[str, Any]]], *, with_ci: bool) -> dict[str, Any]:
        b_agg = _aggregate_group([b for b, _ in pairs])
        p_agg = _aggregate_group([p for _, p in pairs])
        decided = [(b, p) for b, p in pairs if b["passed"] is not None and p["passed"] is not None]
        improved = sum(1 for b, p in decided if (not b["passed"]) and p["passed"])
        regressed = sum(1 for b, p in decided if b["passed"] and (not p["passed"]))
        both_pass = sum(1 for b, p in decided if b["passed"] and p["passed"])
        both_fail = sum(1 for b, p in decided if (not b["passed"]) and (not p["passed"]))
        d_rate = _delta_pass_rate(pairs)
        d_nll = _delta_nll_per_token(pairs)
        out: dict[str, Any] = {
            "total": len(pairs),
            "paired_decided": len(decided),
            "baseline_passed": b_agg["passed"],
            "primary_passed": p_agg["passed"],
            "delta_passed": p_agg["passed"] - b_agg["passed"],
            "baseline_pass_rate": b_agg["pass_rate_decided"],
            "primary_pass_rate": p_agg["pass_rate_decided"],
            "delta_pass_rate": d_rate,
            "improved": improved,
            "regressed": regressed,
            "both_pass": both_pass,
            "both_fail": both_fail,
            "baseline_rubric_pending": b_agg["rubric_pending"],
            "primary_rubric_pending": p_agg["rubric_pending"],
            "baseline_infra_unavailable": b_agg["infra_unavailable"],
            "primary_infra_unavailable": p_agg["infra_unavailable"],
            "baseline_eos_rate": b_agg["eos_rate"],
            "primary_eos_rate": p_agg["eos_rate"],
            "baseline_cap_rate": b_agg["cap_rate"],
            "primary_cap_rate": p_agg["cap_rate"],
            "baseline_nll_per_token": b_agg["target_nll_per_token"],
            "primary_nll_per_token": p_agg["target_nll_per_token"],
            "delta_nll_per_token": d_nll,
        }
        if with_ci:
            out["delta_pass_rate_ci95"] = _family_cluster_bootstrap_ci(
                pairs, _delta_pass_rate, n_boot=n_boot, seed=seed
            )
            out["delta_nll_per_token_ci95"] = _family_cluster_bootstrap_ci(
                pairs, _delta_nll_per_token, n_boot=n_boot, seed=seed + 1
            )
        return out

    datasets_out: dict[str, Any] = {}
    for ds in sorted({b["dataset"] for b, _ in all_pairs}):
        ds_pairs = [(b, p) for b, p in all_pairs if b["dataset"] == ds]
        intents_out: dict[str, Any] = {}
        for intent in sorted({b["primary_intent"] for b, _ in ds_pairs}):
            i_pairs = [(b, p) for b, p in ds_pairs if b["primary_intent"] == intent]
            intents_out[intent] = summarize_pairs(i_pairs, with_ci=False)
        datasets_out[ds] = {
            "overall": summarize_pairs(ds_pairs, with_ci=True),
            "by_intent": intents_out,
        }

    return {
        "grading_version": GRADING_VERSION,
        "panel_version": base_sum.get("panel_version"),
        "panel_split": base_sum.get("panel_split"),
        "panel_hashes": base_sum.get("panel_hashes"),
        "inference": base_sum.get("inference"),
        "baseline_dir": str(baseline_dir),
        "primary_dir": str(primary_dir),
        "paired_items": len(all_pairs),
        "overall": summarize_pairs(all_pairs, with_ci=True),
        "datasets": datasets_out,
    }


def _load_rubric_decisions(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    rows = _read_jsonl(path)
    return {str(r["id"]): r for r in rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent Lua & assistant instruction evaluator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Generate and grade a checkpoint on an instruction panel")
    p_run.add_argument("--ckpt", type=Path, required=True)
    p_run.add_argument("--panel", type=Path, required=True)
    p_run.add_argument("--tokenizer", type=Path, required=True)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--wasm", type=Path, default=DEFAULT_LUA_WASM)
    p_run.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p_run.add_argument("--kernels", choices=["torch", "custom"], default="torch")
    p_run.add_argument("--rubric-decisions", type=Path, default=None)

    p_cmp = sub.add_parser("compare", help="Compare two evaluated instruction runs paired by ID")
    p_cmp.add_argument("--baseline", type=Path, required=True)
    p_cmp.add_argument("--primary", type=Path, required=True)
    p_cmp.add_argument("--out", type=Path, default=None)
    p_cmp.add_argument("--n-boot", type=int, default=2000)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        device = torch.device(args.device)
        model, ckpt = load_model_from_ckpt(args.ckpt, device=device, kernel_backend=args.kernels)
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        ckpt_meta = {
            "ckpt_path": str(args.ckpt),
            "ckpt_sha256": sha256_file(args.ckpt),
            "tokenizer_sha256": sha256_file(args.tokenizer),
            "arch": ckpt.get("arch"),
            "step": ckpt.get("step"),
            "tokens_seen": ckpt.get("tokens_seen"),
        }
        summary = evaluate_panel(
            model,
            tokenizer,
            args.panel,
            args.out,
            device,
            ckpt_meta=ckpt_meta,
            wasm_path=args.wasm,
            rubric_decisions=_load_rubric_decisions(args.rubric_decisions),
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.cmd == "compare":
        report = compare_instruction_runs(args.baseline, args.primary, n_boot=args.n_boot)
        text = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
        print(text, end="")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
