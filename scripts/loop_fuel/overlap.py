"""Read pinned evaluation inputs locally. Persist counts and digests only."""

import hashlib
import json
import re
from pathlib import Path

from tokenizers import Tokenizer

from shared.evaluation.manifest import validate as validate_quick

from .lua import unwrap
from .schema import (
    BOOL,
    LUA,
    LUA_EVAL,
    PRONTO,
    ROOT,
    TOKENIZER,
    TOKENIZER_SHA,
    check,
    digest,
    sides,
)
from .structure import bbh_expression, boolean_key, lua_key

EVAL = ROOT / "data/eval"
QUICK = EVAL / "quick_mid_2048_v1.json"
QUICK_SHA = "6493756dbe402d0b5815422fc57f8d660f5e479e1e7f48d9fed67e0e8e57b819"
BODIES_558 = EVAL / "math_lua_v1/reference_bodies_558.json"
BODIES_558_SHA = "50e864fd5724cb36ae4f705f1ca83b763138bdf01f045d051d9f6e8a563f0bc4"
_FUNC_NAME_RE = re.compile(r"\b(?:local\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
LUA_HASHES = {
    "test_ood": "2da7ce26c6a3190d02c0f55043584dc84e8b227c73fe56f179f01041441513d3",
    "val_id": "ed7d089c7710495ccb8c64a9449d5c373c2ef523610073d57e4d25c4972c08bb",
    "val_pairs": "f08d28e7a925be84e23a0a21ded95415a945e148c6ecd0b9a0700e6643943a7d",
}


def normalize(text):
    return " ".join(text.casefold().split())


def sha(text):
    return hashlib.sha256(text.encode()).digest()


def spans(text):
    words = text.split()
    for i in range(len(words) - 11):
        yield " ".join(words[i : i + 12])


def strings(obj, tok):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for name, value in obj.items():
            if (
                name in ("prefix", "ids")
                and isinstance(value, list)
                and value
                and type(value[0]) is int
            ):
                yield tok.decode(value, skip_special_tokens=False)
            else:
                yield from strings(value, tok)
    elif isinstance(obj, list):
        for value in obj:
            yield from strings(value, tok)


class Exclusions:
    def __init__(self):
        self.exact = set()
        self.normal = set()
        self.ngrams = set()
        self.proofs = set()
        self.boolean_trees = set()
        self.lua_programs = set()
        self.body_norm_hashes = set()
        self.body_struct_hashes = set()
        self.eval_func_names = set()
        self.body_count = 0
        self.sources = {}
        self.missing = []
        self.complete = False

    def add(self, text):
        self.exact.add(sha(text))
        norm = normalize(text)
        self.normal.add(norm)
        self.ngrams.update(spans(norm))

    def overlaps(self, text):
        norm = normalize(text)
        return (
            sha(text) in self.exact
            or norm in self.normal
            or any(s in self.ngrams for s in spans(norm))
        )

    def screen(self, row):
        prompt = row["prompt"]
        check(row.get("family_id") not in self.proofs, "held-out proof family")
        check(not self.overlaps(prompt), "held-out prompt or 12-word span")
        if row["family"] == BOOL:
            expr = prompt.removeprefix("Evaluate: ").removesuffix("\nAnswer:")
            check(boolean_key(expr) not in self.boolean_trees, "held-out Boolean tree")
        if row["family"] == LUA:
            prompt = unwrap(prompt)[1]
            check(not self.overlaps(prompt), "held-out Lua program")
            check(
                lua_key(prompt) not in self.lua_programs, "renamed held-out Lua program"
            )
        if row["family"] == "lua_plan_to_code":
            body = row["answer"]
            check(not self.overlaps(body), "held-out Lua reference body")
            norm_h = hashlib.sha256(normalize(body).encode("utf-8")).hexdigest()
            struct_h = hashlib.sha256(
                json.dumps(lua_key(body), separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            check(norm_h not in self.body_norm_hashes, "held-out reference body norm hash")
            check(struct_h not in self.body_struct_hashes, "held-out reference body struct hash")
            check(lua_key(body) not in self.lua_programs, "renamed held-out Lua program")
            match = _FUNC_NAME_RE.search(prompt)
            if match:
                check(
                    match.group(1) not in self.eval_func_names,
                    "held-out eval function name",
                )
        if row["family"] == "code_trace_to_output":
            norm_h = hashlib.sha256(normalize(prompt).encode("utf-8")).hexdigest()
            struct_h = hashlib.sha256(
                json.dumps(lua_key(prompt), separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            check(norm_h not in self.body_norm_hashes, "held-out reference body norm hash")
            check(struct_h not in self.body_struct_hashes, "held-out reference body struct hash")
        return normalize(prompt)

    def pin(self, path, expected):
        check(
            path.is_file() and path.stat().st_size > 0,
            f"missing evaluation input: {path}",
        )
        check(digest(path) == expected, f"digest mismatch: {path}")
        self.sources["/".join(path.parts[-3:])] = expected

    def load(self, tok, quick=QUICK, allow_missing_quick=False):
        if quick.exists() or not allow_missing_quick:
            self.pin(quick, QUICK_SHA)
            manifest = json.loads(quick.read_text())
            check(manifest["tokenizer"] == TOKENIZER_SHA, "Quick tokenizer mismatch")
            for item in validate_quick(manifest, "mid"):
                for text in strings(item, tok):
                    self.add(text)
            for ids in manifest["calibration"].values():
                self.add(tok.decode(ids, skip_special_tokens=False))
        else:
            self.missing.append(QUICK.name)
        math = EVAL / "math_lua_v1"
        bundles = [
            (math, "28ae86529cf083c994c089541713d6b72c1c7d8527665e64d5570825366847f8"),
            (
                PRONTO,
                "25df65eae0ce19f5c8d4d97aab9181f56819512e25609f1073afce7b98e7d896",
            ),
            (
                EVAL / "instructions_v1/dev",
                "fa637f1138af081b17e2d92ab31d199126ccfbe9fdb3dea1be7824e5d908f39d",
            ),
            (
                EVAL / "instructions_v1/test",
                "6fb7c5bb126497def25d5e656f67e801c5500bc1d8acf564773a40bd9d81d132",
            ),
        ]
        for root, expected in bundles:
            path = root / "manifest.json"
            self.pin(path, expected)
            manifest = json.loads(path.read_text())
            parts = ("dev", "test_in_range", "test_depth") if root == PRONTO else ("",)
            for part in parts:
                for kind in ("prompts", "keys"):
                    rel = Path(part) / f"{kind}.jsonl"
                    expected = (
                        manifest[kind]
                        if root == math
                        else (
                            manifest["files" if root == PRONTO else "sha256"][str(rel)]
                        )
                    )
                    self.pin(root / rel, expected)
                    with (root / rel).open() as stream:
                        for line in stream:
                            obj = json.loads(line)
                            if (
                                root == math
                                and kind == "prompts"
                                and obj["task"] == "boolean_expressions"
                            ):
                                self.boolean_trees.add(
                                    boolean_key(bbh_expression(obj["prompt"]))
                                )
                            if root == PRONTO and kind == "keys":
                                self.proofs.add(obj["family_id"])
                            for text in strings(obj, tok):
                                self.add(text)
        for name, expected in LUA_HASHES.items():
            path = LUA_EVAL / f"{name}.jsonl"
            self.pin(path, expected)
            with path.open() as stream:
                for line in stream:
                    for side in sides(json.loads(line)):
                        self.add(side["prompt"])
                        code = unwrap(side["prompt"])[1]
                        self.add(code)
                        self.lua_programs.add(lua_key(code))
        self.pin(BODIES_558, BODIES_558_SHA)
        bodies_doc = json.loads(BODIES_558.read_text())
        entries = bodies_doc.get("entries", {})
        check(
            bodies_doc.get("count") == 558 and len(entries) == 558,
            "incomplete 558 reference-body index",
        )
        for entry in entries.values():
            self.body_norm_hashes.add(entry["body_norm_sha256"])
            self.body_struct_hashes.add(entry["body_struct_sha256"])
            if entry.get("func_name"):
                self.eval_func_names.add(entry["func_name"])
        self.body_count = len(entries)
        # These cardinalities are fixed by the pinned evaluation files above.
        check(len(self.boolean_trees) == 219, "incomplete BBH Boolean index")
        check(len(self.lua_programs) == 14178, "incomplete Lua execution index")
        check(self.body_count == 558, "incomplete 558 reference-body index")
        self.complete = not self.missing
        return self


def tokenizer():
    check(digest(TOKENIZER) == TOKENIZER_SHA, "wrong pilot tokenizer")
    return Tokenizer.from_file(str(TOKENIZER))
