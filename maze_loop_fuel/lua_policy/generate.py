"""Generate a single reusable Lua policy. No board or answer goes into this prompt."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from scripts.loop_fuel.schema import check, digest
from shared.evaluation.instructions import greedy_generate_one
from shared.evaluation.runner import check_tokenizer
from shared.model_api import evaluation_kwargs

from .. import OUTPUT, PATH_A, PATH_A_SHA, TOKENIZER, TOKENIZER_SHA

PREFIX = """-- Lua 5.4. Pick one move in a maze. Return "N", "E", "S" or "W".
-- h is an array of observations. h[#h] is the current cell.
-- Each row has x,y and distances N,E,S,W. Zero means wall.
-- Older rows also have move. Each move travels one cell.
-- N decreases y, E increases x, S increases y, W decreases x.
-- Move toward (gx,gy) if visible in a straight line.
-- Otherwise go to an unvisited neighbor, or backtrack toward
-- the nearest visited cell with an unvisited neighbor.
local function decide(h, gx, gy)
"""


@torch.inference_mode()
def generate(ckpt, folder):
    device = torch.device("cpu")
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(TOKENIZER))
    checksum = digest(ckpt)
    model, state = load_model_from_ckpt(ckpt, device)
    check(digest(TOKENIZER) == TOKENIZER_SHA, "unexpected tokenizer")
    check(
        check_tokenizer(model.cfg, state, TOKENIZER_SHA, tok) or checksum == PATH_A_SHA,
        "unverified legacy tokenizer",
    )
    model.eval()
    result = greedy_generate_one(
        model, tok, tok.encode(PREFIX, add_special_tokens=False).ids, 640, device
    )
    text = result.pop("raw_text")
    result.pop("token_ids")
    code = PREFIX + text
    out = OUTPUT / "lua_policy" / folder
    out.mkdir(parents=True, exist_ok=False)
    (out / "candidate.lua").write_text(code)
    info = {
        "checkpoint": str(ckpt),
        "sha256": checksum,
        "arch": model.ARCH,
        "inference": evaluation_kwargs(model),
        "tokenizer": TOKENIZER_SHA,
        "prefix": PREFIX,
        **result,
    }
    (out / "generation.json").write_text(json.dumps(info, indent=2) + "\n")
    print(model.ARCH, result["stop"], result["new_tokens"], out)
    print(text[:500])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("--ckpt", type=Path, default=PATH_A)
    args = cli.parse_args()
    if not args.name.isidentifier() or args.name == "reference":
        cli.error("expected a new output name")
    generate(args.ckpt, args.name)
