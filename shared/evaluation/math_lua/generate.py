"""Greedy native checkpoint inference followed by reference-conditioned diagnostics."""

import time
import uuid

import torch
from tokenizers import Tokenizer

from models import load_model_from_ckpt
from shared.model_api import evaluation_kwargs
from shared.posttrain.format import encode_prompt_prefix

from ..manifest import digest, fingerprint
from ..runner import check_tokenizer
from ..scoring import decode, nll
from .grading import choices
from .lua import ROOT
from .runner import describe, grade_run, output_dir, save_generations
from .suite import BBH, LUA, VERSION, load_keys, load_prompts


def code_hash():
    return fingerprint(
        {
            str(p.relative_to(ROOT)): digest(p)
            for folder in ("models", "shared")
            for p in (ROOT / folder).rglob("*.py")
        }
    )


def inference_settings(model, passes):
    if getattr(model, "ARCH", "") == "gecko50":
        if model.cfg.mode == "ctrl_nonlooped" and passes not in (None, 1):
            raise ValueError("The Gecko control has only one pass")
        return {"n_passes": passes or model.cfg.default_eval_passes}
    if passes is not None:
        raise ValueError("--passes is for Gecko50 only")
    return evaluation_kwargs(model)


def prepare_inputs(prompts, tok, context, *, chat=False):
    """Encode only visible prompts, without auto-truncation, before any inference."""
    tok.no_truncation()
    tok.no_padding()
    if tok.token_to_id("<|eos|>") is None:
        raise ValueError("Tokenizer must define <|eos|>")
    special = {i for i, token in tok.get_added_tokens_decoder().items() if token.special}
    inputs = []
    for p in prompts:
        text = p["prompt"]
        if chat:
            text, ids = encode_prompt_prefix(p["id"], [{"role": "user", "content": text}], tok)
        else:
            ids = tok.encode(text, add_special_tokens=False).ids
        if not ids or special.intersection(ids) or tok.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f"Unsafe or lossy encoding of {p['id']}")
        if len(ids) + p["cap"] > context:
            raise ValueError(f"{p['id']} exceeds context {context} with its generation budget")
        inputs.append(ids)
    return inputs


def diagnostic(model, tok, ids, item, key, device, settings, split):
    task = item["task"]
    if task in LUA or split == "bbh3" or task == "gsm8k":
        return {}
    start = time.perf_counter()
    target = key["answer"]
    alternatives = choices(task) if task in BBH else [target]
    scores, lengths = {}, {}
    for answer in alternatives:
        suffix = tok.encode(" " + answer + "\n", add_special_tokens=False).ids
        lengths[answer] = len(suffix)
        scores[answer] = -nll(model, ids, suffix, device, inference=settings)
    result = {
        "target_nll": -scores[target],
        "target_tokens": lengths[target],
        "diagnostic_s": time.perf_counter() - start,
    }
    if task in BBH:
        result["choice_logp"] = scores
    return result


@torch.inference_mode()
def run(args):
    start = time.perf_counter()
    if args.chat and args.split != "pilot":
        raise ValueError("Use --chat only for a separate pilot")
    manifest, prompts = load_prompts(args.bundle, args.split)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tok = Tokenizer.from_file(str(args.tokenizer))
    checksum = digest(args.tokenizer)
    if args.tokenizer_sha256 and args.tokenizer_sha256 != checksum:
        raise ValueError("Wrong tokenizer digest")
    model, state = load_model_from_ckpt(args.ckpt, device)
    verified = check_tokenizer(model.cfg, state, checksum, tok)
    if not verified and not args.tokenizer_sha256:
        raise ValueError("Legacy checkpoint: specify the original --tokenizer-sha256")
    settings = inference_settings(model, args.passes)
    context = model.cfg.max_seq_len
    inputs = prepare_inputs(prompts, tok, context, chat=args.chat)
    meta = dict(
        version=VERSION,
        manifest_hash=digest(args.bundle / "manifest.json"),
        split=args.split,
        step=state.get("step", 0),
        checkpoint_hash=digest(args.ckpt),
        ckpt=str(args.ckpt),
        arch=getattr(model, "ARCH", "loop30"),
        model_mode=model.cfg.mode,
        inference=settings,
        context_length=context,
        tokenizer=checksum,
        chat=args.chat,
        tokenizer_provenance="checkpoint" if verified else "explicit",
        generation_id=uuid.uuid4().hex,
        environment={
            "torch": str(torch.__version__),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "precision": "bf16" if device.type == "cuda" else "fp32",
        },
        code_hash=code_hash(),
        **describe(prompts),
    )
    del state
    out = output_dir(args.output or args.ckpt.parent, meta)
    gens = []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        t = time.perf_counter()
        for index, (p, ids) in enumerate(zip(prompts, inputs, strict=True)):
            if index % 25 == 0:
                print(f"{out}: {index}/{len(prompts)}", flush=True)
            pred = decode(
                model, tok, ids, p["task"], device, cap=p["cap"], stops=p["stops"], inference=settings
            )
            gens.append(dict(id=p["id"], prompt_tokens=len(ids), **pred))
        meta["generation_s"] = time.perf_counter() - t
        # The model has finished every free-running answer before opening the answer file.
        keys = load_keys(args.bundle, manifest)
        for g, p, ids in zip(gens, prompts, inputs, strict=True):
            g.update(diagnostic(model, tok, ids, p, keys[p["id"]], device, settings, args.split))
    meta["peak_vram_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    meta["inference_elapsed_s"] = time.perf_counter() - start
    save_generations(out, meta, gens)
    del model
    return grade_run(args, meta, out, prompts, keys, gens)
