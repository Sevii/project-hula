"""Interactive terminal chat CLI for Project Hula SFT checkpoints (Shrew16 and native models)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import load_model_from_ckpt
from shared.model_api import evaluation_kwargs, final_hidden
from shared.posttrain.format import render_prefix, special_token_ids


def _sample_next(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    *,
    seen_tokens: list[int] | None = None,
    rep_penalty: float = 1.0,
) -> int:
    scores = logits.float().clone()
    if rep_penalty != 1.0 and seen_tokens:
        for tid in set(seen_tokens):
            if scores[tid] > 0:
                scores[tid] /= rep_penalty
            else:
                scores[tid] *= rep_penalty
    if temperature <= 0.0:
        return int(scores.argmax(dim=-1).item())
    probs = F.softmax(scores / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = cdf - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        picked = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_idx.gather(-1, picked).item())
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def generate_reply(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    messages: list[dict[str, str]],
    *,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    rep_penalty: float = 1.0,
    stream: bool = True,
) -> tuple[str, str]:
    """Generate one reply using the exact SFT `User\\n...\\nAssistant\\n` format."""
    eos_id, _, _, _ = special_token_ids(tokenizer)
    prefix = render_prefix(messages)
    prompt_ids = list(tokenizer.encode(prefix, add_special_tokens=False).ids)

    max_prompt = model.cfg.max_seq_len - max_new_tokens
    if max_prompt <= 0:
        raise ValueError(f"max_new_tokens={max_new_tokens} >= model max_seq_len={model.cfg.max_seq_len}")
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]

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
    printed = ""
    stop_reason = "limit"

    for _ in range(max_new_tokens):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            hidden, _ = final_hidden(model, x, cache=cache, **eval_kw)
            logits = F.linear(hidden[:, -1], model.tok_emb.weight)
        next_tok = _sample_next(
            logits[0],
            temperature=temperature,
            top_p=top_p,
            seen_tokens=emitted,
            rep_penalty=rep_penalty,
        )
        if next_tok == eos_id:
            stop_reason = "eos"
            break
        emitted.append(next_tok)
        if stream:
            full = tokenizer.decode(emitted, skip_special_tokens=False)
            delta = full[len(printed) :]
            if delta:
                print(delta, end="", flush=True)
                printed = full
        x = torch.tensor([[next_tok]], dtype=torch.long, device=device)

    text = tokenizer.decode(emitted, skip_special_tokens=False)
    if stream:
        if len(text) > len(printed):
            print(text[len(printed) :], end="", flush=True)
        print(f"\n[{len(emitted)} tok, stop={stop_reason}]", flush=True)
    return text, stop_reason


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive chat CLI for Hula SFT checkpoints")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("runs/shrew16/shrew16_sft_v9_ep1/ckpt_final.pt"),
        help="Checkpoint path",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/lua_sft/tokenizer.json"),
        help="Tokenizer JSON path",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 for greedy decoding")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--rep-penalty", type=float, default=1.0, help="Repetition penalty (>1.0 discourages loops, e.g. 1.15)")
    parser.add_argument("--single-turn", action="store_true", help="Do not keep conversation history across turns")
    parser.add_argument("--prompt", type=str, default=None, help="Optional one-shot prompt (non-interactive)")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model, ckpt = load_model_from_ckpt(args.ckpt, device=device)
    model.eval()
    eval_kw = evaluation_kwargs(model)

    if args.prompt is not None:
        generate_reply(
            model,
            tokenizer,
            [{"role": "user", "content": args.prompt}],
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            stream=True,
        )
        return 0

    print(
        f"Loaded {ckpt.get('arch', 'model')} from {args.ckpt} on {device} "
        f"(step={ckpt.get('step')}, {eval_kw}, temp={args.temperature})"
    )
    print("Commands: /reset (clear history), /history, /quit\n")

    history: list[dict[str, str]] = []
    while True:
        try:
            user_text = input("User> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in ("/quit", "/exit"):
            break
        if user_text == "/reset":
            history.clear()
            print("(history cleared)\n")
            continue
        if user_text == "/history":
            for m in history:
                print(f"{m['role'].title()}: {m['content']}")
            print()
            continue

        turns = [{"role": "user", "content": user_text}] if args.single_turn else [*history, {"role": "user", "content": user_text}]
        print("Assistant> ", end="", flush=True)
        reply, _ = generate_reply(
            model,
            tokenizer,
            turns,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            stream=True,
        )
        print()
        if not args.single_turn:
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": reply})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
