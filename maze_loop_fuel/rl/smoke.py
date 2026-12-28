"""Disposable optimizer checks on a real 50M architecture, with no model downloads."""

import gc
import time

import torch

from models.mantis_hive.config import MANTIS_HIVE_EXACT_PARAMS, MantisHiveModelConfig
from models.mantis_hive.model import MantisHiveTransformer
from scripts.loop_fuel.schema import check

from . import lua
from .boards import batch_id
from .policy import Policy
from .train import MODES, optimizer, reinforce, tokenizer


def smoke(roster, *, device, workers):
    lua.preflight()
    tok = tokenizer()
    starts = roster.schedule(steps=1, batch_size=1, source="games", seed=1729)[0]
    result = {
        "arch": "mantis_hive",
        "init": "random",
        "cycles": 4,
        "device": device,
        "batch_id": batch_id(starts),
        "saved_weights": False,
        "seed": 1729,
        "modes": {},
    }
    for mode in MODES:
        started = time.monotonic()
        torch.manual_seed(1729)
        model = MantisHiveTransformer(MantisHiveModelConfig(default_eval_cycles=4)).to(
            device
        )
        result["parameters"] = model.count_parameters()
        check(
            result["parameters"] == MANTIS_HIVE_EXACT_PARAMS,
            "Unexpected Hive dimensions",
        )
        policy = Policy(model, tok, microbatch=2, max_tokens=8)
        opt = optimizer(model, 3e-6)
        before = model.tok_emb.weight.detach().clone()
        torch.manual_seed(1729)
        rolls = policy.rollout(mode, starts, 4, workers=workers)
        metrics = reinforce(policy, opt, rolls)
        delta = (model.tok_emb.weight.detach() - before).norm().item()
        if mode != "lua":
            check(
                metrics["updated"] and 0 < delta < float("inf"),
                f"No finite {mode} update",
            )
        elif not metrics["updated"]:
            # An untrained 8-token decoder usually writes four invalid programs.
            # Independently check its cached sampling and full-sequence gradient.
            d = rolls[0].decisions[0]
            lp = policy.rescore([d])
            metrics["free_decode_logp_delta"] = abs(lp.item() - d.logp) / len(d.gen_ids)
            check(
                metrics["free_decode_logp_delta"] < (0.2 if policy.bf16 else 0.005),
                "Free decode and replay disagree",
            )
            lp.sum().backward()
            grad = model.tok_emb.weight.grad.norm().item()
            check(
                0 < grad < float("inf") and delta == 0,
                "Invalid no-op or decoder gradient",
            )
            metrics["free_decode_test_grad"] = grad
            del lp
        result["modes"][mode] = dict(
            **metrics,
            embedding_delta=delta,
            stops=[r.report()["stops"] for r in rolls],
            seconds=time.monotonic() - started,
        )
        del before, model, opt, policy
        gc.collect()
    return result


def program_smoke(roster, *, device, workers):
    """Teach the disposable model two valid Lua examples, then sample without constraints."""
    from ..lua_policy.generate import PREFIX
    from .policy import Decision

    lua.preflight()
    torch.manual_seed(1729)
    started = time.monotonic()
    model = MantisHiveTransformer(MantisHiveModelConfig(default_eval_cycles=4)).to(
        device
    )
    policy = Policy(model, tokenizer(), microbatch=2, max_tokens=64, temperature=0.75)
    examples = []
    for order in ("SEWN", "ESWN"):
        body = (
            f'  for d in ("{order}"):gmatch(".") do\n'
            "    if h[#h][d] > 0 then return d end\n  end\nend"
        )
        examples.append(
            Decision(policy.encode(PREFIX), policy.encode(body) + [policy.eos], 0.0)
        )
    opt = optimizer(model, 3e-4)
    losses = []
    for step in range(32):
        opt.zero_grad(set_to_none=True)
        loss = -policy.rescore(examples).sum() / sum(len(d.gen_ids) for d in examples)
        losses.append(loss.item())
        if step % 4 == 0:
            print(f"warm-up {step}  CE {loss.item():.5f}", flush=True)
        if loss.item() < 0.026:
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    del opt, loss
    model.zero_grad(set_to_none=True)
    before = model.tok_emb.weight.detach().clone()
    starts = roster.schedule(steps=1, batch_size=1, source="games", seed=1729)[0]
    torch.manual_seed(1729)
    rolls = policy.rollout("lua", starts, 6, workers=workers)
    metrics = reinforce(policy, optimizer(model, 3e-6), rolls)
    return dict(
        **metrics,
        arch=model.ARCH,
        parameters=model.count_parameters(),
        device=device,
        seed=1729,
        cycles=4,
        warmup_ce=losses,
        saved_weights=False,
        batch_id=batch_id(starts),
        embedding_delta=(model.tok_emb.weight.detach() - before).norm().item(),
        candidates=[r.report() for r in rolls],
        seconds=time.monotonic() - started,
    )
