"""Follow-up evaluation & plasticity fork worker for the saved 300M Loop30 Stage-0 v2 checkpoints.

Runs three tightly controlled studies on the exact saved 300M raw checkpoints
(`S_rsmuon`, `E384_rsmuon`, `G_v2_wide_rsmuon` from batch `5d68ddee79e54c2d910ca4f213d9bfdf`):

  1. `eval-raw` (Zero new training):
     - Audits both sides of the historical 600-pair Lua panel, the disjoint 1,200-pair
       confirmation panel, and the 1,200-pair identical-first-lookup pointer stress panel
       against the actual `kestrel_v3` Lua training shards.
     - Re-verifies loaded 300M checkpoints against archived Prose+Lua BPB and scores all three
       arms on the 1,200-pair confirmation panel, the 12-cell identical-first-lookup pointer
       stress panel, and the 4-family `bridge_220k` zero-CoT validation set.

  2. `sft` (Reasoning + Lua SFT plasticity fork, 4 matched arms):
     - `S_sft_adamw`, `E384_sft_adamw`, `G_sft_adamw` (unfrozen rail, drop-in AdamW), and
       `G_sft_rail_safe` (frozen ballast rail `d_star=511` + scaled rail-input LR).
     - Exact same 16,000 paired zero-CoT examples (32,000 rows: 4,000 pairs each of
       `lua_exec_trace`, `pointer_chasing_trace`, `syllogism_multi_template`, `bool_expr_tree`
       from audited `bridge_220k/train.jsonl`, 0 overlaps with eval panels).
     - Measures task plasticity (bridge val, 588-pair PrOntoQA, 600 + 1,200 Lua, 1,200 pointer
       stress) AND retention (Prose+Lua BPB, `SpineCos`, `eff_rank`, rail drift, knockout).

  3. `stage2` (FLOP-matched Loop30 Stage-2 recurrence fork, 6 matched arms):
     - `{S, E384, G} x {s2a_2pass (50.0M tok, v0.2 warm gates + unshared P2 norms),
                        s2b_1pass (73.6M tok, exact FLOP-matched 1-pass continuation)}`
     - Draws strictly unseen `kestrel_v3` continuation blocks past the exact 300M cursor.
     - Measures document-isolated Prose+Lua BPB, `wloss_no_pqa`, Lua (600 + 1,200 + 1,200 ptr),
       588-pair PrOntoQA, `SpineCos`/knockout, Pass-2 gate openings, and `disable_p2` ablation.
"""

from __future__ import annotations

from contextlib import contextmanager
import argparse
import copy
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from models.kestrel25.config import Kestrel25TrainConfig
from models.kestrel25.data import (
    EASY_DOMAINS,
    budget_plan,
    training_loader,
    validation_data,
    verify_manifest,
)
from models.kestrel25.train import _build_role_weights
from models.loop30.config import (
    LOOP30_INIT_GATE_BIAS_P1,
    LOOP30_STAGE1_EXACT_PARAMS,
    Loop30ModelConfig,
)
from models.loop30.model import Loop30Transformer
from scripts.loop30_stage0_worker import (
    TOKENIZER_PATH,
    build_eval_cohorts,
    read_json,
    v3_data_cfg,
    write_json,
)
from shared.data import PairedDomainShardStream
from shared.evaluation.lua_exec import check_lua_exec
from shared.evaluation.manifest import fingerprint
from shared.optim import (
    cosine_lr_at_step,
    evaluate_val_losses,
    weighted_cross_entropy_sum_and_z_loss,
    wsd_lr_at_tokens,
)
from shared.spectral_graft import prontoqa, recipient_eval
from shared.spectral_graft.cohorts import DOMAINS, document_lengths
from shared.spectral_graft.lua_panels import (
    audit_panels_against_v3_shards,
    paired_slice_bootstrap,
    summarize_scored_panel,
)
from shared.spectral_graft.pilot import inventory
from shared.spectral_graft.rail_safe_muon import (
    RailSafeNorMuonAdamW,
    build_loop30_rail_safe_param_groups,
)
from shared.spectral_graft.stage0_loop30 import Stage0Layout, make_layout

PARENT_ARMS = ("S_rsmuon", "E384_rsmuon", "G_v2_wide_rsmuon")
SFT_ARMS = ("S_sft_adamw", "E384_sft_adamw", "G_sft_adamw", "G_sft_rail_safe")
STAGE2_ARMS = (
    "S_s2b_1pass",
    "S_s2a_2pass",
    "E384_s2b_1pass",
    "E384_s2a_2pass",
    "G_s2b_1pass",
    "G_s2a_2pass",
)
SFT_FAMILIES = (
    "lua_exec_trace",
    "pointer_chasing_trace",
    "syllogism_multi_template",
    "bool_expr_tree",
)
LOOP30_V02_INIT_GATE_BIAS_P2 = math.log(0.10 / 0.90)  # -2.1972245773362196 -> sigmoid = 0.10


def _parent_for_sft(arm: str) -> str:
    if arm.startswith("S_"):
        return "S_rsmuon"
    if arm.startswith("E384_"):
        return "E384_rsmuon"
    if arm.startswith("G_"):
        return "G_v2_wide_rsmuon"
    raise ValueError(f"Unknown SFT arm: {arm}")


def _parent_and_mode_for_stage2(arm: str) -> tuple[str, str]:
    parent = _parent_for_sft(arm)
    mode = "two_pass_gated" if arm.endswith("_2pass") else "one_pass"
    return parent, mode


def _load_parent_checkpoint(
    source_root: Path,
    parent_arm: str,
    *,
    mode: str = "one_pass",
    device: torch.device,
) -> tuple[Loop30Transformer, Stage0Layout, dict[str, Any]]:
    ckpt_path = source_root / "arms" / parent_arm / "ckpt_final.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing saved 300M checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    sd = ckpt["model_state_dict"]

    if mode == "one_pass":
        mcfg = Loop30ModelConfig(mode="one_pass", max_seq_len=2048, intra_doc_mask=True, eos_id=1)
        model = Loop30Transformer(mcfg).to(device).float()
        assert model.count_parameters() == LOOP30_STAGE1_EXACT_PARAMS
        model.load_state_dict(sd, strict=True)
    elif mode == "two_pass_gated":
        mcfg = Loop30ModelConfig(
            mode="two_pass_gated",
            max_seq_len=2048,
            intra_doc_mask=False,
            eos_id=1,
            init_gate_bias_p1=LOOP30_INIT_GATE_BIAS_P1,
            init_gate_bias_p2=LOOP30_V02_INIT_GATE_BIAS_P2,
            unshare_pass2_norms=True,
        )
        model = Loop30Transformer(mcfg).to(device).float()
        model.load_from_one_pass_state(sd)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    arm_b0 = meta["arms"][parent_arm].get("b0")
    layout = make_layout(mcfg.d_model, int(meta["rank"]), meta["readout_mode"], b0=arm_b0)
    return model, layout, meta


@contextmanager
def _eval_pass2_ref(model: Loop30Transformer):
    """Temporarily route Pass-2 hybrid attention to exact reference math for variable-length evals.

    Prevents FlexAttention from recompiling a new Triton kernel for each distinct document/prompt length,
    while keeping fixed-length T=2048 training on fast compiled FlexAttention.
    """
    if model.cfg.mode != "two_pass_gated":
        yield
        return
    prev = model.kernels.overrides.get("pass2_attn")
    model.kernels.overrides["pass2_attn"] = "ref"
    try:
        yield
    finally:
        if prev is None:
            model.kernels.overrides.pop("pass2_attn", None)
        else:
            model.kernels.overrides["pass2_attn"] = prev


def _extract_cohort_documents(cohort: dict[str, Any]) -> list[torch.Tensor]:
    """Unpack individual EOS-delimited documents in exact `document_bits` order."""
    x, mask = cohort["tokens"], cohort["mask"]
    docs: list[torch.Tensor] = []
    for r in range(x.shape[0]):
        row_m = mask[r]
        if not row_m.any():
            continue
        padded = F.pad(row_m.to(torch.int8), (1, 1))
        diff = padded[1:] - padded[:-1]
        starts = (diff == 1).nonzero(as_tuple=False).squeeze(-1).tolist()
        ends = (diff == -1).nonzero(as_tuple=False).squeeze(-1).tolist()
        for s, e in zip(starts, ends, strict=True):
            assert s >= 1, "Cohort mask must exclude first context token"
            docs.append(x[r, s - 1 : e].clone())
    return docs


@torch.inference_mode()
def bits_per_byte_doc_isolated(
    model: Loop30Transformer,
    cohort: dict[str, Any],
    *,
    document_bits: list[float] | None = None,
    gate_override: dict[str, Any] | None = None,
) -> float:
    """Exact document-isolated BPB compatible with BOTH `one_pass` and `two_pass_gated`.

    Evaluates each document in its own independent sequence (zero cross-document attention),
    guaranteeing apples-to-apples scoring across 1-pass and 2-pass models.
    """
    docs = _extract_cohort_documents(cohort)
    nbytes = int(cohort["bytes"])
    device = model.tok_emb.weight.device
    was_training = model.training
    model.eval()
    nll_total = 0.0
    try:
        with _eval_pass2_ref(model):
            for doc in docs:
                ids = doc.unsqueeze(0).to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits, _, _ = model(
                        ids[:, :-1],
                        intra_doc_mask=False,
                        use_flex_mask=False,
                        gate_override=gate_override,
                    )
                    assert logits is not None
                loss_sum = float(
                    F.cross_entropy(logits[0].float(), ids[0, 1:], reduction="sum").double().item()
                )
                nll_total += loss_sum
                if document_bits is not None:
                    document_bits.append(loss_sum / math.log(2.0))
    finally:
        model.train(was_training)
    return nll_total / (math.log(2.0) * nbytes)


def eval_cohorts_doc_isolated(
    model: Loop30Transformer,
    cohorts: dict[str, Any],
    *,
    want_docs: bool = False,
    gate_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    docs = {d: [] for d in DOMAINS}
    scores = {
        d: bits_per_byte_doc_isolated(
            model,
            cohorts[d],
            document_bits=docs[d] if want_docs else None,
            gate_override=gate_override,
        )
        for d in DOMAINS
    }
    tot_bytes = cohorts["all"]["bytes"]
    overall = sum(scores[d] * cohorts[d]["bytes"] for d in DOMAINS) / tot_bytes
    pc_bytes = cohorts["prose"]["bytes"] + cohorts["lua_starcoder"]["bytes"]
    prose_code = (
        scores["prose"] * cohorts["prose"]["bytes"]
        + scores["lua_starcoder"] * cohorts["lua_starcoder"]["bytes"]
    ) / pc_bytes
    reserved = bits_per_byte_doc_isolated(model, cohorts["reserved"], gate_override=gate_override)
    out: dict[str, Any] = {
        "bpb": round(overall, 6),
        "prose_code_bpb": round(prose_code, 6),
        "domain_bpb": {d: round(scores[d], 6) for d in DOMAINS},
        "reserved_bpb": round(reserved, 6),
    }
    if want_docs:
        out["document_bits"] = docs
    return out


@torch.inference_mode()
def score_lua_panel_loop30(
    model: Loop30Transformer,
    tok: Tokenizer,
    pairs: Sequence[dict[str, Any]],
    *,
    batch_size: int = 64,
    gate_override: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Exact greedy 12-token + EOS Lua scorer for 1-pass and 2-pass Loop30, recording predictions."""
    result = [{k: p[k] for k in ("pair_id", "hops") if k in p} for p in pairs]
    by_length: dict[int, list[tuple[int, str, list[int], str]]] = defaultdict(list)
    for i, p in enumerate(pairs):
        for side in ("a", "b"):
            prompt, answer = p[side]
            by_length[len(prompt)].append((i, side, prompt, answer))

    eos = tok.token_to_id("<|eos|>")
    device = model.tok_emb.weight.device
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    was_training = model.training
    model.eval()
    try:
        with _eval_pass2_ref(model):
            for grouped in by_length.values():
                for st in range(0, len(grouped), batch_size):
                    batch = grouped[st : st + batch_size]
                    bsz = len(batch)
                    plen = len(batch[0][2])
                    x = torch.tensor([row[2] for row in batch], dtype=torch.long, device=device)
                    cache = model.make_cache(batch_size=bsz, max_seq_len=plen + 16, dtype=dtype, device=device)
                    gen_cols: list[torch.Tensor] = []
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        logits, _, _ = model(x, cache=cache, gate_override=gate_override)
                        assert logits is not None
                        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        gen_cols.append(nxt)
                        for _ in range(11):
                            logits, _, _ = model(nxt, cache=cache, gate_override=gate_override)
                            assert logits is not None
                            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                            gen_cols.append(nxt)
                    gen_ids = torch.cat(gen_cols, dim=1).tolist()
                    for (i, side, _, answer), ids in zip(batch, gen_ids, strict=True):
                        ended = eos in ids
                        text = tok.decode(ids[: ids.index(eos)] if ended else ids, skip_special_tokens=False)
                        ok = check_lua_exec(answer, text, ended) == "exact_match"
                        result[i][side] = ok
                        result[i][f"pred_{side}"] = text.strip()
                        result[i][f"ended_{side}"] = ended
    finally:
        model.train(was_training)
    for r in result:
        r["both"] = bool(r["a"] and r["b"])
    return result


@torch.inference_mode()
def measure_spine_and_knockout_compat(
    model: Loop30Transformer,
    layout: Stage0Layout,
    cohort_all: dict[str, Any],
    probe: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Spine retention + Dual-Organ Knockout compatible with both 1-pass and 2-pass Loop30."""
    was_training = model.training
    model.eval()
    try:
        with _eval_pass2_ref(model):
            pre_final: list[torch.Tensor] = []
            hook = model.final_norm.register_forward_pre_hook(
                lambda _m, args: pre_final.append(args[0][0].detach().float())
            )
            chunks: list[torch.Tensor] = []
            try:
                for i in probe["val_idx"]:
                    ids = list(probe["t_ids_list"][i])
                    if not ids:
                        continue
                    pre_final.clear()
                    t_in = torch.tensor([ids], dtype=torch.long, device=device)
                    model.forward_hidden(t_in, intra_doc_mask=False, use_flex_mask=False)
                    chunks.append(pre_final[-1])
            finally:
                hook.remove()

            x = torch.cat(chunks, dim=0)
            r_sl, f_sl, sp_sl = layout.readout_slice, layout.free_slice, layout.spine_slice
            tgt = torch.from_numpy(probe["H_cons_last"][probe["val_mask"]]).to(device=device, dtype=torch.float32)
            spine_cos = (
                float((x[:, r_sl] * tgt).sum() / (x[:, r_sl].norm() * tgt.norm()).clamp_min(1e-9))
                if len(tgt) == len(x)
                else float("nan")
            )
            e_sp = float(x[:, sp_sl].square().sum().item())
            e_ro = float(x[:, r_sl].square().sum().item()) if r_sl != sp_sl else 0.0
            e_fr = float(x[:, f_sl].square().sum().item())
            dial_resid_pct = 100.0 * e_fr / max(1e-9, e_sp + e_ro + e_fr)

            x_nr = x[:, : layout.rail_start]
            x_nr = x_nr - x_nr.mean(dim=0, keepdim=True)
            p = torch.linalg.svdvals(x_nr).square()
            p = p / p.sum().clamp_min(1e-12)
            eff_rank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())

            emb_rail = model.tok_emb.weight[:, layout.d_star].detach().float()
            emb_rail_drift = float((emb_rail - layout.b0).abs().mean().item() / layout.b0)
            resid_rail_drift = float((x[:, layout.d_star] - layout.b0).abs().mean().item() / layout.b0)
            spine_diag = {
                "spine_cos": round(spine_cos, 4),
                "dial_resid_pct": round(dial_resid_pct, 2),
                "eff_rank": round(eff_rank, 2),
                "emb_rail_drift": round(emb_rail_drift, 5),
                "resid_rail_drift": round(resid_rail_drift, 5),
            }

            # Document-isolated Dual-Organ Knockout (works identically for 1-pass and 2-pass).
            docs = _extract_cohort_documents(cohort_all)
            nbytes = int(cohort_all["bytes"])
            d_m = model.cfg.d_model
            keep_intact = torch.ones(d_m, device=device, dtype=torch.float32)
            keep_no_spine = torch.ones(d_m, device=device, dtype=torch.float32)
            keep_no_spine[sp_sl] = 0.0
            keep_no_spine[r_sl] = 0.0
            keep_no_free = torch.ones(d_m, device=device, dtype=torch.float32)
            keep_no_free[f_sl] = 0.0
            masks = {"intact": keep_intact, "del_spine": keep_no_spine, "del_free": keep_no_free}
            sums = {k: 0.0 for k in masks}
            tok_count = 0
            w_emb = model.tok_emb.weight.float()
            for doc in docs:
                ids = doc.unsqueeze(0).to(device)
                targets = ids[0, 1:]
                tok_count += int(targets.numel())
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    h = model.forward_hidden(ids[:, :-1], intra_doc_mask=False, use_flex_mask=False)[0][0].float()
                for name, m_vec in masks.items():
                    logits = F.linear(h * m_vec[None, :], w_emb)
                    sums[name] += float(F.cross_entropy(logits, targets, reduction="sum").item())

            ko: dict[str, dict[str, float]] = {}
            for name, ce_sum in sums.items():
                nll = ce_sum / max(1, tok_count)
                ko[name] = {
                    "nll": round(nll, 4),
                    "ppl": round(math.exp(min(20.0, nll)), 2),
                    "bpb": round(ce_sum / (math.log(2.0) * nbytes), 5),
                }
            ko["ratios"] = {
                "del_spine_ppl_mult": round(ko["del_spine"]["ppl"] / max(1e-6, ko["intact"]["ppl"]), 2),
                "del_free_ppl_mult": round(ko["del_free"]["ppl"] / max(1e-6, ko["intact"]["ppl"]), 2),
            }
    finally:
        model.train(was_training)
    return spine_diag, ko


@torch.inference_mode()
def eval_bridge_val_zero_cot(
    model: Loop30Transformer,
    tok: Tokenizer,
    bridge_val_path: Path,
    *,
    families: Sequence[str] = SFT_FAMILIES,
    batch_size: int = 64,
    gate_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate zero-CoT greedy exact match on held-out `bridge_220k/val.jsonl` groups."""
    tok.no_truncation()
    tok.no_padding()
    eos = tok.token_to_id("<|eos|>")

    items: list[dict[str, Any]] = []
    with bridge_val_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            fam = row["family"]
            if fam not in families:
                continue
            is_paired = "a" in row and "b" in row
            if is_paired:
                for side in ("a", "b"):
                    p_ids = tok.encode(row[side]["prompt"], add_special_tokens=False).ids
                    items.append(
                        {
                            "group_id": f"{fam}_{idx}",
                            "family": fam,
                            "paired": True,
                            "side": side,
                            "prompt_ids": p_ids,
                            "answer": row[side]["answer"],
                        }
                    )
            else:
                p_ids = tok.encode(row["prompt"], add_special_tokens=False).ids
                items.append(
                    {
                        "group_id": f"{fam}_{idx}",
                        "family": fam,
                        "paired": False,
                        "side": "single",
                        "prompt_ids": p_ids,
                        "answer": row["answer"],
                    }
                )

    by_len: dict[int, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        by_len[len(it["prompt_ids"])].append(i)

    device = model.tok_emb.weight.device
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    was_training = model.training
    model.eval()
    correct_flags = [False] * len(items)
    try:
        with _eval_pass2_ref(model):
            for idxs in by_len.values():
                for st in range(0, len(idxs), batch_size):
                    chunk = idxs[st : st + batch_size]
                    bsz = len(chunk)
                    plen = len(items[chunk[0]]["prompt_ids"])
                    x = torch.tensor([items[i]["prompt_ids"] for i in chunk], dtype=torch.long, device=device)
                    cache = model.make_cache(batch_size=bsz, max_seq_len=plen + 16, dtype=dtype, device=device)
                    gen_cols: list[torch.Tensor] = []
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        logits, _, _ = model(x, cache=cache, gate_override=gate_override)
                        assert logits is not None
                        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        gen_cols.append(nxt)
                        for _ in range(11):
                            logits, _, _ = model(nxt, cache=cache, gate_override=gate_override)
                            assert logits is not None
                            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                            gen_cols.append(nxt)
                    gen_ids = torch.cat(gen_cols, dim=1).tolist()
                    for i, gids in zip(chunk, gen_ids, strict=True):
                        ended = eos in gids
                        txt = tok.decode(gids[: gids.index(eos)] if ended else gids, skip_special_tokens=False)
                        ans = items[i]["answer"]
                        # Match either exact stripped string (and require EOS if Lua exec)
                        if items[i]["family"] == "lua_exec_trace":
                            ok = check_lua_exec(ans, txt, ended) == "exact_match"
                        else:
                            ok = txt.strip() == ans.strip() and ended
                        correct_flags[i] = ok
    finally:
        model.train(was_training)

    per_fam: dict[str, Any] = {}
    tot_items = 0
    tot_item_ok = 0
    tot_pairs = 0
    tot_pair_ok = 0
    for fam in families:
        f_idxs = [i for i, it in enumerate(items) if it["family"] == fam]
        n_it = len(f_idxs)
        n_ok = sum(int(correct_flags[i]) for i in f_idxs)
        groups: dict[str, list[bool]] = defaultdict(list)
        for i in f_idxs:
            if items[i]["paired"]:
                groups[items[i]["group_id"]].append(correct_flags[i])
        n_p = len(groups)
        n_p_ok = sum(1 for flags in groups.values() if len(flags) == 2 and all(flags))
        per_fam[fam] = {
            "items": n_it,
            "item_correct": n_ok,
            "item_pct": round(100.0 * n_ok / max(1, n_it), 2),
            "pairs": n_p,
            "pair_correct": n_p_ok,
            "pair_pct": round(100.0 * n_p_ok / max(1, n_p), 2),
        }
        tot_items += n_it
        tot_item_ok += n_ok
        tot_pairs += n_p
        tot_pair_ok += n_p_ok

    return {
        "total_items": tot_items,
        "total_item_correct": tot_item_ok,
        "total_item_pct": round(100.0 * tot_item_ok / max(1, tot_items), 2),
        "total_pairs": tot_pairs,
        "total_pair_correct": tot_pair_ok,
        "total_pair_pct": round(100.0 * tot_pair_ok / max(1, tot_pairs), 2),
        "by_family": per_fam,
    }


def _paired_bpb_gain_docs(
    ref_docs: dict[str, list[float]],
    trial_docs: dict[str, list[float]],
    domains: Sequence[str],
    seed: int = 1729,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sample = np.zeros((10000, 2), dtype=np.float64)
    for d in domains:
        pairs = np.column_stack((ref_docs[d], trial_docs[d]))
        for st in range(0, 10000, 500):
            ids = rng.integers(len(pairs), size=(500, len(pairs)))
            sample[st : st + 500] += pairs[ids].sum(axis=1)
    gains = 100.0 * (1.0 - sample[:, 1] / sample[:, 0])
    ref_tot = sum(sum(ref_docs[d]) for d in domains)
    tri_tot = sum(sum(trial_docs[d]) for d in domains)
    return {
        "gain_pct": round(100.0 * (1.0 - tri_tot / ref_tot), 4),
        "ci95_pct": [round(float(x), 4) for x in np.percentile(gains, [2.5, 97.5])],
    }


# ---------------------------------------------------------------------------
# Part 1: Zero-Training Evaluation + Training-Shard Contamination Audit
# ---------------------------------------------------------------------------


def run_eval_raw(
    source_root: Path,
    out_root: Path,
    data_dir: Path,
    lua600_path: Path,
    lua1200_path: Path,
    ptr_stress_path: Path,
    bridge_val_path: Path,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    cfg_data = v3_data_cfg(data_dir, budget_m=300, seed=1729)
    verify_manifest(cfg_data)
    cohorts, _ = build_eval_cohorts(cfg_data, tok)
    probe = torch.load(source_root / "init/spine_probe.pt", map_location="cpu", weights_only=False)

    lua600 = read_json(lua600_path)
    lua1200_bundle = read_json(lua1200_path)
    ptr_bundle = read_json(ptr_stress_path)
    lua1200_pairs = lua1200_bundle["pairs"]
    ptr_pairs = ptr_bundle["pairs"]

    # Build code/key hashes for historical 600-pair panel too so we audit ALL THREE panels against v3 shards.
    from scripts.loop_fuel.lua import unwrap
    from shared.spectral_graft.lua_panels import code_sha, lua_key_sha

    bank_vp = {
        r["pair_id"]: r
        for r in map(json.loads, Path("data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl").read_text().splitlines())
    }
    lua600_audit_rows = []
    for p in lua600:
        r = bank_vp[p["pair_id"]]
        _, ca = unwrap(r["a"]["prompt"])
        _, cb = unwrap(r["b"]["prompt"])
        lua600_audit_rows.append(
            {
                "pair_id": p["pair_id"],
                "code_a_sha": code_sha(ca),
                "code_b_sha": code_sha(cb),
                "key_a_sha": lua_key_sha(ca),
                "key_b_sha": lua_key_sha(cb),
            }
        )

    t_aud = time.perf_counter()
    print("[eval-raw] Scanning v3 Lua training shards for contamination across all 3 panels...", flush=True)
    shard_audit = audit_panels_against_v3_shards(
        data_dir,
        tok,
        {
            "lua_600_historical": lua600_audit_rows,
            "lua_1200_confirmation": lua1200_pairs,
            "pointer_stress_1200": ptr_pairs,
        },
    )
    shard_audit["scan_seconds"] = round(time.perf_counter() - t_aud, 2)
    print(f"[eval-raw] Shard audit done in {shard_audit['scan_seconds']}s: {json.dumps(shard_audit['panels'])}", flush=True)

    raw_dir = out_root / "eval_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    write_json(raw_dir / "shard_contamination_audit.json", shard_audit)

    scored_600: dict[str, list[dict[str, Any]]] = {}
    scored_1200: dict[str, list[dict[str, Any]]] = {}
    scored_ptr: dict[str, list[dict[str, Any]]] = {}
    arm_meta: dict[str, Any] = {}

    for arm in PARENT_ARMS:
        t0 = time.perf_counter()
        model, layout, _ = _load_parent_checkpoint(source_root, arm, mode="one_pass", device=device)
        archived_metrics = read_json(source_root / "arms" / arm / "metrics.json")

        doc_bpb = eval_cohorts_doc_isolated(model, cohorts, want_docs=True)
        spine, ko = measure_spine_and_knockout_compat(model, layout, cohorts["all"], probe, device)
        r600 = score_lua_panel_loop30(model, tok, lua600)
        r1200 = score_lua_panel_loop30(model, tok, lua1200_pairs)
        rptr = score_lua_panel_loop30(model, tok, ptr_pairs)
        bval = eval_bridge_val_zero_cot(model, tok, bridge_val_path)

        write_json(raw_dir / f"{arm}_lua600.json", r600)
        write_json(raw_dir / f"{arm}_lua1200.json", r1200)
        write_json(raw_dir / f"{arm}_ptr_stress.json", rptr)

        scored_600[arm] = r600
        scored_1200[arm] = r1200
        scored_ptr[arm] = rptr
        n600 = sum(1 for r in r600 if r["both"])
        n1200 = sum(1 for r in r1200 if r["both"])
        nptr = sum(1 for r in rptr if r["both"])

        arm_meta[arm] = {
            "weights_sha256": fingerprint(inventory(model)),
            "archived_prose_code_bpb": archived_metrics["prose_code_bpb"],
            "doc_isolated_bpb": {k: v for k, v in doc_bpb.items() if k != "document_bits"},
            "archived_lua600_pairs": archived_metrics["lua_correct_pairs"],
            "rechecked_lua600_pairs": n600,
            "lua1200_pairs": n1200,
            "pointer_stress_pairs": nptr,
            "bridge_val_zero_cot": bval,
            "spine_diag": spine,
            "knockout": ko,
            "eval_seconds": round(time.perf_counter() - t0, 2),
        }
        print(
            f"[eval-raw {arm:16s}] doc_P+L={doc_bpb['prose_code_bpb']:.5f} (arch={archived_metrics['prose_code_bpb']:.5f}) | "
            f"lua600={n600}/600 (arch={archived_metrics['lua_correct_pairs']}) | "
            f"lua1200={n1200}/1200 | ptr_stress={nptr}/1200 | bridge_val={bval['total_item_pct']:.1f}%",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    contrasts = [
        ("G_v2_wide_rsmuon", "E384_rsmuon"),
        ("G_v2_wide_rsmuon", "S_rsmuon"),
        ("E384_rsmuon", "S_rsmuon"),
    ]
    lua1200_summary = summarize_scored_panel(
        scored_1200,
        lua1200_pairs,
        contrasts=contrasts,
        group_keys=("slice", "family"),
        seed=1729,
    )
    ptr_summary = summarize_scored_panel(
        scored_ptr,
        ptr_pairs,
        contrasts=contrasts,
        group_keys=("cell", "size_bucket", "n_hops", "return_type"),
        seed=1729,
    )

    # Also compute strictly shard-decontaminated subsets if any lua_key hit was found in v3 shards.
    clean_summaries: dict[str, Any] = {}
    for pname, rows_meta, scored_map, gkeys in (
        ("lua_1200_confirmation", lua1200_pairs, scored_1200, ("slice", "family")),
        ("pointer_stress_1200", ptr_pairs, scored_ptr, ("cell", "size_bucket", "n_hops", "return_type")),
    ):
        contam_key = set(shard_audit["panels"][pname]["contaminated_pair_ids_key"])
        # Note: if >50 contaminated, re-compute full set from exact scan? Let's keep clean flag accurate:
        if shard_audit["panels"][pname]["lua_key_any_side_pairs"] > 0 and len(contam_key) == shard_audit["panels"][pname]["lua_key_any_side_pairs"]:
            keep_idx = [i for i, r in enumerate(rows_meta) if r["pair_id"] not in contam_key]
            clean_meta = [rows_meta[i] for i in keep_idx]
            clean_scored = {a: [v[i] for i in keep_idx] for a, v in scored_map.items()}
            clean_summaries[pname] = summarize_scored_panel(
                clean_scored, clean_meta, contrasts=contrasts, group_keys=gkeys, seed=1729
            )

    summary = {
        "source_root": str(source_root),
        "lua1200_meta": lua1200_bundle["meta"],
        "pointer_stress_meta": ptr_bundle["meta"],
        "shard_contamination_audit": shard_audit,
        "arms": arm_meta,
        "lua_1200_summary": lua1200_summary,
        "pointer_stress_summary": ptr_summary,
        "clean_subset_summaries": clean_summaries,
    }
    write_json(raw_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Part 2: Matched Zero-CoT Paired SFT Plasticity Fork (4 Arms)
# ---------------------------------------------------------------------------


class RailSafeAdamW(torch.optim.Optimizer):
    """Pure AdamW with optional ballast-rail freeze and 1/(2*sqrt(d)) rail-input LR scaling.

    Used for `G_sft_rail_safe` so the ONLY difference vs `G_sft_adamw` is rail protection
    (zero optimizer-family confound).
    """

    def __init__(
        self,
        model: Loop30Transformer,
        *,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        rail_start: int = 510,
        d_star: int = 511,
        freeze_ballast_rail: bool = True,
    ) -> None:
        d_model = int(model.cfg.d_model)
        groups: list[dict[str, Any]] = []
        in_rail, out_rail, emb, norms = [], [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name == "tok_emb.weight":
                emb.append(p)
            elif p.ndim != 2 or "norm" in name or name.endswith(".bias") or "core_gates" in name:
                norms.append(p)
            elif name.endswith(".wo.weight") or name.endswith(".w_down.weight"):
                assert p.shape[0] == d_model
                out_rail.append(p)
            else:
                assert p.shape[1] == d_model
                in_rail.append(p)
        groups.append({"params": in_rail, "kind": "in_rail", "wd": weight_decay, "lr": lr})
        groups.append({"params": out_rail, "kind": "out_rail", "wd": weight_decay, "lr": lr})
        groups.append({"params": emb, "kind": "emb", "wd": weight_decay, "lr": lr})
        groups.append({"params": norms, "kind": "norms", "wd": 0.0, "lr": lr})
        super().__init__(groups, defaults={})
        self.betas = betas
        self.eps = eps
        self.rail_start = int(rail_start)
        self.d_star = int(d_star)
        self.freeze_ballast_rail = bool(freeze_ballast_rail)

    def set_lr(self, lr: float) -> None:
        for g in self.param_groups:
            g["lr"] = float(lr)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        b1, b2 = self.betas
        eps = self.eps
        rs = self.rail_start
        ds = self.d_star
        for g in self.param_groups:
            lr = float(g["lr"])
            wd = float(g["wd"])
            kind = g["kind"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                st["step"] = st.get("step", 0) + 1
                step_i = st["step"]
                if kind == "in_rail":
                    b0_scale = 1.0 / (2.0 * math.sqrt(float(p.shape[1])))
                    RailSafeNorMuonAdamW._adam_update_tensor(
                        p[:, :rs], grad[:, :rs], st, "main", lr=lr, beta1=b1, beta2=b2, eps=eps, wd=wd, step=step_i
                    )
                    RailSafeNorMuonAdamW._adam_update_tensor(
                        p[:, rs:], grad[:, rs:], st, "rail", lr=lr * b0_scale, beta1=b1, beta2=b2, eps=eps, wd=0.0, step=step_i
                    )
                elif kind == "out_rail":
                    RailSafeNorMuonAdamW._adam_update_tensor(
                        p[:rs, :], grad[:rs, :], st, "main", lr=lr, beta1=b1, beta2=b2, eps=eps, wd=wd, step=step_i
                    )
                    rg = grad[rs:, :].clone()
                    if self.freeze_ballast_rail:
                        rg[ds - rs, :].zero_()
                    RailSafeNorMuonAdamW._adam_update_tensor(
                        p[rs:, :], rg, st, "rail", lr=lr, beta1=b1, beta2=b2, eps=eps, wd=0.0, step=step_i
                    )
                elif kind == "emb":
                    RailSafeNorMuonAdamW._adam_update_tensor(
                        p[:, :rs], grad[:, :rs], st, "main", lr=lr, beta1=b1, beta2=b2, eps=eps, wd=wd, step=step_i
                    )
                    rg = grad[:, rs:].clone()
                    if self.freeze_ballast_rail:
                        rg[:, ds - rs].zero_()
                    RailSafeNorMuonAdamW._adam_update_tensor(
                        p[:, rs:], rg, st, "rail", lr=lr, beta1=b1, beta2=b2, eps=eps, wd=0.0, step=step_i
                    )
                else:
                    RailSafeNorMuonAdamW._adam_update_tensor(
                        p, grad, st, "main", lr=lr, beta1=b1, beta2=b2, eps=eps, wd=0.0, step=step_i
                    )
        return loss


def build_paired_sft_dataset(
    bridge_train_path: Path,
    tok: Tokenizer,
    *,
    pairs_per_family: int = 4000,
    seed: int = 1729,
) -> tuple[list[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]], dict[str, Any]]:
    """Build deterministic paired zero-CoT SFT dataset (prompt_ids, answer_ids + [eos]) from `bridge_220k`."""
    tok.no_truncation()
    tok.no_padding()
    eos_id = tok.token_to_id("<|eos|>")
    rng = random.Random(seed)

    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with bridge_train_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            fam = row.get("family")
            if fam in SFT_FAMILIES and "a" in row and "b" in row:
                by_fam[fam].append(row)

    pairs_encoded: list[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]] = []
    counts: dict[str, int] = {}
    for fam in SFT_FAMILIES:
        pool = by_fam[fam]
        if len(pool) < pairs_per_family:
            raise ValueError(f"Insufficient paired rows for {fam}: {len(pool)} < {pairs_per_family}")
        rng.shuffle(pool)
        chosen = pool[:pairs_per_family]
        counts[fam] = len(chosen)
        for row in chosen:
            enc_pair = []
            for side in ("a", "b"):
                p_ids = tok.encode(row[side]["prompt"], add_special_tokens=False).ids
                a_ids = tok.encode(row[side]["answer"], add_special_tokens=False).ids + [eos_id]
                enc_pair.append((p_ids, a_ids))
            pairs_encoded.append((enc_pair[0], enc_pair[1]))

    rng.shuffle(pairs_encoded)
    total_examples = 2 * len(pairs_encoded)
    total_ans_tokens = sum(len(a[1]) + len(b[1]) for a, b in pairs_encoded)
    dataset_hash = fingerprint(
        [(a[0][:8], a[1], b[0][:8], b[1]) for a, b in pairs_encoded[:256]]
    )
    meta = {
        "pairs_per_family": pairs_per_family,
        "family_pair_counts": counts,
        "total_pairs": len(pairs_encoded),
        "total_examples": total_examples,
        "total_supervised_answer_tokens": total_ans_tokens,
        "seed": seed,
        "sample_hash": dataset_hash,
    }
    return pairs_encoded, meta


def _collate_sft_batch(
    examples: Sequence[tuple[list[int], list[int]]],
    *,
    pad_id: int = 2,
    max_seq_len: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build right-padded `(input_ids, targets, answer_mask)` for answer-only SFT cross-entropy."""
    seqs = []
    masks = []
    for p_ids, a_ids in examples:
        full = (p_ids + a_ids)[: max_seq_len + 1]
        p_len = min(len(p_ids), len(full))
        seqs.append(full)
        # Targets are shifted by 1: position t predicts full[t+1].
        # Answer tokens are full[p_len .. len(full)-1], predicted at positions [p_len - 1 .. len(full) - 2].
        m = [0.0] * (len(full) - 1)
        for pos in range(max(0, p_len - 1), len(full) - 1):
            m[pos] = 1.0
        masks.append(m)
    max_l = max(len(s) for s in seqs)
    # Round up to multiple of 16 for tensor-core efficiency and minimal recompile variance.
    pad_l = min(max_seq_len + 1, ((max_l + 15) // 16) * 16)
    pad_l = max(pad_l, 16)
    bsz = len(seqs)
    inp = torch.full((bsz, pad_l - 1), pad_id, dtype=torch.long)
    tgt = torch.full((bsz, pad_l - 1), -100, dtype=torch.long)
    w = torch.zeros((bsz, pad_l - 1), dtype=torch.float32)
    for i, (s, m) in enumerate(zip(seqs, masks, strict=True)):
        n = len(s) - 1
        inp[i, :n] = torch.tensor(s[:-1], dtype=torch.long)
        tgt[i, :n] = torch.tensor(s[1:], dtype=torch.long)
        w[i, :n] = torch.tensor(m, dtype=torch.float32)
    return inp, tgt, w


def run_sft_fork(
    source_root: Path,
    out_root: Path,
    data_dir: Path,
    bridge_train_path: Path,
    bridge_val_path: Path,
    lua600_path: Path,
    lua1200_path: Path,
    ptr_stress_path: Path,
    *,
    arms: Sequence[str] = SFT_ARMS,
    pairs_per_family: int = 4000,
    pairs_per_step: int = 32,
    micro_batch_examples: int = 16,
    peak_lr: float = 1e-4,
    min_lr_ratio: float = 0.1,
    warmup_steps: int = 25,
    weight_decay: float = 0.01,
    seed: int = 1729,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    cfg_data = v3_data_cfg(data_dir, budget_m=300, seed=1729)
    cohorts, _ = build_eval_cohorts(cfg_data, tok)
    probe = torch.load(source_root / "init/spine_probe.pt", map_location="cpu", weights_only=False)
    paired_pqa_docs = prontoqa.validation_documents(data_dir, tok)
    lua600 = read_json(lua600_path)
    lua1200_bundle = read_json(lua1200_path)
    ptr_bundle = read_json(ptr_stress_path)

    sft_pairs, ds_meta = build_paired_sft_dataset(
        bridge_train_path, tok, pairs_per_family=pairs_per_family, seed=seed
    )
    total_steps = len(sft_pairs) // pairs_per_step
    grad_accum = (2 * pairs_per_step) // micro_batch_examples
    assert (2 * pairs_per_step) % micro_batch_examples == 0
    milestones = {max(1, total_steps // 4), max(1, total_steps // 2), max(1, (3 * total_steps) // 4), total_steps}

    sft_dir = out_root / "sft_fork"
    sft_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    scored_1200: dict[str, list[dict[str, Any]]] = {}
    scored_ptr: dict[str, list[dict[str, Any]]] = {}
    scored_600: dict[str, list[dict[str, Any]]] = {}

    for arm in arms:
        parent_arm = _parent_for_sft(arm)
        torch.manual_seed(seed)
        if use_bf16:
            torch.cuda.manual_seed_all(seed)

        model, layout, _ = _load_parent_checkpoint(source_root, parent_arm, mode="one_pass", device=device)
        use_rail_safe = arm == "G_sft_rail_safe"
        if use_rail_safe:
            opt: Any = RailSafeAdamW(
                model,
                lr=peak_lr,
                betas=(0.9, 0.95),
                eps=1e-8,
                weight_decay=weight_decay,
                rail_start=layout.rail_start,
                d_star=layout.d_star,
                freeze_ballast_rail=True,
            )
        else:
            opt = torch.optim.AdamW(
                model.param_groups(weight_decay=weight_decay),
                lr=peak_lr,
                betas=(0.9, 0.95),
                eps=1e-8,
                fused=use_bf16,
            )

        t_wall0 = time.perf_counter()
        curve: dict[str, Any] = {}
        # Step 0 snapshot
        bpb0 = eval_cohorts_doc_isolated(model, cohorts, want_docs=False)
        bval0 = eval_bridge_val_zero_cot(model, tok, bridge_val_path)
        curve["0"] = {
            "step": 0,
            "prose_code_bpb": bpb0["prose_code_bpb"],
            "bridge_val_item_pct": bval0["total_item_pct"],
            "bridge_val_pair_pct": bval0["total_pair_pct"],
            "bridge_by_family": {k: v["pair_pct"] for k, v in bval0["by_family"].items()},
        }

        train_s = 0.0
        for step in range(1, total_steps + 1):
            lr = cosine_lr_at_step(step - 1, warmup_steps, total_steps, peak_lr, min_lr_ratio)
            if use_rail_safe:
                opt.set_lr(lr)
            else:
                for pg in opt.param_groups:
                    pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            step_pairs = sft_pairs[(step - 1) * pairs_per_step : step * pairs_per_step]
            step_examples = [ex for pair in step_pairs for ex in pair]
            t_st = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            model.train()

            # Pre-collate microbatches to normalize accurately across all answer tokens in the step.
            mbs = []
            tot_ans = 0.0
            for mb_i in range(grad_accum):
                sl = step_examples[mb_i * micro_batch_examples : (mb_i + 1) * micro_batch_examples]
                inp, tgt, w = _collate_sft_batch(sl)
                tot_ans += float(w.sum().item())
                mbs.append((inp, tgt, w))
            inv_ans = 1.0 / max(1.0, tot_ans)

            step_ce = 0.0
            for inp, tgt, w in mbs:
                inp = inp.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                w = w.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits, _, _ = model(inp, intra_doc_mask=False, use_flex_mask=False)
                    assert logits is not None
                    ce_sum, _, _, z_sum = weighted_cross_entropy_sum_and_z_loss(
                        logits, tgt, w, z_loss_coeff=1e-4
                    )
                    loss = (ce_sum + z_sum) * inv_ans
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite SFT loss at step {step} in {arm}")
                loss.backward()
                step_ce += float(ce_sum.detach().item()) * inv_ans

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if use_bf16:
                torch.cuda.synchronize()
            train_s += time.perf_counter() - t_st

            if step in milestones:
                bpb_m = eval_cohorts_doc_isolated(model, cohorts, want_docs=False)
                bval_m = eval_bridge_val_zero_cot(model, tok, bridge_val_path)
                curve[str(step)] = {
                    "step": step,
                    "train_ans_ce": round(step_ce, 4),
                    "prose_code_bpb": bpb_m["prose_code_bpb"],
                    "bridge_val_item_pct": bval_m["total_item_pct"],
                    "bridge_val_pair_pct": bval_m["total_pair_pct"],
                    "bridge_by_family": {k: v["pair_pct"] for k, v in bval_m["by_family"].items()},
                }
                print(
                    f"[SFT {arm:15s}] step={step:3d}/{total_steps} ans_ce={step_ce:.3f} | "
                    f"P+L={bpb_m['prose_code_bpb']:.5f} | bridge_pair={bval_m['total_pair_pct']:.1f}% "
                    f"({curve[str(step)]['bridge_by_family']})",
                    flush=True,
                )

        # Full post-SFT evaluation suite
        final_bpb = eval_cohorts_doc_isolated(model, cohorts, want_docs=True)
        final_bval = eval_bridge_val_zero_cot(model, tok, bridge_val_path)
        pqa_rows = prontoqa.score_documents(model, paired_pqa_docs, batch_size=32)
        pqa_sum = prontoqa.summarize(paired_pqa_docs, pqa_rows)
        r600 = score_lua_panel_loop30(model, tok, lua600)
        r1200 = score_lua_panel_loop30(model, tok, lua1200_bundle["pairs"])
        rptr = score_lua_panel_loop30(model, tok, ptr_bundle["pairs"])
        spine, ko = measure_spine_and_knockout_compat(model, layout, cohorts["all"], probe, device)

        arm_dir = sft_dir / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        write_json(arm_dir / "curve.json", curve)
        write_json(arm_dir / "lua600.json", r600)
        write_json(arm_dir / "lua1200.json", r1200)
        write_json(arm_dir / "ptr_stress.json", rptr)
        torch.save(
            {
                "arm": arm,
                "parent_arm": parent_arm,
                "steps": total_steps,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
            arm_dir / "ckpt_final.pt",
        )

        scored_600[arm] = r600
        scored_1200[arm] = r1200
        scored_ptr[arm] = rptr
        n600 = sum(1 for r in r600 if r["both"])
        n1200 = sum(1 for r in r1200 if r["both"])
        nptr = sum(1 for r in rptr if r["both"])
        res = {
            "arm": arm,
            "parent_arm": parent_arm,
            "optimizer": "RailSafeAdamW" if use_rail_safe else "AdamW",
            "steps": total_steps,
            "prose_code_bpb": final_bpb["prose_code_bpb"],
            "domain_bpb": final_bpb["domain_bpb"],
            "reserved_bpb": final_bpb["reserved_bpb"],
            "document_bits": final_bpb["document_bits"],
            "bridge_val": final_bval,
            "prontoqa": {k: v for k, v in pqa_sum.items() if k != "pair_correct"},
            "lua600_pairs": n600,
            "lua1200_pairs": n1200,
            "pointer_stress_pairs": nptr,
            "spine_final": spine,
            "knockout": ko,
            "train_s": round(train_s, 2),
            "wall_s": round(time.perf_counter() - t_wall0, 2),
        }
        write_json(arm_dir / "metrics.json", res)
        results[arm] = res
        print(
            f"[DONE SFT {arm:15s}] P+L={res['prose_code_bpb']:.5f} | "
            f"bridge_pair={final_bval['total_pair_pct']:.1f}% | pqa={pqa_sum['accuracy_pct']:.1f}% "
            f"(both={pqa_sum['both_correct']}/588) | lua600={n600}/600 | lua1200={n1200}/1200 | "
            f"ptr={nptr}/1200 | spine_cos={spine['spine_cos']:.4f} rail_drift={spine['emb_rail_drift']:.5f}",
            flush=True,
        )
        del model, opt
        if use_bf16:
            torch.cuda.empty_cache()

    sft_contrasts = [
        ("G_sft_adamw", "S_sft_adamw"),
        ("G_sft_adamw", "E384_sft_adamw"),
        ("G_sft_rail_safe", "S_sft_adamw"),
        ("G_sft_rail_safe", "E384_sft_adamw"),
        ("G_sft_rail_safe", "G_sft_adamw"),
        ("E384_sft_adamw", "S_sft_adamw"),
    ]
    bpb_contrasts: dict[str, Any] = {}
    for tr, rf in sft_contrasts:
        if tr in results and rf in results:
            bpb_contrasts[f"{tr}_vs_{rf}"] = _paired_bpb_gain_docs(
                results[rf]["document_bits"], results[tr]["document_bits"], ("prose", "lua_starcoder"), seed=seed
            )

    summary = {
        "dataset_meta": ds_meta,
        "hyperparams": {
            "pairs_per_step": pairs_per_step,
            "batch_examples": 2 * pairs_per_step,
            "total_steps": total_steps,
            "peak_lr": peak_lr,
            "min_lr_ratio": min_lr_ratio,
            "warmup_steps": warmup_steps,
            "weight_decay": weight_decay,
        },
        "arms": {a: {k: v for k, v in r.items() if k != "document_bits"} for a, r in results.items()},
        "bpb_contrasts": bpb_contrasts,
        "lua600_contrasts": {
            f"{tr}_vs_{rf}": paired_slice_bootstrap(scored_600[tr], scored_600[rf], strata_key="hops", seed=seed)
            for tr, rf in sft_contrasts
            if tr in scored_600 and rf in scored_600
        },
        "lua_1200_summary": summarize_scored_panel(
            scored_1200,
            lua1200_bundle["pairs"],
            contrasts=sft_contrasts,
            group_keys=("slice", "family"),
            seed=seed,
        ),
        "pointer_stress_summary": summarize_scored_panel(
            scored_ptr,
            ptr_bundle["pairs"],
            contrasts=sft_contrasts,
            group_keys=("cell", "size_bucket", "n_hops", "return_type"),
            seed=seed,
        ),
    }
    write_json(sft_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Part 3: FLOP-Matched Loop30 Stage-2 Recurrence Fork (6 Arms)
# ---------------------------------------------------------------------------


def _build_fresh_continuation_loader(
    data_dir: Path,
    *,
    seed: int = 1729,
    micro_batch_size: int = 8,
    budget_m_prior: int = 300,
    max_stage2_tokens: int = 75_000_000,
) -> tuple[Any, Kestrel25TrainConfig, dict[str, int]]:
    """Create a `v3` train loader positioned strictly AFTER the 300M blocks already consumed."""
    cfg_prior = v3_data_cfg(data_dir, budget_m=budget_m_prior, seed=seed, micro_batch_size=micro_batch_size)
    prior_plan = budget_plan(cfg_prior)

    # Use 1B config (full `train` split, global batch 65,536 = 32 seqs x 2048).
    cfg_cont = v3_data_cfg(data_dir, budget_m=1000, seed=seed, micro_batch_size=micro_batch_size)
    cfg_cont.easy_split_end_tokens = 0
    cfg_cont.initial_batch_tokens = cfg_cont.batch_tokens  # 65,536
    cfg_cont.batch_ramp_tokens = 0
    loader = training_loader(cfg_cont, _build_role_weights(cfg_cont))

    offsets: dict[str, int] = {}
    for name, stream in loader.streams.items():
        paired = isinstance(stream, PairedDomainShardStream)
        directory = stream.paired_dir if paired else stream.domain_dir
        key = directory.relative_to(loader.root).as_posix()
        prior_rows = prior_plan.get(key, {}).get("rows", 0)
        width = 2 if paired else 1
        prior_blocks = (prior_rows + width - 1) // width
        # Safety margin of +4 blocks beyond 300M cursor, verify plenty of unseen capacity left!
        start_cursor = prior_blocks + 4
        if paired:
            cap = stream.twin_a.num_blocks
            assert start_cursor < cap, f"No unseen blocks left in {key}: {start_cursor} >= {cap}"
            stream.twin_a.block_cursor = start_cursor
            stream.twin_b.block_cursor = start_cursor
        else:
            cap = stream.num_blocks
            assert start_cursor < cap, f"No unseen blocks left in {key}: {start_cursor} >= {cap}"
            stream.block_cursor = start_cursor
        offsets[name] = start_cursor

    # Verify fresh continuation stays strictly single-pass without wrapping any domain!
    est_rows = (max_stage2_tokens // cfg_cont.seq_len) + 64
    for name, stream in loader.streams.items():
        w = max(cfg_cont.domain_weights.get(name, 0.0), cfg_cont.cooldown_domain_weights.get(name, 0.0))
        need_blocks = int(math.ceil(est_rows * w)) + 16
        if isinstance(stream, PairedDomainShardStream):
            need_blocks = (need_blocks + 1) // 2
            rem = stream.twin_a.num_blocks - stream.twin_a.block_cursor
        else:
            rem = stream.num_blocks - stream.block_cursor
        if need_blocks > rem:
            raise ValueError(f"Insufficient unseen continuation blocks for {name}: need {need_blocks} > rem {rem}")
    return loader, cfg_cont, offsets


def _build_stage2_rsmuon_groups(
    model: Loop30Transformer,
    *,
    has_rails: bool,
    layout: Stage0Layout,
    gate_lr_mult: float = 2.0,
) -> list[dict[str, Any]]:
    groups = build_loop30_rail_safe_param_groups(
        model,
        rail_start=layout.rail_start if has_rails else None,
        d_star=layout.d_star if has_rails else None,
        spine_end=0,  # Already converged at 300M; no early spine-warmup lag needed in Stage 2
        muon_weight_decay=0.05,
        adam_weight_decay=0.1,
    )
    if model.cfg.mode == "two_pass_gated" and gate_lr_mult != 1.0:
        gate_set = {id(p) for n, p in model.named_parameters() if "core_gates" in n}
        new_groups = []
        gate_params = []
        for g in groups:
            if g.get("group") == "adam_norms":
                kept = []
                for p in g["params"]:
                    if id(p) in gate_set:
                        gate_params.append(p)
                    else:
                        kept.append(p)
                if kept:
                    ng = dict(g)
                    ng["params"] = kept
                    new_groups.append(ng)
            else:
                new_groups.append(g)
        if gate_params:
            new_groups.append(
                {
                    "params": gate_params,
                    "use_muon": False,
                    "weight_decay": 0.0,
                    "lr_mult": float(gate_lr_mult),
                    "group": "adam_gates",
                }
            )
        return new_groups
    return groups


@torch.inference_mode()
def measure_pass2_gates_summary(model: Loop30Transformer, cohorts: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Measure learned Pass-1 / Pass-2 gate openings on held-out Prose+Lua docs."""
    if model.cfg.mode != "two_pass_gated":
        return {}
    was_training = model.training
    model.eval()
    agg: dict[str, list[float]] = defaultdict(list)
    p90_agg: dict[str, list[float]] = defaultdict(list)
    cos_agg: dict[str, list[float]] = defaultdict(list)
    try:
        with _eval_pass2_ref(model):
            docs = _extract_cohort_documents(cohorts["prose"])[:8] + _extract_cohort_documents(cohorts["lua_starcoder"])[:8]
            for doc in docs:
                ids = doc.unsqueeze(0).to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, diag = model.forward_hidden(ids[:, :-1], collect_diagnostics=True, intra_doc_mask=False, use_flex_mask=False)
                assert diag is not None
                for k, v in diag["gates"].items():
                    agg[k].append(v["mean"])
                    p90_agg[k].append(v["p90"])
                    if "p1_p2_cos" in v:
                        cos_agg[k].append(v["p1_p2_cos"])
    finally:
        model.train(was_training)
    out = {}
    for k in sorted(agg):
        entry = {
            "mean": round(float(np.mean(agg[k])), 4),
            "p90": round(float(np.mean(p90_agg[k])), 4),
        }
        if k in cos_agg:
            entry["p1_p2_cos"] = round(float(np.mean(cos_agg[k])), 4)
        out[k] = entry
    return out


def run_stage2_fork(
    source_root: Path,
    out_root: Path,
    data_dir: Path,
    lua600_path: Path,
    lua1200_path: Path,
    ptr_stress_path: Path,
    *,
    arms: Sequence[str] = STAGE2_ARMS,
    tokens_2pass: int = 50_000_000,
    peak_adam_lr: float = 1.5e-4,
    peak_muon_lr: float = 1.5e-3,
    min_lr_ratio: float = 0.05,
    gate_lr_mult: float = 2.0,
    micro_batch_size: int = 8,
    seed: int = 1729,
    compile_model: bool = True,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    cfg_eval = v3_data_cfg(data_dir, budget_m=300, seed=1729, micro_batch_size=micro_batch_size)
    verify_manifest(cfg_eval)
    cohorts, _ = build_eval_cohorts(cfg_eval, tok)
    val_weights, _, val_batches = validation_data(cfg_eval, device)
    probe = torch.load(source_root / "init/spine_probe.pt", map_location="cpu", weights_only=False)
    paired_pqa_docs = prontoqa.validation_documents(data_dir, tok)
    lua600 = read_json(lua600_path)
    lua1200_bundle = read_json(lua1200_path)
    ptr_bundle = read_json(ptr_stress_path)

    # Exact FLOP matching between 2-pass (`two_pass_gated` + unshared P2 norms) and 1-pass at T=2048.
    cfg_1p = Loop30ModelConfig(mode="one_pass", max_seq_len=2048, intra_doc_mask=False)
    cfg_2p = Loop30ModelConfig(
        mode="two_pass_gated", max_seq_len=2048, intra_doc_mask=False, unshare_pass2_norms=True
    )
    flops_1p = cfg_1p.training_flops_per_token(2048)
    flops_2p = cfg_2p.training_flops_per_token(2048)
    flop_ratio = flops_2p / flops_1p
    batch_tokens = 65_536  # 32 seqs x 2048
    updates_2pass = max(1, round(tokens_2pass / batch_tokens))
    exact_tok_2pass = updates_2pass * batch_tokens
    updates_1pass = max(1, round(updates_2pass * flop_ratio))
    exact_tok_1pass = updates_1pass * batch_tokens

    s2_dir = out_root / "stage2_fork"
    s2_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    scored_600: dict[str, list[dict[str, Any]]] = {}
    scored_1200: dict[str, list[dict[str, Any]]] = {}
    scored_ptr: dict[str, list[dict[str, Any]]] = {}
    cursor_checks: dict[str, list[tuple[int, str]]] = {}

    for arm in arms:
        parent_arm, mode = _parent_and_mode_for_stage2(arm)
        has_rails = parent_arm == "G_v2_wide_rsmuon"
        total_updates = updates_2pass if mode == "two_pass_gated" else updates_1pass
        total_tokens = exact_tok_2pass if mode == "two_pass_gated" else exact_tok_1pass
        warmup_tokens = max(batch_tokens, int(round(0.05 * total_tokens)))
        stable_end_tokens = int(round(0.80 * total_tokens))

        torch.manual_seed(seed)
        if use_bf16:
            torch.cuda.manual_seed_all(seed)

        raw_model, layout, _ = _load_parent_checkpoint(source_root, parent_arm, mode=mode, device=device)
        loader, cfg_cont, start_offsets = _build_fresh_continuation_loader(
            data_dir,
            seed=seed,
            micro_batch_size=micro_batch_size,
            max_stage2_tokens=exact_tok_1pass + batch_tokens * 4,
        )
        grad_accum = loader.global_batch_seqs // micro_batch_size

        groups = _build_stage2_rsmuon_groups(
            raw_model, has_rails=has_rails, layout=layout, gate_lr_mult=gate_lr_mult
        )
        opt = RailSafeNorMuonAdamW(
            groups,
            muon_lr=peak_muon_lr,
            adam_lr=peak_adam_lr,
            muon_weight_decay=0.05,
            adam_weight_decay=0.1,
            freeze_ballast_rail=has_rails,
            spine_warmup_steps=0,
        )

        # Step-0 check BEFORE compilation / training.
        step0_bpb = eval_cohorts_doc_isolated(raw_model, cohorts, want_docs=False)
        step0_disable_p2 = (
            eval_cohorts_doc_isolated(raw_model, cohorts, want_docs=False, gate_override={"mode": "disable_p2"})
            if mode == "two_pass_gated"
            else None
        )
        print(
            f"[Stage2 {arm:14s}] mode={mode:14s} updates={total_updates} tok={total_tokens:,} | "
            f"step0 P+L={step0_bpb['prose_code_bpb']:.5f}"
            + (f" (disable_p2={step0_disable_p2['prose_code_bpb']:.5f})" if step0_disable_p2 else ""),
            flush=True,
        )

        model: Any = torch.compile(raw_model) if (compile_model and use_bf16) else raw_model
        milestones = {
            max(1, total_updates // 4),
            max(1, total_updates // 2),
            max(1, int(round(0.80 * total_updates))),
            total_updates,
        }
        curve: dict[str, Any] = {
            "0": {
                "step": 0,
                "tokens_seen": 0,
                "cursor_hash": fingerprint(loader.state_dict()),
                "prose_code_bpb": step0_bpb["prose_code_bpb"],
                "bpb": step0_bpb["bpb"],
            }
        }
        cursor_trace = [(0, curve["0"]["cursor_hash"])]

        t_wall0 = time.perf_counter()
        train_s = 0.0
        tokens_seen = 0
        switched_cooldown = False
        if use_bf16:
            torch.cuda.reset_peak_memory_stats()

        for step in range(1, total_updates + 1):
            if not switched_cooldown and tokens_seen >= stable_end_tokens:
                loader.set_domain_weights(cfg_cont.cooldown_domain_weights, clear_queue=True)
                switched_cooldown = True

            adam_lr = wsd_lr_at_tokens(
                tokens_seen, warmup_tokens, stable_end_tokens, total_tokens, peak_adam_lr, min_lr_ratio=min_lr_ratio, decay_shape="1-sqrt"
            )
            muon_lr = wsd_lr_at_tokens(
                tokens_seen, warmup_tokens, stable_end_tokens, total_tokens, peak_muon_lr, min_lr_ratio=min_lr_ratio, decay_shape="1-sqrt"
            )
            opt.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)

            t_st = time.perf_counter()
            step_batch = loader.next_step_batch(grad_accum_steps=grad_accum, device=device)
            opt.zero_grad(set_to_none=True)
            inv_w = 1.0 / max(float(step_batch.global_weight_sum), 1e-6)
            inv_v = 1.0 / max(int(step_batch.global_valid_tokens), 1)
            raw_model.train()
            for mb in step_batch.microbatches:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    # Both 2-pass and 1-pass Stage-2 use identical `intra_doc_mask=False` for exact parity.
                    logits, _, _ = model(mb.input_ids, intra_doc_mask=False, use_flex_mask=False)
                    assert logits is not None
                    w_ce_sum, _, _, z_sum = weighted_cross_entropy_sum_and_z_loss(
                        logits, mb.targets, mb.token_weights, z_loss_coeff=cfg_cont.z_loss_coeff
                    )
                    loss = w_ce_sum * inv_w + z_sum * inv_v
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite Stage-2 loss at step {step} in {arm}")
                loss.backward()

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg_cont.grad_clip)
            opt.step()
            if use_bf16:
                torch.cuda.synchronize()
            train_s += time.perf_counter() - t_st
            tokens_seen += batch_tokens

            if step in milestones:
                mbpb = eval_cohorts_doc_isolated(raw_model, cohorts, want_docs=False)
                ch = fingerprint(loader.state_dict())
                cursor_trace.append((step, ch))
                curve[str(step)] = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "training_steps_s": round(train_s, 2),
                    "cursor_hash": ch,
                    "prose_code_bpb": mbpb["prose_code_bpb"],
                    "bpb": mbpb["bpb"],
                }
                print(
                    f"[Stage2 {arm:14s}] step={step:4d}/{total_updates} pos={tokens_seen:10,d} "
                    f"P+L={mbpb['prose_code_bpb']:.5f} bpb={mbpb['bpb']:.5f}",
                    flush=True,
                )

        # Verify cursor parity across arms sharing the same mode.
        if mode in cursor_checks:
            if cursor_checks[mode] != cursor_trace:
                raise ValueError(f"Stage-2 cursor mismatch for {arm} vs prior {mode} arm")
        else:
            cursor_checks[mode] = cursor_trace

        # Final comprehensive evaluation
        final_bpb = eval_cohorts_doc_isolated(raw_model, cohorts, want_docs=True)
        val_raw = evaluate_val_losses(
            raw_model,
            val_batches,
            val_weights,
            use_bf16,
            device.type,
            forward_kwargs={"intra_doc_mask": False, "use_flex_mask": False},
        )
        vlosses = recipient_eval.validation_losses(val_raw, val_weights)
        with _eval_pass2_ref(raw_model):
            pqa_rows = prontoqa.score_documents(raw_model, paired_pqa_docs, batch_size=32)
        pqa_sum = prontoqa.summarize(paired_pqa_docs, pqa_rows)
        r600 = score_lua_panel_loop30(raw_model, tok, lua600)
        r1200 = score_lua_panel_loop30(raw_model, tok, lua1200_bundle["pairs"])
        rptr = score_lua_panel_loop30(raw_model, tok, ptr_bundle["pairs"])
        spine, ko = measure_spine_and_knockout_compat(raw_model, layout, cohorts["all"], probe, device)

        pass2_diag: dict[str, Any] | None = None
        if mode == "two_pass_gated":
            gates_sum = measure_pass2_gates_summary(raw_model, cohorts, device)
            bpb_no_p2 = eval_cohorts_doc_isolated(
                raw_model, cohorts, want_docs=False, gate_override={"mode": "disable_p2"}
            )
            r600_no_p2 = score_lua_panel_loop30(raw_model, tok, lua600, gate_override={"mode": "disable_p2"})
            rptr_no_p2 = score_lua_panel_loop30(
                raw_model, tok, ptr_bundle["pairs"], gate_override={"mode": "disable_p2"}
            )
            pass2_diag = {
                "gates": gates_sum,
                "disable_p2_prose_code_bpb": bpb_no_p2["prose_code_bpb"],
                "pass2_bpb_benefit_pct": round(
                    100.0 * (1.0 - final_bpb["prose_code_bpb"] / bpb_no_p2["prose_code_bpb"]), 4
                ),
                "disable_p2_lua600_pairs": sum(1 for r in r600_no_p2 if r["both"]),
                "disable_p2_ptr_stress_pairs": sum(1 for r in rptr_no_p2 if r["both"]),
            }

        arm_dir = s2_dir / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        write_json(arm_dir / "curve.json", curve)
        write_json(arm_dir / "lua600.json", r600)
        write_json(arm_dir / "lua1200.json", r1200)
        write_json(arm_dir / "ptr_stress.json", rptr)
        torch.save(
            {
                "arm": arm,
                "parent_arm": parent_arm,
                "mode": mode,
                "tokens_seen": tokens_seen,
                "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
            },
            arm_dir / "ckpt_final.pt",
        )

        scored_600[arm] = r600
        scored_1200[arm] = r1200
        scored_ptr[arm] = rptr
        n600 = sum(1 for r in r600 if r["both"])
        n1200 = sum(1 for r in r1200 if r["both"])
        nptr = sum(1 for r in rptr if r["both"])
        res = {
            "arm": arm,
            "parent_arm": parent_arm,
            "mode": mode,
            "param_count": raw_model.count_parameters(),
            "tokens_seen": tokens_seen,
            "updates": total_updates,
            "total_flops": round(tokens_seen * (flops_2p if mode == "two_pass_gated" else flops_1p)),
            "start_block_offsets": start_offsets,
            "step0_prose_code_bpb": step0_bpb["prose_code_bpb"],
            "prose_code_bpb": final_bpb["prose_code_bpb"],
            "domain_bpb": final_bpb["domain_bpb"],
            "reserved_bpb": final_bpb["reserved_bpb"],
            "document_bits": final_bpb["document_bits"],
            "weighted_loss": round(float(vlosses["weighted_loss"]), 6),
            "weighted_loss_without_prontoqa": round(float(vlosses["weighted_loss_without_prontoqa"]), 6),
            "prontoqa": {k: v for k, v in pqa_sum.items() if k != "pair_correct"},
            "lua600_pairs": n600,
            "lua1200_pairs": n1200,
            "pointer_stress_pairs": nptr,
            "spine_final": spine,
            "knockout": ko,
            "pass2_diag": pass2_diag,
            "train_s": round(train_s, 2),
            "wall_s": round(time.perf_counter() - t_wall0, 2),
            "peak_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if use_bf16 else 0.0,
        }
        write_json(arm_dir / "metrics.json", res)
        results[arm] = res
        print(
            f"[DONE Stage2 {arm:14s}] P+L={res['prose_code_bpb']:.5f} wloss_no_pqa={res['weighted_loss_without_prontoqa']:.5f} | "
            f"lua600={n600}/600 lua1200={n1200}/1200 ptr={nptr}/1200 | pqa={pqa_sum['accuracy_pct']:.1f}% | "
            f"spine_cos={spine['spine_cos']:.4f} rail_drift={spine['emb_rail_drift']:.5f}"
            + (f" | p2_bpb_lift={pass2_diag['pass2_bpb_benefit_pct']:+.2f}%" if pass2_diag else ""),
            flush=True,
        )
        del raw_model, model, opt
        if use_bf16:
            torch.cuda.empty_cache()

    s2_contrasts = [
        # Within-parent recurrence effect (2-pass vs FLOP-matched 1-pass):
        ("S_s2a_2pass", "S_s2b_1pass"),
        ("E384_s2a_2pass", "E384_s2b_1pass"),
        ("G_s2a_2pass", "G_s2b_1pass"),
        # Across-parent comparisons in 2-pass:
        ("G_s2a_2pass", "S_s2a_2pass"),
        ("G_s2a_2pass", "E384_s2a_2pass"),
        ("E384_s2a_2pass", "S_s2a_2pass"),
        # Across-parent comparisons in 1-pass:
        ("G_s2b_1pass", "S_s2b_1pass"),
        ("G_s2b_1pass", "E384_s2b_1pass"),
    ]
    bpb_contrasts: dict[str, Any] = {}
    for tr, rf in s2_contrasts:
        if tr in results and rf in results:
            bpb_contrasts[f"{tr}_vs_{rf}"] = {
                "prose_code_bpb": _paired_bpb_gain_docs(
                    results[rf]["document_bits"], results[tr]["document_bits"], ("prose", "lua_starcoder"), seed=seed
                ),
                "wloss_no_pqa_gain_pct": round(
                    100.0
                    * (
                        1.0
                        - results[tr]["weighted_loss_without_prontoqa"]
                        / results[rf]["weighted_loss_without_prontoqa"]
                    ),
                    4,
                ),
            }

    summary = {
        "flop_matching": {
            "flops_1pass_per_tok": flops_1p,
            "flops_2pass_per_tok": flops_2p,
            "flop_ratio_2p_over_1p": round(flop_ratio, 6),
            "updates_2pass": updates_2pass,
            "tokens_2pass": exact_tok_2pass,
            "updates_1pass": updates_1pass,
            "tokens_1pass": exact_tok_1pass,
            "total_flops_2pass": round(exact_tok_2pass * flops_2p),
            "total_flops_1pass": round(exact_tok_1pass * flops_1p),
        },
        "hyperparams": {
            "peak_adam_lr": peak_adam_lr,
            "peak_muon_lr": peak_muon_lr,
            "min_lr_ratio": min_lr_ratio,
            "gate_lr_mult": gate_lr_mult,
            "init_gate_bias_p2": round(LOOP30_V02_INIT_GATE_BIAS_P2, 6),
            "unshare_pass2_norms": True,
        },
        "arms": {a: {k: v for k, v in r.items() if k != "document_bits"} for a, r in results.items()},
        "bpb_contrasts": bpb_contrasts,
        "lua600_contrasts": {
            f"{tr}_vs_{rf}": paired_slice_bootstrap(scored_600[tr], scored_600[rf], strata_key="hops", seed=seed)
            for tr, rf in s2_contrasts
            if tr in scored_600 and rf in scored_600
        },
        "lua_1200_summary": summarize_scored_panel(
            scored_1200,
            lua1200_bundle["pairs"],
            contrasts=s2_contrasts,
            group_keys=("slice", "family"),
            seed=seed,
        ),
        "pointer_stress_summary": summarize_scored_panel(
            scored_ptr,
            ptr_bundle["pairs"],
            contrasts=s2_contrasts,
            group_keys=("cell", "size_bucket", "n_hops", "return_type"),
            seed=seed,
        ),
    }
    write_json(s2_dir / "summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["eval-raw", "sft", "stage2"])
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("/tmp/shards_8k_kestrel_v3"))
    ap.add_argument("--lua600", type=Path, required=True)
    ap.add_argument("--lua1200", type=Path, required=True)
    ap.add_argument("--ptr-stress", type=Path, required=True)
    ap.add_argument("--bridge-train", type=Path, default=Path("data/loop_fuel/bridge_220k/train.jsonl"))
    ap.add_argument("--bridge-val", type=Path, default=Path("data/loop_fuel/bridge_220k/val.jsonl"))
    ap.add_argument("--sft-pairs-per-family", type=int, default=4000)
    ap.add_argument("--sft-lr", type=float, default=1e-4)
    ap.add_argument("--stage2-tokens-2pass", type=int, default=50_000_000)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    if args.action == "eval-raw":
        run_eval_raw(
            args.source_root,
            args.out_root,
            args.data,
            args.lua600,
            args.lua1200,
            args.ptr_stress,
            args.bridge_val,
        )
    elif args.action == "sft":
        run_sft_fork(
            args.source_root,
            args.out_root,
            args.data,
            args.bridge_train,
            args.bridge_val,
            args.lua600,
            args.lua1200,
            args.ptr_stress,
            pairs_per_family=args.sft_pairs_per_family,
            peak_lr=args.sft_lr,
        )
    else:
        run_stage2_fork(
            args.source_root,
            args.out_root,
            args.data,
            args.lua600,
            args.lua1200,
            args.ptr_stress,
            tokens_2pass=args.stage2_tokens_2pass,
            compile_model=not args.no_compile,
        )


if __name__ == "__main__":
    main()
