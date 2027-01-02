"""Phase-1 (8-arm 100M mechanism + G_v3 compiler screen) and Phase-2 (3-arm 300M fresh-seed
confirmation) worker for Project Hula Loop30 Stage-0 v3 experiments.

Phase 1 (`100M`, seed `1729`, cached `hula-stage0-donor-bundles`, + 250-step plain-AdamW SFT probe):
  1. G_v2_wide       : Current champion baseline (rank=96, dual_tied, v2_local, n_proto=384, frozen rail)
  2. G_same_tok_shuf : Mechanism control A (identical tok_emb/final_norm/free/endpoints; depths 1-7 shuffled per token)
  3. G_lin_interp    : Mechanism control B (identical tok_emb/final_norm/free/endpoints; depths 1-7 linear interp)
  4. G_unfreeze_20m  : G_v2_wide weights + ballast rail released at 20M tokens (`rail_freeze_steps = 610`)
  5. G_r128_dual     : Wider dual_tied spine (rank=128, 256 spine+readout + 254 wide free)
  6. G_r160_shared   : Wider shared_tied spine (rank=160, 350 free, rescaled H_readout_shared + equalized final_norm)
  7. G_v3_attn_induct: Multi-horizon RoPE (delta=1,2,4,8,16) + closed-form asymmetric induction heads + n_proto=512
  8. E512_dual_emb   : Strongest rail-free 512d embedding-only baseline (384d emb GPA + 128d orthogonal head GPA)

Phase 2 (`300M`, fresh seed `1730`, + 500-step plain-AdamW SFT plasticity & anti-forgetting test):
  1. S_rsmuon        : Scratch NorMuon (fresh seed 1730)
  2. G_v2_wide       : Current champion (fresh seed 1730)
  3. G_v3_best       : Combined Phase-1 winner (configurable via --v3-* flags, fresh seed 1730)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from tokenizers import Tokenizer

from models.kestrel25.data import (
    EASY_DOMAINS,
    budget_plan,
    training_loader,
    validation_data,
    verify_manifest,
)
from models.kestrel25.train import _build_role_weights
from models.loop30.config import LOOP30_STAGE1_EXACT_PARAMS
from models.loop30.model import Loop30Transformer
from scripts.loop30_stage0_followup_worker import (
    _collate_sft_batch,
    build_paired_sft_dataset,
    eval_bridge_val_zero_cot,
    eval_cohorts_doc_isolated,
    measure_spine_and_knockout_compat,
    score_lua_panel_loop30,
)
from scripts.loop30_stage0_worker import (
    TOKENIZER_PATH,
    _eval_cohort_domains,
    _iso_loss_crossing,
    _milestones_for_budget,
    _paired_bpb_gain,
    build_eval_cohorts,
    load_donor_bundles,
    loop30_model_cfg,
    read_json,
    v3_data_cfg,
    write_json,
)
from shared.evaluation.manifest import fingerprint
from shared.optim import (
    ModelEMA,
    cosine_lr_at_step,
    evaluate_val_losses,
    weighted_cross_entropy_sum_and_z_loss,
    wsd_lr_at_tokens,
)
from shared.spectral_graft import prontoqa, recipient_eval
from shared.spectral_graft.cohorts import DOMAINS, bits_per_byte
from shared.spectral_graft.diagnostics import dual_organ_knockout, measure_spine_diagnostics
from shared.spectral_graft.hula_anchors import anchor_suite_sha256, get_hula_anchors
from shared.spectral_graft.lua_panels import paired_slice_bootstrap, summarize_scored_panel
from shared.spectral_graft.pilot import inventory, tensor_hash
from shared.spectral_graft.rail_safe_muon import (
    RailSafeNorMuonAdamW,
    build_loop30_rail_safe_param_groups,
)
from shared.spectral_graft.rules import paired_effect
from shared.spectral_graft.stage0_loop30 import (
    AttnCompileMode,
    ReadoutMode,
    Stage0Layout,
    build_fitwide_consensus,
    compile_loop30_emb512_dual,
    compile_loop30_stage0,
    copy_shared_free_init_from_ref,
    evaluate_step0_passages,
    linear_interp_consensus,
    make_layout,
    same_token_shuffle_consensus,
)

PHASE1_ARMS = (
    "G_v2_wide",
    "G_same_tok_shuf",
    "G_lin_interp",
    "G_unfreeze_20m",
    "G_r128_dual",
    "G_r160_shared",
    "G_v3_attn_induct",
    "E512_dual_emb",
)
PHASE2_ARMS = ("S_rsmuon", "G_v2_wide", "G_v3_best")
RAIL_FREE_ARMS = frozenset({"S_rsmuon", "E512_dual_emb"})


def _v2_base_kwargs(seed: int) -> dict[str, Any]:
    return dict(
        b0=5.0,
        univ_scale_end=4.0,
        dial_emb_std=0.05,
        out_emb_std=None,
        bias_emb_std=None,
        equalize_final_norm=True,
        free_out_std=0.005,
        seed=seed,
    )


@torch.no_grad()
def prepare_v3_arms(
    root: Path,
    bundles_dir: Path,
    data_dir: Path,
    *,
    phase: str,
    seed: int,
    budget_m: int,
    arms: Sequence[str],
    v3_rank: int = 128,
    v3_readout_mode: ReadoutMode = "dual_tied",
    v3_attn_mode: AttnCompileMode = "multi_horizon_induction",
    v3_n_proto: int = 512,
    v3_rail_freeze_steps: int | None = None,
    r_fit: int = 384,
) -> dict[str, Any]:
    """Compile all requested Phase-1 or Phase-2 arms from cached donor bundles & verify Step-0 metrics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    cfg_data = v3_data_cfg(data_dir, budget_m=budget_m, seed=seed)
    manifest_sha = verify_manifest(cfg_data)
    budget_plan(cfg_data)
    cohorts, reserved_roster = build_eval_cohorts(cfg_data, tok)

    mcfg = loop30_model_cfg()
    n_layers = mcfg.n_distinct_blocks
    donor_keys, donor_data, t_ids_saved = load_donor_bundles(bundles_dir, n_layers)
    if t_ids_saved is not None:
        t_ids_list = t_ids_saved
    else:
        t_ids_list = [tok.encode(txt, add_special_tokens=False).ids[:192] for _, txt in get_hula_anchors()]

    t0 = time.perf_counter()
    needed_ranks = {96, 384}
    if "G_r128_dual" in arms:
        needed_ranks.add(128)
    if "G_r160_shared" in arms:
        needed_ranks.add(160)
    if "G_v3_best" in arms:
        needed_ranks.add(int(v3_rank))

    cons_by_rank: dict[int, dict[str, Any]] = {}
    for rk in sorted(needed_ranks):
        cons_by_rank[rk] = build_fitwide_consensus(donor_keys, donor_data, t_ids_list, n_layers, r_fit, rk, device)
    cons96 = cons_by_rank[96]
    cons384 = cons_by_rank[384]

    init_dir = root / "init"
    init_dir.mkdir(parents=True, exist_ok=True)
    torch.save(cohorts, init_dir / "cohorts.pt")
    # Save spine probes per rank so every rank has an exact H_cons_last reference!
    probes_by_rank = {
        str(rk): {
            "H_cons_last": cons_by_rank[rk]["H_cons"][-1],
            "val_mask": cons_by_rank[rk]["val_mask"],
            "val_idx": sorted(cons_by_rank[rk]["val_idx"]),
            "t_ids_list": t_ids_list,
        }
        for rk in needed_ranks
        if rk < 384
    }
    torch.save(probes_by_rank, init_dir / "spine_probes.pt")

    v2_kw = _v2_base_kwargs(seed)
    models: dict[str, Loop30Transformer] = {}
    layouts: dict[str, Stage0Layout] = {}
    layer_metrics: dict[str, list[dict[str, Any]]] = {}
    arm_meta_extra: dict[str, dict[str, Any]] = {}

    # Always compile G_v2_wide first if needed directly OR as reference for controls/unfreeze.
    need_v2_ref = any(a in arms for a in ("G_v2_wide", "G_same_tok_shuf", "G_lin_interp", "G_unfreeze_20m"))
    m_v2_ref = None
    lay_v2_ref = None
    lms_v2_ref = None
    if need_v2_ref:
        m_v2_ref, lay_v2_ref, lms_v2_ref = compile_loop30_stage0(
            mcfg,
            cons96,
            t_ids_list,
            rank=96,
            device=device,
            readout_mode="dual_tied",
            attn_mode="v2_local",
            n_proto=384,
            wide_tok_emb_u=cons384["tok_emb_u"],
            **v2_kw,
        )

    for arm in arms:
        if arm == "S_rsmuon":
            torch.manual_seed(seed)
            m = Loop30Transformer(mcfg).to(device).float()
            models[arm] = m
            layouts[arm] = make_layout(mcfg.d_model, 96, "dual_tied", b0=5.0)
            arm_meta_extra[arm] = {"has_rails": False, "rail_freeze_steps": None, "probe_rank": 96}
        elif arm == "E512_dual_emb":
            m = compile_loop30_emb512_dual(mcfg, donor_keys, donor_data, seed=seed).to(device)
            models[arm] = m
            layouts[arm] = make_layout(mcfg.d_model, 96, "dual_tied", b0=5.0)
            arm_meta_extra[arm] = {"has_rails": False, "rail_freeze_steps": None, "probe_rank": 96}
        elif arm == "G_v2_wide":
            assert m_v2_ref is not None and lay_v2_ref is not None and lms_v2_ref is not None
            models[arm] = m_v2_ref
            layouts[arm] = lay_v2_ref
            layer_metrics[arm] = lms_v2_ref
            arm_meta_extra[arm] = {"has_rails": True, "rail_freeze_steps": None, "probe_rank": 96}
        elif arm == "G_unfreeze_20m":
            assert m_v2_ref is not None and lay_v2_ref is not None and lms_v2_ref is not None
            # Exact clone of G_v2_wide Step-0 weights; unfreezes ballast rail at 20M tokens (~610 steps).
            m = Loop30Transformer(mcfg).to(device).float()
            m.load_state_dict(m_v2_ref.state_dict(), strict=True)
            models[arm] = m
            layouts[arm] = lay_v2_ref
            layer_metrics[arm] = lms_v2_ref
            unfreeze_step = max(1, 20_000_000 // cfg_data.initial_batch_tokens)  # 610 steps
            arm_meta_extra[arm] = {"has_rails": True, "rail_freeze_steps": unfreeze_step, "probe_rank": 96}
        elif arm == "G_same_tok_shuf":
            assert m_v2_ref is not None and lay_v2_ref is not None and lms_v2_ref is not None
            cons_sts, sts_stats = same_token_shuffle_consensus(cons96, t_ids_list, seed=seed + 303)
            m, lay, lms = compile_loop30_stage0(
                mcfg,
                cons_sts,
                t_ids_list,
                rank=96,
                device=device,
                readout_mode="dual_tied",
                attn_mode="v2_local",
                n_proto=384,
                wide_tok_emb_u=cons384["tok_emb_u"],
                override_final_norm=m_v2_ref.final_norm.weight.detach().cpu().numpy(),
                **v2_kw,
            )
            copy_shared_free_init_from_ref(
                m, m_v2_ref, lay_v2_ref, cur_ends=[x["cur_end"] for x in lms_v2_ref]
            )
            assert tensor_hash(m.tok_emb.weight) == tensor_hash(m_v2_ref.tok_emb.weight)
            assert tensor_hash(m.final_norm.weight) == tensor_hash(m_v2_ref.final_norm.weight)
            models[arm] = m
            layouts[arm] = lay
            layer_metrics[arm] = lms
            arm_meta_extra[arm] = {
                "has_rails": True,
                "rail_freeze_steps": None,
                "probe_rank": 96,
                "same_token_shuffle_stats": sts_stats,
                "shared_tok_emb_sha256": tensor_hash(m.tok_emb.weight),
                "shared_final_norm_sha256": tensor_hash(m.final_norm.weight),
            }
        elif arm == "G_lin_interp":
            assert m_v2_ref is not None and lay_v2_ref is not None and lms_v2_ref is not None
            cons_lin = linear_interp_consensus(cons96, t_ids_list)
            m, lay, lms = compile_loop30_stage0(
                mcfg,
                cons_lin,
                t_ids_list,
                rank=96,
                device=device,
                readout_mode="dual_tied",
                attn_mode="v2_local",
                n_proto=384,
                wide_tok_emb_u=cons384["tok_emb_u"],
                override_final_norm=m_v2_ref.final_norm.weight.detach().cpu().numpy(),
                **v2_kw,
            )
            copy_shared_free_init_from_ref(
                m, m_v2_ref, lay_v2_ref, cur_ends=[x["cur_end"] for x in lms_v2_ref]
            )
            assert tensor_hash(m.tok_emb.weight) == tensor_hash(m_v2_ref.tok_emb.weight)
            assert tensor_hash(m.final_norm.weight) == tensor_hash(m_v2_ref.final_norm.weight)
            models[arm] = m
            layouts[arm] = lay
            layer_metrics[arm] = lms
            arm_meta_extra[arm] = {
                "has_rails": True,
                "rail_freeze_steps": None,
                "probe_rank": 96,
                "shared_tok_emb_sha256": tensor_hash(m.tok_emb.weight),
                "shared_final_norm_sha256": tensor_hash(m.final_norm.weight),
            }
        elif arm == "G_r128_dual":
            m, lay, lms = compile_loop30_stage0(
                mcfg,
                cons_by_rank[128],
                t_ids_list,
                rank=128,
                device=device,
                readout_mode="dual_tied",
                attn_mode="v2_local",
                n_proto=384,
                wide_tok_emb_u=cons384["tok_emb_u"],
                **v2_kw,
            )
            models[arm] = m
            layouts[arm] = lay
            layer_metrics[arm] = lms
            arm_meta_extra[arm] = {"has_rails": True, "rail_freeze_steps": None, "probe_rank": 128}
        elif arm == "G_r160_shared":
            m, lay, lms = compile_loop30_stage0(
                mcfg,
                cons_by_rank[160],
                t_ids_list,
                rank=160,
                device=device,
                readout_mode="shared_tied",
                attn_mode="v2_local",
                n_proto=384,
                wide_tok_emb_u=cons384["tok_emb_u"],
                **v2_kw,
            )
            models[arm] = m
            layouts[arm] = lay
            layer_metrics[arm] = lms
            arm_meta_extra[arm] = {"has_rails": True, "rail_freeze_steps": None, "probe_rank": 160}
        elif arm == "G_v3_attn_induct":
            m, lay, lms = compile_loop30_stage0(
                mcfg,
                cons96,
                t_ids_list,
                rank=96,
                device=device,
                readout_mode="dual_tied",
                attn_mode="multi_horizon_induction",
                n_proto=512,
                wide_tok_emb_u=cons384["tok_emb_u"],
                **v2_kw,
            )
            models[arm] = m
            layouts[arm] = lay
            layer_metrics[arm] = lms
            arm_meta_extra[arm] = {"has_rails": True, "rail_freeze_steps": None, "probe_rank": 96}
        elif arm == "G_v3_best":
            m, lay, lms = compile_loop30_stage0(
                mcfg,
                cons_by_rank[int(v3_rank)],
                t_ids_list,
                rank=int(v3_rank),
                device=device,
                readout_mode=v3_readout_mode,
                attn_mode=v3_attn_mode,
                n_proto=int(v3_n_proto),
                wide_tok_emb_u=cons384["tok_emb_u"],
                **v2_kw,
            )
            models[arm] = m
            layouts[arm] = lay
            layer_metrics[arm] = lms
            arm_meta_extra[arm] = {
                "has_rails": True,
                "rail_freeze_steps": v3_rail_freeze_steps,
                "probe_rank": int(v3_rank),
                "v3_recipe": {
                    "rank": int(v3_rank),
                    "readout_mode": v3_readout_mode,
                    "attn_mode": v3_attn_mode,
                    "n_proto": int(v3_n_proto),
                    "rail_freeze_steps": v3_rail_freeze_steps,
                },
            }
        else:
            raise ValueError(f"Unknown arm: {arm}")

    compile_s = time.perf_counter() - t0
    val_list = sorted(cons96["val_idx"])
    step0_summary: dict[str, Any] = {}
    arm_manifests: dict[str, Any] = {}

    for arm in arms:
        model = models[arm]
        assert model.count_parameters() == LOOP30_STAGE1_EXACT_PARAMS
        lay = layouts[arm]
        prk = str(arm_meta_extra[arm]["probe_rank"])
        probe = probes_by_rank[prk]

        sd_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        h = fingerprint(inventory(model))
        torch.save(sd_cpu, init_dir / f"{arm}.pt")

        anc_val = evaluate_step0_passages(model, t_ids_list, val_list, tok, device)
        bpb_doms = {d: bits_per_byte(model, cohorts[d], batch_size=2) for d in DOMAINS}
        bpb_all = sum(bpb_doms[d] * cohorts[d]["bytes"] for d in DOMAINS) / cohorts["all"]["bytes"]
        bpb_pc = (
            bpb_doms["prose"] * cohorts["prose"]["bytes"]
            + bpb_doms["lua_starcoder"] * cohorts["lua_starcoder"]["bytes"]
        ) / (cohorts["prose"]["bytes"] + cohorts["lua_starcoder"]["bytes"])
        diag = measure_spine_diagnostics(
            model, lay, probe["t_ids_list"], probe["val_idx"], probe["H_cons_last"], probe["val_mask"], device
        )
        fn_ro = round(float(model.final_norm.weight[lay.readout_slice].detach().mean().item()), 3)
        fn_fr = round(float(model.final_norm.weight[lay.free_slice].detach().mean().item()), 3)
        fn_bi = round(float(model.final_norm.weight[lay.d_bias].detach().item()), 3)

        step0_summary[arm] = {
            "weights_sha256": h,
            "layout": lay.to_dict(),
            "final_norm_ro_fr_bias": [fn_ro, fn_fr, fn_bi],
            "anchor_val": anc_val,
            "cohort_bpb": round(bpb_all, 5),
            "prose_code_bpb": round(bpb_pc, 5),
            "domain_bpb": {d: round(v, 5) for d, v in bpb_doms.items()},
            "spine_diag": diag,
            **arm_meta_extra[arm],
        }
        arm_manifests[arm] = {
            "weights_sha256": h,
            "layout": lay.to_dict(),
            **arm_meta_extra[arm],
        }
        print(
            f"[Step-0 {arm:17s}] P+L={bpb_pc:.4f} | anc_ppl={anc_val['ppl']:6.1f} | "
            f"fn={fn_ro:.2f}/{fn_fr:.2f}/{fn_bi:.2f} | spine_cos={diag['spine_cos']:.4f}",
            flush=True,
        )

    meta = {
        "format": f"loop30-stage0-v3-{phase}",
        "phase": phase,
        "seed": seed,
        "budget_m": budget_m,
        "r_fit": r_fit,
        "donors": donor_keys,
        "anchor_suite_sha256": anchor_suite_sha256(),
        "manifest_sha256": manifest_sha,
        "cohort_hash": cohorts["hash"],
        "reserved_sha256": fingerprint(reserved_roster),
        "compile_seconds": round(compile_s, 2),
        "layer_metrics": layer_metrics,
        "step0": step0_summary,
        "arms": arm_manifests,
        "param_count": LOOP30_STAGE1_EXACT_PARAMS,
    }
    write_json(init_dir / "manifest.json", meta)
    return meta


def _run_plain_adamw_sft_probe(
    raw_model: Loop30Transformer,
    layout: Stage0Layout,
    cohorts: dict[str, Any],
    probe: dict[str, Any],
    tok: Tokenizer,
    sft_pairs: Sequence[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]],
    bridge_val_path: Path,
    lua600: Sequence[dict[str, Any]],
    *,
    lua1200_pairs: Sequence[dict[str, Any]] | None = None,
    ptr_pairs: Sequence[dict[str, Any]] | None = None,
    paired_pqa_docs: Any = None,
    total_steps: int = 250,
    pairs_per_step: int = 32,
    micro_batch_examples: int = 16,
    peak_lr: float = 1e-4,
    min_lr_ratio: float = 0.1,
    weight_decay: float = 0.01,
    seed: int = 1729,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a clean plain-AdamW zero-CoT SFT plasticity & anti-forgetting probe on a cloned model."""
    device = raw_model.tok_emb.weight.device
    use_bf16 = device.type == "cuda"
    torch.manual_seed(seed)
    if use_bf16:
        torch.cuda.manual_seed_all(seed)

    # Clone so we never mutate the pretrained model checkpoint.
    sft_model = Loop30Transformer(raw_model.cfg).to(device).float()
    sft_model.load_state_dict({k: v.detach().clone() for k, v in raw_model.state_dict().items()}, strict=True)

    opt = torch.optim.AdamW(
        sft_model.param_groups(weight_decay=weight_decay),
        lr=peak_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=use_bf16,
    )
    warmup_steps = max(5, total_steps // 20)
    grad_accum = (2 * pairs_per_step) // micro_batch_examples

    pre_bpb = eval_cohorts_doc_isolated(sft_model, cohorts, want_docs=False)
    pre_bval = eval_bridge_val_zero_cot(sft_model, tok, bridge_val_path)

    t0 = time.perf_counter()
    for step in range(1, total_steps + 1):
        lr = cosine_lr_at_step(step - 1, warmup_steps, total_steps, peak_lr, min_lr_ratio)
        for pg in opt.param_groups:
            pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

        step_pairs = sft_pairs[(step - 1) * pairs_per_step : step * pairs_per_step]
        step_examples = [ex for pair in step_pairs for ex in pair]
        opt.zero_grad(set_to_none=True)
        sft_model.train()

        mbs = []
        tot_ans = 0.0
        for mb_i in range(grad_accum):
            sl = step_examples[mb_i * micro_batch_examples : (mb_i + 1) * micro_batch_examples]
            inp, tgt, w = _collate_sft_batch(sl)
            tot_ans += float(w.sum().item())
            mbs.append((inp, tgt, w))
        inv_ans = 1.0 / max(1.0, tot_ans)

        for inp, tgt, w in mbs:
            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = sft_model(inp, intra_doc_mask=False, use_flex_mask=False)
                assert logits is not None
                ce_sum, _, _, z_sum = weighted_cross_entropy_sum_and_z_loss(
                    logits, tgt, w, z_loss_coeff=1e-4
                )
                loss = (ce_sum + z_sum) * inv_ans
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite SFT probe loss at step {step}")
            loss.backward()

        torch.nn.utils.clip_grad_norm_(sft_model.parameters(), 1.0)
        opt.step()

    if use_bf16:
        torch.cuda.synchronize()
    sft_train_s = time.perf_counter() - t0

    post_bpb = eval_cohorts_doc_isolated(sft_model, cohorts, want_docs=True)
    post_bval = eval_bridge_val_zero_cot(sft_model, tok, bridge_val_path)
    r600 = score_lua_panel_loop30(sft_model, tok, lua600)
    spine, ko = measure_spine_and_knockout_compat(sft_model, layout, cohorts["all"], probe, device)

    drift_pct = round(100.0 * (post_bpb["prose_code_bpb"] / pre_bpb["prose_code_bpb"] - 1.0), 3)
    out: dict[str, Any] = {
        "steps": total_steps,
        "pre_prose_code_bpb": pre_bpb["prose_code_bpb"],
        "post_prose_code_bpb": post_bpb["prose_code_bpb"],
        "prose_code_drift_pct": drift_pct,
        "post_reserved_bpb": post_bpb["reserved_bpb"],
        "document_bits": post_bpb["document_bits"],
        "pre_bridge_val_pair_pct": pre_bval["total_pair_pct"],
        "pre_bridge_val_item_pct": pre_bval["total_item_pct"],
        "post_bridge_val": post_bval,
        "lua600_pairs": sum(1 for r in r600 if r["both"]),
        "spine_post": spine,
        "knockout_post": ko,
        "sft_train_s": round(sft_train_s, 2),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    scored_extra: dict[str, Any] = {"lua600": r600}

    if lua1200_pairs is not None:
        r1200 = score_lua_panel_loop30(sft_model, tok, lua1200_pairs)
        out["lua1200_pairs"] = sum(1 for r in r1200 if r["both"])
        scored_extra["lua1200"] = r1200
    if ptr_pairs is not None:
        rptr = score_lua_panel_loop30(sft_model, tok, ptr_pairs)
        out["pointer_stress_pairs"] = sum(1 for r in rptr if r["both"])
        scored_extra["ptr_stress"] = rptr
    if paired_pqa_docs is not None:
        pqa_rows = prontoqa.score_documents(sft_model, paired_pqa_docs, batch_size=32)
        pqa_sum = prontoqa.summarize(paired_pqa_docs, pqa_rows)
        out["prontoqa"] = {k: v for k, v in pqa_sum.items() if k != "pair_correct"}

    del sft_model, opt
    if use_bf16:
        torch.cuda.empty_cache()
    return out, scored_extra


def train_v3_arm(
    root: Path,
    data_dir: Path,
    arm: str,
    *,
    lua600_path: Path,
    lua1200_path: Path,
    ptr_stress_path: Path,
    bridge_train_path: Path,
    bridge_val_path: Path,
    sft_steps: int = 250,
    peak_adam_lr: float = 3e-4,
    peak_muon_lr: float = 0.003,
    micro_batch_size: int = 8,
    compile_model: bool = True,
) -> dict[str, Any]:
    """Train one Phase-1 or Phase-2 arm on the pinned v3 stream, then run full eval + SFT probe."""
    meta = read_json(root / "init/manifest.json")
    if arm not in meta["arms"]:
        raise ValueError(f"Arm {arm!r} not in manifest")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    seed = int(meta["seed"])
    budget_m = int(meta["budget_m"])
    torch.manual_seed(seed)
    if use_bf16:
        torch.cuda.manual_seed_all(seed)

    cfg_data = v3_data_cfg(data_dir, budget_m=budget_m, seed=seed, micro_batch_size=micro_batch_size)
    if verify_manifest(cfg_data) != meta["manifest_sha256"]:
        raise ValueError("Data manifest changed")
    budget_plan(cfg_data)

    arm_info = meta["arms"][arm]
    lay_d = arm_info["layout"]
    layout = make_layout(lay_d["d_model"], lay_d["rank"], lay_d["readout_mode"], b0=lay_d["b0"])
    has_rails = bool(arm_info["has_rails"])
    rail_freeze_steps = arm_info.get("rail_freeze_steps")

    mcfg = loop30_model_cfg()
    raw_model = Loop30Transformer(mcfg).to(device).float()
    sd = torch.load(root / "init" / f"{arm}.pt", map_location="cpu", weights_only=True)
    raw_model.load_state_dict(sd, strict=True)
    if fingerprint(inventory(raw_model)) != arm_info["weights_sha256"]:
        raise ValueError(f"Initial weight hash mismatch for {arm}")

    cohorts = torch.load(root / "init/cohorts.pt", map_location="cpu", weights_only=True)
    probes_by_rank = torch.load(root / "init/spine_probes.pt", map_location="cpu", weights_only=False)
    probe = probes_by_rank[str(arm_info["probe_rank"])]

    train_loader = training_loader(cfg_data, _build_role_weights(cfg_data))
    val_weights, _, val_batches = validation_data(cfg_data, device)

    total_updates = len(cfg_data.build_depth_schedule())
    warmup_tokens = cfg_data.warmup_tokens
    stable_end_tokens = cfg_data.stable_end_tokens
    total_tokens = cfg_data.total_tokens

    spine_warmup_steps = max(1, warmup_tokens // cfg_data.initial_batch_tokens) if has_rails else 0
    groups = build_loop30_rail_safe_param_groups(
        raw_model,
        rail_start=layout.rail_start if has_rails else None,
        d_star=layout.d_star if has_rails else None,
        spine_end=layout.readout_slice.stop if has_rails else 0,
        muon_weight_decay=0.05,
        adam_weight_decay=0.1,
    )
    opt = RailSafeNorMuonAdamW(
        groups,
        muon_lr=peak_muon_lr,
        adam_lr=peak_adam_lr,
        muon_weight_decay=0.05,
        adam_weight_decay=0.1,
        freeze_ballast_rail=has_rails,
        rail_freeze_steps=int(rail_freeze_steps) if (has_rails and rail_freeze_steps is not None) else None,
        spine_warmup_steps=spine_warmup_steps,
        spine_warmup_mult=0.1,
    )

    model: Any = torch.compile(raw_model) if (compile_model and use_bf16) else raw_model
    arm_dir = root / "arms" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    curve: dict[str, Any] = {}

    def record_milestone(step: int, seen: int, elapsed_train_s: float, want_spine: bool = False) -> None:
        m = _eval_cohort_domains(raw_model, cohorts, want_docs=False)
        entry: dict[str, Any] = {
            "step": step,
            "tokens_seen": seen,
            "training_steps_s": round(elapsed_train_s, 2),
            "cursor_hash": fingerprint(train_loader.state_dict()),
            **m,
        }
        if want_spine:
            entry["spine_diag"] = measure_spine_diagnostics(
                raw_model,
                layout,
                probe["t_ids_list"],
                probe["val_idx"],
                probe["H_cons_last"],
                probe["val_mask"],
                device,
            )
        curve[str(step)] = entry
        print(
            f"[{arm:17s}] step={step:4d} pos={seen:10,d} P+L={m['prose_code_bpb']:.5f} bpb={m['bpb']:.5f}",
            flush=True,
        )

    milestone_tokens, spine_diag_tokens = _milestones_for_budget(budget_m)
    record_milestone(0, 0, 0.0, want_spine=True)

    tokens_seen = 0
    training_s = 0.0
    switched_full = cfg_data.easy_split_end_tokens <= 0
    ramped_batch = cfg_data.batch_ramp_tokens <= 0
    switched_cooldown = False
    t_wall0 = time.perf_counter()
    if use_bf16:
        torch.cuda.reset_peak_memory_stats()

    ema: ModelEMA | None = None
    for step in range(1, total_updates + 1):
        if not switched_full and tokens_seen >= cfg_data.easy_split_end_tokens:
            for d in EASY_DOMAINS:
                if d in train_loader.streams:
                    train_loader.switch_domain_split(d, "train")
            switched_full = True
        if not ramped_batch and tokens_seen >= cfg_data.batch_ramp_tokens:
            train_loader.set_global_batch_seqs(cfg_data.batch_tokens // cfg_data.seq_len, clear_queue=True)
            ramped_batch = True
        if not switched_cooldown and tokens_seen >= stable_end_tokens:
            train_loader.set_domain_weights(cfg_data.cooldown_domain_weights, clear_queue=True)
            ema = ModelEMA(raw_model, decay=0.995)
            switched_cooldown = True

        batch_tokens = train_loader.global_batch_seqs * cfg_data.seq_len
        grad_accum = train_loader.global_batch_seqs // cfg_data.micro_batch_size

        adam_lr = wsd_lr_at_tokens(
            tokens_seen, warmup_tokens, stable_end_tokens, total_tokens, peak_adam_lr, min_lr_ratio=0.01, decay_shape="1-sqrt"
        )
        muon_lr = wsd_lr_at_tokens(
            tokens_seen, warmup_tokens, stable_end_tokens, total_tokens, peak_muon_lr, min_lr_ratio=0.01, decay_shape="1-sqrt"
        )
        opt.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)

        t_step = time.perf_counter()
        step_batch = train_loader.next_step_batch(grad_accum_steps=grad_accum, device=device)
        opt.zero_grad(set_to_none=True)
        inv_w = 1.0 / max(float(step_batch.global_weight_sum), 1e-6)
        inv_v = 1.0 / max(int(step_batch.global_valid_tokens), 1)
        raw_model.train()
        for mb in step_batch.microbatches:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = model(mb.input_ids, intra_doc_mask=True, use_flex_mask=True)
                assert logits is not None
                w_ce_sum, _, _, z_sum = weighted_cross_entropy_sum_and_z_loss(
                    logits, mb.targets, mb.token_weights, z_loss_coeff=cfg_data.z_loss_coeff
                )
                loss = w_ce_sum * inv_w + z_sum * inv_v
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step} in arm {arm}")
            loss.backward()

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg_data.grad_clip)
        opt.step()
        if ema is not None:
            ema.update(raw_model)
        if use_bf16:
            torch.cuda.synchronize()
        training_s += time.perf_counter() - t_step

        prev_seen = tokens_seen
        tokens_seen += batch_tokens
        hit_ms = [m for m in milestone_tokens if prev_seen < m <= tokens_seen]
        if hit_ms or step == total_updates:
            want_sp = (step == total_updates) or any(m in spine_diag_tokens for m in hit_ms)
            record_milestone(step, tokens_seen, training_s, want_spine=want_sp)

    # Full final evaluation (raw pretrained checkpoint)
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    raw_final = _eval_cohort_domains(raw_model, cohorts, want_docs=True)
    reserved_bpb = bits_per_byte(raw_model, cohorts["reserved"], batch_size=2)
    val_raw = evaluate_val_losses(
        raw_model,
        val_batches,
        val_weights,
        use_bf16,
        device.type,
        forward_kwargs={"intra_doc_mask": True, "use_flex_mask": False},
    )
    vlosses_raw = recipient_eval.validation_losses(val_raw, val_weights)
    paired_pqa_docs = prontoqa.validation_documents(data_dir, tok)
    pqa_rows = prontoqa.score_documents(raw_model, paired_pqa_docs, batch_size=32)
    pqa_summary = prontoqa.summarize(paired_pqa_docs, pqa_rows)
    knockout_raw = dual_organ_knockout(raw_model, cohorts["all"], layout, batch_size=2)
    spine_final = measure_spine_diagnostics(
        raw_model, layout, probe["t_ids_list"], probe["val_idx"], probe["H_cons_last"], probe["val_mask"], device
    )

    lua600 = read_json(lua600_path)
    lua1200_bundle = read_json(lua1200_path)
    ptr_bundle = read_json(ptr_stress_path)

    r600 = score_lua_panel_loop30(raw_model, tok, lua600)
    write_json(arm_dir / "lua600.json", r600)
    lua600_ok = sum(1 for r in r600 if r["both"])

    # Score full 1,200 Lua confirmation + 1,200 pointer stress on Phase 2 (300M) and Phase 1 too!
    r1200 = score_lua_panel_loop30(raw_model, tok, lua1200_bundle["pairs"])
    write_json(arm_dir / "lua1200.json", r1200)
    lua1200_ok = sum(1 for r in r1200 if r["both"])

    rptr = score_lua_panel_loop30(raw_model, tok, ptr_bundle["pairs"])
    write_json(arm_dir / "ptr_stress.json", rptr)
    ptr_ok = sum(1 for r in rptr if r["both"])

    # Save pretrained raw checkpoint BEFORE SFT probe
    torch.save(
        {
            "arm": arm,
            "step": total_updates,
            "tokens_seen": tokens_seen,
            "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
            "meta": meta,
        },
        arm_dir / "ckpt_final.pt",
    )

    # SFT plasticity & anti-forgetting probe (plain AdamW on cloned weights)
    sft_summary: dict[str, Any] | None = None
    if sft_steps > 0:
        pairs_needed = sft_steps * 32
        pairs_per_fam = max(1, (pairs_needed + 3) // 4)
        sft_pairs, _ = build_paired_sft_dataset(bridge_train_path, tok, pairs_per_family=pairs_per_fam, seed=1729)
        full_sft_eval = budget_m >= 300
        sft_summary, sft_extra = _run_plain_adamw_sft_probe(
            raw_model,
            layout,
            cohorts,
            probe,
            tok,
            sft_pairs,
            bridge_val_path,
            lua600,
            lua1200_pairs=lua1200_bundle["pairs"] if full_sft_eval else None,
            ptr_pairs=ptr_bundle["pairs"] if full_sft_eval else None,
            paired_pqa_docs=paired_pqa_docs if full_sft_eval else None,
            total_steps=sft_steps,
            seed=1729,
        )
        write_json(arm_dir / "sft_lua600.json", sft_extra["lua600"])
        if "lua1200" in sft_extra:
            write_json(arm_dir / "sft_lua1200.json", sft_extra["lua1200"])
        if "ptr_stress" in sft_extra:
            write_json(arm_dir / "sft_ptr_stress.json", sft_extra["ptr_stress"])

    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if use_bf16 else 0.0
    metrics = {
        "arm": arm,
        "seed": seed,
        "budget_m": budget_m,
        "positions": tokens_seen,
        "updates": total_updates,
        "cohort_sha256": meta["cohort_hash"],
        "mix_sha256": vlosses_raw["mix_sha256"],
        "layout": lay_d,
        "has_rails": has_rails,
        "rail_freeze_steps": rail_freeze_steps,
        "raw_bpb": raw_final["bpb"],
        "prose_code_bpb": raw_final["prose_code_bpb"],
        "domain_bpb": raw_final["domain_bpb"],
        "document_bits": raw_final["document_bits"],
        "reserved_bpb": round(reserved_bpb, 6),
        "weighted_loss": round(float(vlosses_raw["weighted_loss"]), 6),
        "weighted_loss_without_prontoqa": round(float(vlosses_raw["weighted_loss_without_prontoqa"]), 6),
        "prontoqa": pqa_summary,
        "lua_correct_pairs": lua600_ok,
        "lua1200_pairs": lua1200_ok,
        "pointer_stress_pairs": ptr_ok,
        "spine_final": spine_final,
        "knockout": knockout_raw,
        "sft_probe": sft_summary,
        "training_steps_s": round(training_s, 2),
        "wall_s": round(time.perf_counter() - t_wall0, 2),
        "peak_gib": peak_gib,
    }
    write_json(arm_dir / "curve.json", curve)
    write_json(arm_dir / "metrics.json", metrics)
    sft_str = (
        f" | SFT: P+L={sft_summary['post_prose_code_bpb']:.4f} ({sft_summary['prose_code_drift_pct']:+.1f}%) "
        f"br_pair={sft_summary['post_bridge_val']['total_pair_pct']:.1f}% lua600={sft_summary['lua600_pairs']}"
        if sft_summary
        else ""
    )
    print(
        f"[DONE {arm:17s}] P+L={metrics['prose_code_bpb']:.5f} wloss={metrics['weighted_loss_without_prontoqa']:.5f} "
        f"res={metrics['reserved_bpb']:.5f} | lua600={lua600_ok} lua1200={lua1200_ok} ptr={ptr_ok} | "
        f"SpineCos={spine_final['spine_cos']:+.4f} rank={spine_final['eff_rank']:.1f} "
        f"rail={spine_final['emb_rail_drift']:.5f} KO={knockout_raw['ratios']['del_spine_ppl_mult']}x/{knockout_raw['ratios']['del_free_ppl_mult']}x"
        f"{sft_str} ({metrics['wall_s']}s)",
        flush=True,
    )
    return metrics


def compare_v3_arms(root: Path, lua1200_path: Path, ptr_stress_path: Path) -> dict[str, Any]:
    meta = read_json(root / "init/manifest.json")
    arms_done = [a for a in meta["arms"] if (root / "arms" / a / "metrics.json").is_file()]
    metrics = {a: read_json(root / "arms" / a / "metrics.json") for a in arms_done}
    curves = {a: read_json(root / "arms" / a / "curve.json") for a in arms_done}
    lua600 = {a: read_json(root / "arms" / a / "lua600.json") for a in arms_done}
    lua1200 = {a: read_json(root / "arms" / a / "lua1200.json") for a in arms_done}
    ptr = {a: read_json(root / "arms" / a / "ptr_stress.json") for a in arms_done}

    lua1200_bundle = read_json(lua1200_path)
    ptr_bundle = read_json(ptr_stress_path)

    # Verify strict cursor parity across all completed arms!
    ref_cursors = None
    for a in arms_done:
        c = [(int(k), v["tokens_seen"], v["cursor_hash"]) for k, v in sorted(curves[a].items(), key=lambda p: int(p[0]))]
        if ref_cursors is None:
            ref_cursors = c
        elif c != ref_cursors:
            raise ValueError(f"Data cursor divergence detected in arm {a}")

    # Build comprehensive contrast list
    contrasts_pairs: list[tuple[str, str]] = []
    if "G_v2_wide" in arms_done:
        for a in arms_done:
            if a != "G_v2_wide":
                contrasts_pairs.append((a, "G_v2_wide"))
    if "E512_dual_emb" in arms_done:
        for a in arms_done:
            if a != "E512_dual_emb":
                contrasts_pairs.append((a, "E512_dual_emb"))
    if "S_rsmuon" in arms_done:
        for a in arms_done:
            if a != "S_rsmuon":
                contrasts_pairs.append((a, "S_rsmuon"))
    # Deduplicate preserving order
    seen_p = set()
    uniq_pairs = []
    for pair in contrasts_pairs:
        if pair not in seen_p:
            seen_p.add(pair)
            uniq_pairs.append(pair)

    seed = int(meta["seed"])
    contrasts: dict[str, Any] = {}
    for tr, rf in uniq_pairs:
        entry: dict[str, Any] = {
            "prose_code_bpb": _paired_bpb_gain(metrics[rf], metrics[tr], ("prose", "lua_starcoder"), seed=seed),
            "overall_bpb": _paired_bpb_gain(metrics[rf], metrics[tr], DOMAINS, seed=seed),
            "wloss_no_pqa_gain_pct": round(
                100.0
                * (1.0 - metrics[tr]["weighted_loss_without_prontoqa"] / metrics[rf]["weighted_loss_without_prontoqa"]),
                4,
            ),
            "reserved_bpb_gain_pct": round(
                100.0 * (1.0 - metrics[tr]["reserved_bpb"] / metrics[rf]["reserved_bpb"]), 4
            ),
            "lua600": paired_effect(lua600[tr], lua600[rf], seed),
        }
        if "pair_correct" in metrics[rf].get("prontoqa", {}) and "pair_correct" in metrics[tr].get("prontoqa", {}):
            ref_ev = {
                "cohort_sha256": meta["cohort_hash"],
                "mix_sha256": "v3_1b",
                **metrics[rf],
                "lua": lua600[rf],
            }
            tri_ev = {
                "cohort_sha256": meta["cohort_hash"],
                "mix_sha256": "v3_1b",
                **metrics[tr],
                "lua": lua600[tr],
            }
            entry["recipient_eval"] = recipient_eval.compare(ref_ev, tri_ev, seed=seed)
        else:
            # Compute identical 4-gate promotion rule when per-pair PrOntoQA vector was omitted.
            pc = entry["prose_code_bpb"]
            w_gain = entry["wloss_no_pqa_gain_pct"]
            prose_deg = 100.0 * (metrics[tr]["domain_bpb"]["prose"] / metrics[rf]["domain_bpb"]["prose"] - 1.0)
            lua_deg = 100.0 * (metrics[tr]["domain_bpb"]["lua_starcoder"] / metrics[rf]["domain_bpb"]["lua_starcoder"] - 1.0)
            lua_ci_hi = entry["lua600"]["ci95_pp"][1]
            flags = []
            if pc["gain_pct"] <= 0 or pc["ci95_pct"][0] <= 0:
                flags.append("prose_code_bpb")
            if w_gain <= 0:
                flags.append("weighted_loss_without_prontoqa")
            if prose_deg > 1.0:
                flags.append("prose_regression")
            if lua_deg > 1.0:
                flags.append("lua_regression")
            if lua_ci_hi < 0.0:
                flags.append("lua_exec_regression")
            entry["recipient_eval"] = {"advance": not flags, "flags": flags}

        if metrics[tr].get("sft_probe") and metrics[rf].get("sft_probe"):
            st_tr = metrics[tr]["sft_probe"]
            st_rf = metrics[rf]["sft_probe"]
            entry["sft_prose_code_bpb"] = _paired_bpb_gain(st_rf, st_tr, ("prose", "lua_starcoder"), seed=seed)
            entry["sft_drift_diff_pp"] = round(st_tr["prose_code_drift_pct"] - st_rf["prose_code_drift_pct"], 3)
            entry["sft_bridge_pair_diff_pp"] = round(
                st_tr["post_bridge_val"]["total_pair_pct"] - st_rf["post_bridge_val"]["total_pair_pct"], 2
            )
        contrasts[f"{tr}_vs_{rf}"] = entry

    lua1200_summary = summarize_scored_panel(
        lua1200,
        lua1200_bundle["pairs"],
        contrasts=uniq_pairs,
        group_keys=("slice", "family"),
        seed=seed,
    )
    ptr_summary = summarize_scored_panel(
        ptr,
        ptr_bundle["pairs"],
        contrasts=uniq_pairs,
        group_keys=("size_bucket", "n_hops", "return_type"),
        seed=seed,
    )

    iso_crossings: dict[str, Any] = {}
    for ref_arm in ("S_rsmuon", "E512_dual_emb", "G_v2_wide"):
        if ref_arm not in metrics:
            continue
        tgt_pc = metrics[ref_arm]["prose_code_bpb"]
        for a in arms_done:
            iso_crossings.setdefault(a, {})[f"vs_{ref_arm}_prose_code"] = _iso_loss_crossing(
                curves[a], "prose_code_bpb", tgt_pc
            )

    def _strip_docs(m: dict[str, Any]) -> dict[str, Any]:
        out = {
            k: ({pk: pv for pk, pv in v.items() if pk != "pair_correct"} if k == "prontoqa" and isinstance(v, dict) else v)
            for k, v in m.items()
            if k != "document_bits"
        }
        if out.get("sft_probe") is not None:
            out["sft_probe"] = {k: v for k, v in out["sft_probe"].items() if k != "document_bits"}
        return out

    summary = {
        "manifest": meta,
        "arms": {a: _strip_docs(m) for a, m in metrics.items()},
        "contrasts": contrasts,
        "lua_1200_summary": lua1200_summary,
        "pointer_stress_summary": ptr_summary,
        "iso_crossings": iso_crossings,
    }
    write_json(root / "comparison.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "train", "compare"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--bundles", type=Path, default=Path("/bundles/hula_anchors_v1_g8_r384_t192"))
    ap.add_argument("--data", type=Path, default=Path("/tmp/shards_8k_kestrel_v3"))
    ap.add_argument("--lua600", type=Path, default=Path("/tmp/lua600.json"))
    ap.add_argument("--lua1200", type=Path, default=Path("/root/tmp/followup_panels/lua_1200_confirmation.json"))
    ap.add_argument("--ptr-stress", type=Path, default=Path("/root/tmp/followup_panels/pointer_stress_1200.json"))
    ap.add_argument("--bridge-train", type=Path, default=Path("/root/tmp/followup_panels/bridge_sft_16k_pairs.jsonl"))
    ap.add_argument("--bridge-val", type=Path, default=Path("/root/data/loop_fuel/bridge_220k/val.jsonl"))
    ap.add_argument("--phase", choices=["phase1", "phase2"], default="phase1")
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--arm", type=str, default="G_v2_wide")
    ap.add_argument("--arms", nargs="+", default=list(PHASE1_ARMS))
    ap.add_argument("--sft-steps", type=int, default=250)
    ap.add_argument("--v3-rank", type=int, default=128)
    ap.add_argument("--v3-readout-mode", choices=("dual_tied", "shared_tied"), default="dual_tied")
    ap.add_argument("--v3-attn-mode", choices=("v2_local", "multi_horizon_induction"), default="multi_horizon_induction")
    ap.add_argument("--v3-n-proto", type=int, default=512)
    ap.add_argument("--v3-rail-freeze-steps", type=int, default=-1)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    rfs = None if args.v3_rail_freeze_steps < 0 else int(args.v3_rail_freeze_steps)
    if args.action == "prepare":
        prepare_v3_arms(
            args.root,
            args.bundles,
            args.data,
            phase=args.phase,
            seed=args.seed,
            budget_m=args.budget,
            arms=args.arms,
            v3_rank=args.v3_rank,
            v3_readout_mode=args.v3_readout_mode,
            v3_attn_mode=args.v3_attn_mode,
            v3_n_proto=args.v3_n_proto,
            v3_rail_freeze_steps=rfs,
        )
    elif args.action == "train":
        train_v3_arm(
            args.root,
            args.data,
            args.arm,
            lua600_path=args.lua600,
            lua1200_path=args.lua1200,
            ptr_stress_path=args.ptr_stress,
            bridge_train_path=args.bridge_train,
            bridge_val_path=args.bridge_val,
            sft_steps=args.sft_steps,
            compile_model=not args.no_compile,
        )
    else:
        compare_v3_arms(args.root, args.lua1200, args.ptr_stress)


if __name__ == "__main__":
    main()
