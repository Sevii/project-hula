"""Phase-1 (250K zero-leakage donor capture + 20M scratch ref curve) and
Phase-2 (8-Model Hula Zoo Step-0 benchmark + depth sweeps + generation gallery) worker.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from models.chameleon38.config import Chameleon38ModelConfig
from models.chameleon38.model import Chameleon38Transformer
from models.firefly27.config import Firefly27ModelConfig
from models.firefly27.model import Firefly27Transformer
from models.gemma48.config import Gemma48ModelConfig
from models.gemma48.model import Gemma48Transformer
from models.kestrel25.config import Kestrel25ModelConfig
from models.kestrel25.model import Kestrel25Transformer
from models.kestrel25.data import budget_plan, training_loader, verify_manifest
from models.kestrel25.train import _build_role_weights
from models.loop30.config import Loop30ModelConfig
from models.loop30.model import Loop30Transformer
from models.mantis_raptor.config import MantisRaptorModelConfig
from models.mantis_raptor.model import MantisRaptorTransformer
from models.probeloop50.config import ProbeLoop50ModelConfig
from models.probeloop50.model import ProbeLoop50Transformer
from models.shrew16.config import Shrew16ModelConfig
from models.shrew16.model import Shrew16Transformer
from scripts.loop30_stage0_worker import (
    TOKENIZER_PATH,
    build_eval_cohorts,
    loop30_model_cfg,
    read_json,
    v3_data_cfg,
    write_json,
)
from shared.optim import weighted_cross_entropy_sum_and_z_loss, wsd_lr_at_tokens
from shared.spectral_graft import prontoqa, recipient_eval
from shared.spectral_graft.rail_safe_muon import RailSafeNorMuonAdamW, build_loop30_rail_safe_param_groups
from shared.spectral_graft.stage0_loop30 import golden_section_min, shuffle_consensus_targets
from shared.spectral_graft.zero_shot.adapters.chameleon import compile_chameleon38_zero_shot
from shared.spectral_graft.zero_shot.adapters.dense_seq import (
    compile_emb_only_universal,
    compile_loop30_twopass_zero_shot,
    compile_loop30_zero_shot,
    compile_probeloop50_zero_shot,
)
from shared.spectral_graft.zero_shot.adapters.gemma48 import compile_gemma48_zero_shot
from shared.spectral_graft.zero_shot.adapters.shrew import compile_shrew16_zero_shot
from shared.spectral_graft.zero_shot.adapters.trapdoor_zoo import (
    compile_firefly27_zero_shot,
    compile_kestrel25_zero_shot,
    compile_mantis_raptor_zero_shot,
)
from shared.spectral_graft.zero_shot.anchors import (
    build_blocked_eval_fingerprints,
    capture_hf_donor_causal,
    capture_hula1b_donor_fast,
    sample_zero_leakage_anchors,
)
from shared.spectral_graft.zero_shot.core import ZeroShotConfig, build_zero_shot_consensus
from shared.spectral_graft.zero_shot.eval_suite import (
    EmpiricalNgramBaseline,
    Step0EvalBundle,
    build_synthetic_induction_battery,
    evaluate_step0_model,
    score_cohort_universal,
    score_induction_battery,
)

EXTERNAL_DONORS = [
    {
        "key": "smollm3_3b_base",
        "repo": "HuggingFaceTB/SmolLM3-3B-Base",
        "revision": None,
        "family": "NoPE+RoPE Dense 3B Base",
    },
    {
        "key": "gemma4_e2b_base",
        "repo": "google/gemma-4-E2B",
        "revision": "433813a669639fd7eaa83155828e9000ed357d53",
        "family": "Gemma4 SWA+Global 2B Base",
    },
    {
        "key": "qwen35_4b",
        "repo": "Qwen/Qwen3.5-4B",
        "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "family": "GatedDeltaNet+RoPE 4B",
    },
]


def _load_bundle_dir(bundle_dir: Path, n_grid: int) -> tuple[list[str], dict[str, dict[str, Any]], list[list[int]]]:
    manifest = read_json(bundle_dir / "donors_manifest.json")
    t_ids_list = [[int(x) for x in seq] for seq in manifest["t_ids_list"]]
    donor_keys: list[str] = []
    data: dict[str, dict[str, Any]] = {}
    for ent in manifest["donors"]:
        key = ent["key"]
        p = bundle_dir / ent["file"]
        with np.load(p, allow_pickle=False) as z:
            data[key] = {
                "Z_pca": [z[f"Z_{s}"].astype(np.float32) for s in range(n_grid + 1)],
                "emb_pca": z["emb_pca"].astype(np.float32),
                "H_last_svd_u": z["H_last_svd_u"].astype(np.float32),
                "head_last_svd": z["head_last_svd"].astype(np.float32),
            }
        donor_keys.append(key)
    return donor_keys, data, t_ids_list


def _extract_gemma48_raw_f_from_hf(
    repo_id: str,
    revision: str | None,
    tok: Tokenizer,
    out_path: Path,
) -> dict[str, Any]:
    """Extract exact raw Gemma-4-E2B Layer-0 + matched-vocab Gemma-48M (`F`) state_dict directly from HF."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from models.gemma48.config import GEMMA48_DONOR_LAYER_SCALAR
    from shared.spectral_graft.stage0_loop30 import decode_hula_vocab

    dtok = AutoTokenizer.from_pretrained(repo_id, revision=revision, trust_remote_code=False)
    model_hf = AutoModelForImageTextToText.from_pretrained(
        repo_id, revision=revision, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=False
    )
    lm = getattr(model_hf, "language_model", None) or getattr(getattr(model_hf, "model", None), "language_model", None)
    assert lm is not None
    emb_src = lm.embed_tokens.weight.detach().float()  # [V_gemma, 1536]
    layer0 = lm.layers[0]

    # Build fresh Gemma-48M seeded identically to `gemma48_initialization_probe_v1` and overwrite matched rows + layer0
    cfg = Gemma48ModelConfig(init_seed=1729)
    g48 = Gemma48Transformer(cfg).float()
    _, raw_bytes, added = decode_hula_vocab(tok)
    dv = dtok.get_vocab()
    by_bytes: dict[bytes, int | None] = {}
    for piece, idx in dv.items():
        if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
            try:
                key = bytes([int(piece[3:5], 16)])
            except ValueError:
                continue
        else:
            key = piece.replace("▁", " ").encode("utf-8")
        by_bytes[key] = idx if key not in by_bytes else None

    matched = 0
    with torch.no_grad():
        for tid in range(cfg.vocab_size):
            if tid in added:
                continue
            did = by_bytes.get(raw_bytes[tid])
            if did is not None and 0 <= did < emb_src.shape[0]:
                g48.tok_emb.weight[tid].copy_(emb_src[did])
                matched += 1

        # Copy exact Layer-0 tensors
        g48.block.input_layernorm.weight.copy_(layer0.input_layernorm.weight.detach().float())
        g48.block.post_attention_layernorm.weight.copy_(layer0.post_attention_layernorm.weight.detach().float())
        g48.block.pre_feedforward_layernorm.weight.copy_(layer0.pre_feedforward_layernorm.weight.detach().float())
        g48.block.post_feedforward_layernorm.weight.copy_(layer0.post_feedforward_layernorm.weight.detach().float())
        g48.block.self_attn.q_proj.weight.copy_(layer0.self_attn.q_proj.weight.detach().float())
        g48.block.self_attn.k_proj.weight.copy_(layer0.self_attn.k_proj.weight.detach().float())
        g48.block.self_attn.v_proj.weight.copy_(layer0.self_attn.v_proj.weight.detach().float())
        g48.block.self_attn.o_proj.weight.copy_(layer0.self_attn.o_proj.weight.detach().float())
        g48.block.self_attn.q_norm.weight.copy_(layer0.self_attn.q_norm.weight.detach().float())
        g48.block.self_attn.k_norm.weight.copy_(layer0.self_attn.k_norm.weight.detach().float())
        g48.block.mlp.gate_proj.weight.copy_(layer0.mlp.gate_proj.weight.detach().float())
        g48.block.mlp.up_proj.weight.copy_(layer0.mlp.up_proj.weight.detach().float())
        g48.block.mlp.down_proj.weight.copy_(layer0.mlp.down_proj.weight.detach().float())
        ls = getattr(layer0, "layer_scalar", None)
        g48.block.layer_scalar.fill_(float(ls.detach().float().item()) if ls is not None else GEMMA48_DONOR_LAYER_SCALAR)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.to(torch.bfloat16).cpu() for k, v in g48.state_dict().items()},
            "matched_rows": matched,
            "layer_scalar": float(g48.block.layer_scalar.item()),
        },
        out_path,
    )
    del model_hf, lm, g48
    gc.collect()
    return {"matched_rows": matched, "path": str(out_path)}


def run_phase1_capture_crosslab(
    data_dir: Path,
    out_dir: Path,
    *,
    n_grid: int = 16,
    r_fit: int = 512,
    n_prose: int = 600,
    n_lua: int = 500,
    n_pqa: int = 200,
    max_tok: int = 192,
) -> dict[str, Any]:
    """Phase 1A (capture_img w/ transformers>=5): sample zero-leakage 240K anchors & capture Bundle A."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    cfg_data = v3_data_cfg(data_dir, budget_m=100, seed=1729)
    verify_manifest(cfg_data)
    cohorts, _ = build_eval_cohorts(cfg_data, tok)
    paired_pqa = prontoqa.validation_documents(data_dir, tok)

    lua_paths = [
        p
        for p in (
            Path("data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl"),
            Path("tmp/followup_panels/lua_1200_confirmation.json"),
            Path("tmp/followup_panels/pointer_stress_1200.json"),
        )
        if p.is_file()
    ]
    blocked_h, blocked_ng = build_blocked_eval_fingerprints(
        tok,
        frozen_cohort=cohorts["all"],
        reserved_cohort=cohorts["reserved"],
        prontoqa_docs=paired_pqa,
        lua_json_paths=lua_paths,
    )
    print(f"[Phase 1A] Blocked {len(blocked_h)} eval hashes and {len(blocked_ng)} eval 16-grams.")

    anchors_json = out_dir / "anchors_meta.json"
    if anchors_json.exists():
        am = read_json(anchors_json)
        anchor_texts = am["anchor_texts"]
        t_ids_list = am["t_ids_list"]
        anc_meta = am["meta"]
        print(f"[Phase 1A] Reusing existing audited anchor bank ({anc_meta['n_passages']} passages, {anc_meta['total_tokens']} tokens).")
    else:
        anchor_texts, t_ids_list, anc_meta = sample_zero_leakage_anchors(
            data_dir,
            tok,
            blocked_hashes=blocked_h,
            blocked_ngrams=blocked_ng,
            n_passages_by_domain={"prose": n_prose, "lua_starcoder": n_lua, "prontoqa": n_pqa},
            max_tok_per_passage=max_tok,
            seed=2027,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(anchors_json, {"anchor_texts": anchor_texts, "t_ids_list": t_ids_list, "meta": anc_meta})
        print(
            f"[Phase 1A] Sampled {anc_meta['n_passages']} zero-leakage passages "
            f"({anc_meta['total_tokens']} tokens, rejected {anc_meta['rejected_eval_16gram_overlaps']} overlaps)."
        )

    val_idx = set(range(5, len(t_ids_list), 7))
    fit_mask = np.concatenate([np.full(len(t_ids_list[i]), i not in val_idx, dtype=bool) for i in range(len(t_ids_list))])
    sink_free = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
    fit_sf = fit_mask & sink_free

    xl_dir = out_dir / "crosslab"
    xl_dir.mkdir(parents=True, exist_ok=True)
    donor_entries: list[dict[str, Any]] = []
    t0_all = time.time()

    for spec in EXTERNAL_DONORS:
        t0 = time.time()
        c_path = xl_dir / f"{spec['key']}.npz"
        print(f"[Phase 1A] Capturing {spec['key']} ({spec['repo']}) with strict causal alignment...")
        b = capture_hf_donor_causal(
            spec["repo"],
            anchor_texts,
            tok,
            fit_sf,
            fit_mask,
            n_grid=n_grid,
            r_fit=r_fit,
            device=device,
            revision=spec["revision"],
            cache_path=c_path,
            purge_hf_cache=(spec["key"] != "gemma4_e2b_base"),
        )
        dt = time.time() - t0
        donor_entries.append(
            {
                "key": spec["key"],
                "repo": spec["repo"],
                "revision": spec["revision"],
                "family": spec["family"],
                "file": c_path.name,
                "d_model": int(b["d_model"]),
                "n_layers_raw": int(b["n_layers_raw"]),
                "lg_cos": round(float(b["lg_cos"]), 5),
                "vocab_stats": b["vocab_stats"],
                "causal_align_stats": b.get("causal_align_stats", {}),
                "seconds": round(dt, 1),
            }
        )
        print(f"  -> {spec['key']} done in {dt:.1f}s (causal_stats={b.get('causal_align_stats', {})})")

        # While Gemma-4-E2B is still in local HF cache, extract Gemma-48M raw Layer-0 copy `F`!
        if spec["key"] == "gemma4_e2b_base":
            g48_f_path = out_dir / "gemma48_raw_F.pt"
            if not g48_f_path.exists():
                print("[Phase 1A] Extracting Gemma-48M raw Layer-0 copy (F) from pinned Gemma-4-E2B...")
                info_f = _extract_gemma48_raw_f_from_hf(spec["repo"], spec["revision"], tok, g48_f_path)
                print(f"  -> Saved {g48_f_path} (matched_rows={info_f['matched_rows']})")

    manifest = {
        "n_grid": n_grid,
        "r_fit": r_fit,
        "anchor_meta": anc_meta,
        "t_ids_list": t_ids_list,
        "donors": donor_entries,
        "elapsed_s": round(time.time() - t0_all, 1),
    }
    write_json(xl_dir / "donors_manifest.json", manifest)
    return manifest


def run_phase1b_hula1b_and_scratch_curve(
    data_dir: Path,
    out_dir: Path,
    hula1b_ckpt: Path,
    *,
    n_grid: int = 16,
    r_fit: int = 512,
    scratch_tokens_m: int = 20,
) -> dict[str, Any]:
    """Phase 1B (train_img): capture Bundle B (Hula-1B exact-vocab) + log 0M->20M Scratch ref curve."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    am = read_json(out_dir / "anchors_meta.json")
    t_ids_list = am["t_ids_list"]
    anc_meta = am["meta"]
    val_idx = set(range(5, len(t_ids_list), 7))
    fit_mask = np.concatenate([np.full(len(t_ids_list[i]), i not in val_idx, dtype=bool) for i in range(len(t_ids_list))])
    sink_free = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
    fit_sf = fit_mask & sink_free

    # 1. Capture exact-8K-vocab Hula-1B teacher (Mantis-Raptor 1B EMA)
    h1b_dir = out_dir / "hula1b"
    h1b_dir.mkdir(parents=True, exist_ok=True)
    h1b_npz = h1b_dir / "mantis_raptor_1b.npz"
    t0 = time.time()
    print(f"[Phase 1B] Capturing exact-8K-vocab Hula-1B donor from {hula1b_ckpt}...")
    b_h = capture_hula1b_donor_fast(
        hula1b_ckpt, t_ids_list, fit_sf, fit_mask, n_grid=n_grid, r_fit=r_fit, device=device, batch_size=16, cache_path=h1b_npz
    )
    dt_h = time.time() - t0
    h1b_manifest = {
        "n_grid": n_grid,
        "r_fit": r_fit,
        "anchor_meta": anc_meta,
        "t_ids_list": t_ids_list,
        "donors": [
            {
                "key": "mantis_raptor_1b",
                "arch": b_h.get("arch", "mantis_raptor"),
                "file": h1b_npz.name,
                "d_model": int(b_h["d_model"]),
                "seconds": round(dt_h, 1),
            }
        ],
    }
    write_json(h1b_dir / "donors_manifest.json", h1b_manifest)
    print(f"  -> Hula-1B donor captured in {dt_h:.1f}s")

    # 2. Log dense 0M -> 20M Scratch NorMuon reference curve on Loop30!
    curve_path = out_dir / "scratch_ref_curve_20m.json"
    if curve_path.exists():
        print(f"[Phase 1B] Reusing existing scratch reference curve at {curve_path}")
        return {"hula1b": h1b_manifest, "scratch_curve": read_json(curve_path)}

    print(f"[Phase 1B] Logging Loop30 Scratch 0M -> {scratch_tokens_m}M token equivalence curve...")
    cfg_data = v3_data_cfg(data_dir, budget_m=100, seed=1729, micro_batch_size=8)
    verify_manifest(cfg_data)
    budget_plan(cfg_data)
    cohorts, _ = build_eval_cohorts(cfg_data, tok)
    ind_bat = build_synthetic_induction_battery(tok, lags=(4, 16, 64, 128), n_per_lag=25, seed=1729)

    torch.manual_seed(1729)
    m_cfg = loop30_model_cfg()
    model = Loop30Transformer(m_cfg).to(device).float()
    param_groups = build_loop30_rail_safe_param_groups(
        model, rail_start=None, d_star=None, spine_end=0, muon_weight_decay=0.05, adam_weight_decay=0.1
    )
    peak_adam_lr = 3e-4
    peak_muon_lr = 0.003
    opt = RailSafeNorMuonAdamW(
        param_groups,
        muon_lr=peak_muon_lr,
        adam_lr=peak_adam_lr,
        muon_weight_decay=0.05,
        adam_weight_decay=0.1,
        freeze_ballast_rail=False,
    )

    role_weights = _build_role_weights(cfg_data)
    loader = training_loader(cfg_data, role_weights)
    milestones = [0, 500_000, 1_000_000, 2_000_000, 3_000_000, 5_000_000, 8_000_000, 12_000_000, 16_000_000, 20_000_000]
    milestones = [m for m in milestones if m <= scratch_tokens_m * 1_000_000]
    next_ms_idx = 0
    curve_rows: list[dict[str, Any]] = []

    def _log_point(seen_tok: int) -> None:
        fr = score_cohort_universal(model, cohorts["all"], domain_counts=recipient_eval.DOMAINS, primary_domains=recipient_eval.PRIMARY)
        rs = score_cohort_universal(model, cohorts["reserved"])
        ind = score_induction_battery(model, ind_bat)
        row = {
            "tokens": seen_tok,
            "tokens_m": round(seen_tok / 1e6, 3),
            "prose_code_bpb": fr["prose_code_bpb"],
            "prose_bpb": fr["domain_bpb"]["prose"],
            "lua_bpb": fr["domain_bpb"]["lua_starcoder"],
            "reserved_bpb": rs["overall_bpb"],
            "prose_code_top1": fr["prose_code_top1"],
            "prose_code_top5": fr["prose_code_top5"],
            "ind_top1": ind["overall_top1"],
            "ind_beat_foil": ind["overall_beat_foil"],
        }
        curve_rows.append(row)
        print(
            f"  [Scratch {row['tokens_m']:5.2f}M] P+L={row['prose_code_bpb']:.4f} "
            f"Res={row['reserved_bpb']:.4f} t1={row['prose_code_top1']*100:4.1f}% ind={row['ind_top1']*100:4.1f}%",
            flush=True,
        )

    _log_point(0)
    next_ms_idx = 1
    seen = 0
    total_target = scratch_tokens_m * 1_000_000
    grad_accum = 2  # 2 * 8 * 2048 = 32,768 tokens/update
    t_tr = time.time()

    while seen < total_target:
        adam_lr = wsd_lr_at_tokens(
            seen, 3_000_000, 80_000_000, 100_007_936, peak_adam_lr, min_lr_ratio=0.01, decay_shape="1-sqrt"
        )
        muon_lr = wsd_lr_at_tokens(
            seen, 3_000_000, 80_000_000, 100_007_936, peak_muon_lr, min_lr_ratio=0.01, decay_shape="1-sqrt"
        )
        opt.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)
        step_batch = loader.next_step_batch(grad_accum_steps=grad_accum, device=device)
        opt.zero_grad(set_to_none=True)
        inv_w = 1.0 / max(float(step_batch.global_weight_sum), 1e-6)
        inv_v = 1.0 / max(int(step_batch.global_valid_tokens), 1)
        model.train()
        for mb in step_batch.microbatches:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, _, _ = model(mb.input_ids, intra_doc_mask=True, use_flex_mask=False)
                assert logits is not None
                w_ce_sum, _, _, z_sum = weighted_cross_entropy_sum_and_z_loss(
                    logits, mb.targets, mb.token_weights, z_loss_coeff=cfg_data.z_loss_coeff
                )
                loss = w_ce_sum * inv_w + z_sum * inv_v
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_data.grad_clip)
        opt.step()
        seen += grad_accum * 8 * 2048

        while next_ms_idx < len(milestones) and seen >= milestones[next_ms_idx]:
            _log_point(seen)
            next_ms_idx += 1

    curve_out = {"elapsed_s": round(time.time() - t_tr, 1), "points": curve_rows}
    write_json(curve_path, curve_out)
    return {"hula1b": h1b_manifest, "scratch_curve": curve_out}


def run_phase2_zoo_benchmark(
    data_dir: Path,
    bundles_root: Path,
    out_dir: Path,
    *,
    n_grid: int = 16,
    r_fit: int = 512,
    models_to_run: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Phase 2: Compile & benchmark ALL 8 Hula architectures at Step 0 across Bundle A, Bundle B, controls & depth sweeps!"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    cfg_data = v3_data_cfg(data_dir, budget_m=100, seed=1729)
    verify_manifest(cfg_data)
    budget_plan(cfg_data)
    cohorts, _ = build_eval_cohorts(cfg_data, tok)
    paired_pqa = prontoqa.validation_documents(data_dir, tok)
    lua_val_path = Path("data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl")
    lua_pairs = [json.loads(ln) for ln in lua_val_path.read_text().splitlines() if ln.strip()] if lua_val_path.exists() else []
    ind_bat = build_synthetic_induction_battery(tok, lags=(4, 16, 64, 128), n_per_lag=40, seed=1729)

    dk_a, data_a, t_ids_list = _load_bundle_dir(bundles_root / "crosslab", n_grid=n_grid)
    dk_b, data_b, t_ids_b = _load_bundle_dir(bundles_root / "hula1b", n_grid=n_grid)
    assert t_ids_list == t_ids_b, "Bundle A and Bundle B anchor token lists differ!"
    data_hyb = {**data_a, **data_b}
    dk_hyb = sorted(data_hyb.keys())

    scratch_curve_raw = read_json(bundles_root / "scratch_ref_curve_20m.json")
    scratch_pts = [(float(p["tokens_m"]), float(p["prose_code_bpb"])) for p in scratch_curve_raw["points"]]

    val_idx_set = set(range(5, len(t_ids_list), 7))
    val_indices = sorted(val_idx_set)
    fit_seqs = [t_ids_list[i] for i in range(len(t_ids_list)) if i not in val_idx_set]
    val_seqs = [t_ids_list[i] for i in val_indices]

    eval_bundle = Step0EvalBundle(
        hula_tok=tok,
        t_ids_list=t_ids_list,
        val_indices=val_indices,
        induction_battery=ind_bat,
        frozen_cohort=cohorts["all"],
        reserved_cohort=cohorts["reserved"],
        prontoqa_docs=paired_pqa,
        lua_pairs=lua_pairs,
        scratch_curve=scratch_pts,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "zoo_results.json"
    results: dict[str, Any] = read_json(res_path) if res_path.exists() else {
        "n_grid": n_grid,
        "r_fit": r_fit,
        "n_anchors": len(t_ids_list),
        "n_fit_tokens": sum(len(s) for s in fit_seqs),
        "donors_bundle_a": dk_a,
        "donors_bundle_b": dk_b,
        "scratch_ref_curve": scratch_curve_raw["points"],
        "baselines": {},
        "models": {},
    }

    def _save() -> None:
        write_json(res_path, results)

    # 0. Fit-only Empirical 1-gram & 2-gram baselines (scored on exact same Frozen & Reserved cohorts!)
    if "Emp_2gram" not in results["baselines"]:
        print("[Phase 2] Fitting & scoring Empirical 1-gram & 2-gram baselines on 240K fit anchors...")
        ng = EmpiricalNgramBaseline(vocab_size=tok.get_vocab_size())
        ng_hp = ng.fit(fit_seqs)
        val_bytes = sum(max(1, len(tok.decode(s[1:], skip_special_tokens=False).encode("utf-8"))) for s in val_seqs)
        for ord_n in (1, 2):
            anc_ng = ng.score_sequences(val_seqs, val_bytes, order=ord_n)
            fr_ng = ng.score_cohort(cohorts["all"], order=ord_n, domain_counts=recipient_eval.DOMAINS, primary_domains=recipient_eval.PRIMARY)
            rs_ng = ng.score_cohort(cohorts["reserved"], order=ord_n)
            results["baselines"][f"Emp_{ord_n}gram"] = {
                "hp": ng_hp,
                "anchor_val": anc_ng,
                "frozen": fr_ng,
                "reserved": rs_ng,
            }
            print(f"  Emp_{ord_n}gram: P+L={fr_ng['prose_code_bpb']:.4f} Res={rs_ng['overall_bpb']:.4f} AncPPL={anc_ng['ppl']:.1f}")
        _save()

    # Consensus cache keyed by `(bundle_tag, n_layers, rank, readout_mode)` so shared widths never recompute GPA!
    cons_cache: dict[tuple[str, int, int, str], dict[str, Any]] = {}

    def _get_cons(btag: str, n_layers: int, rank: int, rmode: str = "dual_tied") -> dict[str, Any]:
        key = (btag, n_layers, rank, rmode)
        if key not in cons_cache:
            if btag == "A":
                dk, dd = dk_a, data_a
            elif btag == "B":
                dk, dd = dk_b, data_b
            else:
                dk, dd = dk_hyb, data_hyb
            t0 = time.time()
            c = build_zero_shot_consensus(
                dk, dd, t_ids_list, n_layers=n_layers, r_fit=r_fit, rank=rank, device=device,
                logit_mode="raw_mean", readout_mode=rmode,  # type: ignore[arg-type]
            )
            print(f"  [Consensus {btag} L={n_layers} r={rank} {rmode}] ceil_ppl={c['ceiling_ppl']} (sh={c['ceiling_shared_ppl']}) in {time.time()-t0:.1f}s")
            cons_cache[key] = c
        return cons_cache[key]

    def _eval_and_log(tag: str, model: torch.nn.Module, *, layout=None, cons=None, fkw=None, run_gen=True, run_tasks=True, compile_s=0.0) -> dict[str, Any]:
        h_last = None
        vm = None
        if cons is not None:
            vm = cons["val_mask"]
            h_last = cons["H_cons"][-1] if (layout is None or layout.readout_mode == "dual_tied") else cons["H_readout_shared"]
        r = evaluate_step0_model(
            model,
            eval_bundle,
            layout=layout,
            h_cons_last=h_last,
            val_mask=vm,
            forward_kwargs=fkw,
            run_generation=run_gen,
            run_contrastive_lua=run_tasks,
            run_prontoqa=run_tasks,
            max_lua_pairs=200,
            batch_size=4,
        )
        r["compile_seconds"] = round(compile_s, 1)
        if cons is not None:
            r["ceiling_ppl"] = cons["ceiling_ppl"] if (layout is None or layout.readout_mode == "dual_tied") else cons["ceiling_shared_ppl"]
        fr = r["frozen"]
        rs = r["reserved"]
        ind = r["induction"]
        pqa = r.get("prontoqa_contrastive", {})
        lc = r.get("lua_contrastive", {})
        print(
            f"  {tag:36s} | P+L={fr['prose_code_bpb']:.4f} (Pr={fr['domain_bpb']['prose']:.4f} Lua={fr['domain_bpb']['lua_starcoder']:.4f}) "
            f"Res={rs['overall_bpb']:.4f} eq={str(r.get('scratch_eq_tokens_m')):>5s}M | "
            f"t1={fr['prose_code_top1']*100:4.1f}% t5={fr['prose_code_top5']*100:4.1f}% | "
            f"ind={ind['overall_top1']*100:4.1f}%/{ind['overall_beat_foil']*100:4.1f}% | "
            f"pqa={pqa.get('item_acc', 0)*100:4.1f}% luaC={lc.get('side_acc', 0)*100:4.1f}% | {compile_s:5.1f}s"
        )
        return r

    all_models = ("loop30", "shrew16", "probeloop50", "chameleon38", "mantis_raptor", "kestrel25", "firefly27", "gemma48")
    wanted = set(all_models if models_to_run is None else models_to_run)

    # =========================================================================
    # 1. LOOP30 (1-pass & 2-pass, d=512, 29.37M)
    # =========================================================================
    if "loop30" in wanted:
        print("\n=== [1/8] Loop30 (29.37M, d=512, 1-pass & 2-pass) ===")
        mres: dict[str, Any] = results["models"].get("loop30", {})
        cfg1 = loop30_model_cfg()

        torch.manual_seed(1729)
        m_s = Loop30Transformer(cfg1).to(device).float()
        mres["Scratch_0"] = _eval_and_log("loop30/Scratch_0", m_s, run_gen=False, run_tasks=True)
        compile_emb_only_universal(m_s, dk_a, data_a)
        mres["E_full_A"] = _eval_and_log("loop30/E_full_A", m_s, run_gen=False, run_tasks=True)
        del m_s

        # Shuffled control (Bundle A, r=240)
        t0 = time.time()
        c_a240 = _get_cons("A", 8, 240, "dual_tied")
        c_shuf = shuffle_consensus_targets(c_a240, t_ids_list, hula_tok=tok, seed=1729 + 901)
        zc240 = ZeroShotConfig(rank=240, readout_mode="dual_tied", logit_mode="raw_mean")
        m_sh, lay_sh, _ = compile_loop30_zero_shot(cfg1, c_shuf, t_ids_list, zc240, device)
        mres["G_shuf_A_r240"] = _eval_and_log("loop30/G_shuf_A_r240", m_sh, layout=lay_sh, cons=c_shuf, run_gen=False, run_tasks=False, compile_s=time.time() - t0)
        del m_sh

        # Bundle A: r=192, r=240, and r=480 joint_shared_tied
        for tag, r_val, rmode, btag in [
            ("G_A_r192", 192, "dual_tied", "A"),
            ("G_A_r240", 240, "dual_tied", "A"),
            ("G_A_r480_joint", 480, "joint_shared_tied", "A"),
            ("G_B_hula1b_r240", 240, "dual_tied", "B"),
            ("G_B_hula1b_r480_shared", 480, "shared_tied", "B"),
            ("G_Hybrid4_r240", 240, "dual_tied", "HYB"),
        ]:
            t0 = time.time()
            c = _get_cons(btag, 8, r_val, rmode)
            zc = ZeroShotConfig(rank=r_val, readout_mode=rmode, logit_mode="raw_mean")  # type: ignore[arg-type]
            m, lay, info = compile_loop30_zero_shot(cfg1, c, t_ids_list, zc, device)
            res_t = _eval_and_log(f"loop30/{tag}", m, layout=lay, cons=c, run_gen=True, run_tasks=True, compile_s=time.time() - t0)
            res_t["compile_info"] = info
            mres[tag] = res_t
            del m
            torch.cuda.empty_cache()

        # Loop30 Stage-2 Two-Pass Gated (`2 in + 4 core x 2 + 2 out`, 12 effective layers!)
        t0 = time.time()
        cfg2 = Loop30ModelConfig(mode="two_pass_gated", max_seq_len=2048, eos_id=1)
        c12 = _get_cons("A", 12, 240, "dual_tied")
        m2p, lay2p, info2p = compile_loop30_twopass_zero_shot(cfg2, c12, t_ids_list, zc240, device)
        r2p = _eval_and_log("loop30/G_A_2pass_r240", m2p, layout=lay2p, cons=c12, run_gen=True, run_tasks=True, compile_s=time.time() - t0)
        r2p["compile_info"] = info2p
        mres["G_A_2pass_r240"] = r2p
        del m2p
        results["models"]["loop30"] = mres
        _save()
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 2. SHREW-16M (16.62M, d=384, 16-expert Micro-MoE)
    # =========================================================================
    if "shrew16" in wanted:
        print("\n=== [2/8] Shrew-16M (16.62M, d=384, 16-expert Micro-MoE) ===")
        mres = results["models"].get("shrew16", {})
        s_cfg = Shrew16ModelConfig()
        torch.manual_seed(1729)
        ms_scr = Shrew16Transformer(s_cfg).to(device).float()
        mres["Scratch_0"] = _eval_and_log("shrew16/Scratch_0", ms_scr, fkw={"n_passes": 2}, run_gen=False, run_tasks=False)
        compile_emb_only_universal(ms_scr, dk_a, data_a)
        mres["E_full_A"] = _eval_and_log("shrew16/E_full_A", ms_scr, fkw={"n_passes": 2}, run_gen=False, run_tasks=False)
        del ms_scr

        zc_s = ZeroShotConfig(rank=190, readout_mode="dual_tied", logit_mode="raw_mean")
        c_sa = _get_cons("A", 6, 190, "dual_tied")  # 1 pre + 2*2 core + 1 coda = 6
        t0 = time.time()
        ms_z, lay_sz, _ = compile_shrew16_zero_shot(s_cfg, c_sa, t_ids_list, zc_s, device, target_passes=1, zero_core=True)
        mres["G_A_zero_core"] = _eval_and_log("shrew16/G_A_zero_core", ms_z, layout=lay_sz, cons=c_sa, fkw={"n_passes": 1}, run_gen=False, run_tasks=False, compile_s=time.time() - t0)
        del ms_z

        t0 = time.time()
        ms_a, lay_sa, info_sa = compile_shrew16_zero_shot(s_cfg, c_sa, t_ids_list, zc_s, device, target_passes=2, zero_core=False)
        dt_sa = time.time() - t0
        mres["G_A_r190_depth_sweep"] = {}
        for r_p in (1, 2, 4, 6):
            res_p = _eval_and_log(
                f"shrew16/G_A_r190_R{r_p}", ms_a, layout=lay_sa, cons=c_sa, fkw={"n_passes": r_p},
                run_gen=(r_p == 2), run_tasks=(r_p == 2), compile_s=(dt_sa if r_p == 2 else 0.0),
            )
            mres["G_A_r190_depth_sweep"][f"R{r_p}"] = res_p
        mres["G_A_r190_compile_info"] = info_sa
        del ms_a

        t0 = time.time()
        c_sb = _get_cons("B", 6, 190, "dual_tied")
        ms_b, lay_sb, info_sb = compile_shrew16_zero_shot(s_cfg, c_sb, t_ids_list, zc_s, device, target_passes=2, zero_core=False)
        mres["G_B_hula1b_R2"] = _eval_and_log("shrew16/G_B_hula1b_R2", ms_b, layout=lay_sb, cons=c_sb, fkw={"n_passes": 2}, run_gen=True, run_tasks=True, compile_s=time.time() - t0)
        mres["G_B_hula1b_R2"]["compile_info"] = info_sb
        del ms_b
        results["models"]["shrew16"] = mres
        _save()
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 3. PROBELOOP-50M (49.49M, d=640, d_ff=2240, cross-attn core)
    # =========================================================================
    if "probeloop50" in wanted:
        print("\n=== [3/8] ProbeLoop-50M (49.49M, d=640, d_ff=2240) ===")
        mres = results["models"].get("probeloop50", {})
        p_cfg = ProbeLoop50ModelConfig(mode="warmstart")
        torch.manual_seed(1729)
        mp_scr = ProbeLoop50Transformer(p_cfg).to(device).float()
        mres["Scratch_0"] = _eval_and_log("probeloop50/Scratch_0", mp_scr, run_gen=False, run_tasks=False)
        compile_emb_only_universal(mp_scr, dk_a, data_a)
        mres["E_full_A"] = _eval_and_log("probeloop50/E_full_A", mp_scr, run_gen=False, run_tasks=False)
        del mp_scr

        zc_p = ZeroShotConfig(rank=318, readout_mode="dual_tied", logit_mode="raw_mean")
        for tag, btag, r_p, rmode_p in (
            ("G_A_r318", "A", 318, "dual_tied"),
            ("G_B_hula1b_r318", "B", 318, "dual_tied"),
            ("G_B_hula1b_r512_shared", "B", 512, "shared_tied"),
        ):
            t0 = time.time()
            cp = _get_cons(btag, 8, r_p, rmode_p)
            zc_pi = ZeroShotConfig(rank=r_p, readout_mode=rmode_p, logit_mode="raw_mean")  # type: ignore[arg-type]
            mp, lay_p, info_p = compile_probeloop50_zero_shot(p_cfg, cp, t_ids_list, zc_pi, device)
            rp = _eval_and_log(f"probeloop50/{tag}", mp, layout=lay_p, cons=cp, run_gen=True, run_tasks=True, compile_s=time.time() - t0)
            rp["compile_info"] = info_p
            mres[tag] = rp
            del mp
            torch.cuda.empty_cache()

        results["models"]["probeloop50"] = mres
        _save()
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 4. CHAMELEON-38M (38.27M, d=512, K=6 Chebyshev Continuous-Depth Manifold!)
    # =========================================================================
    if "chameleon38" in wanted:
        print("\n=== [4/8] Chameleon-38M (38.27M, d=512, K=6 Chebyshev Continuous-Depth) ===")
        mres = results["models"].get("chameleon38", {})
        c_cfg = Chameleon38ModelConfig()
        torch.manual_seed(1729)
        mc_scr = Chameleon38Transformer(c_cfg).to(device).float()
        mres["Scratch_0"] = _eval_and_log("chameleon38/Scratch_0", mc_scr, fkw={"cycles": 6}, run_gen=False, run_tasks=False)
        compile_emb_only_universal(mc_scr, dk_a, data_a)
        mres["E_full_A"] = _eval_and_log("chameleon38/E_full_A", mc_scr, fkw={"cycles": 6}, run_gen=False, run_tasks=False)
        del mc_scr

        zc_c = ZeroShotConfig(rank=240, readout_mode="dual_tied", logit_mode="raw_mean")
        # Also compile an explicit L=0 (Front-End + Coda only, 6 untied depths) reference!
        t0 = time.time()
        cc_0 = _get_cons("A", 6, 240, "dual_tied")
        mc_0, lay_c0, _ = compile_chameleon38_zero_shot(c_cfg, cc_0, t_ids_list, zc_c, device, target_cycles=0)
        mres["G_A_compiled_L0_frontend_only"] = _eval_and_log(
            "chameleon38/G_A_compiled_L0_only", mc_0, layout=lay_c0, cons=cc_0, fkw={"cycles": 0}, run_gen=False, run_tasks=False, compile_s=time.time() - t0
        )
        del mc_0

        # Main K=6 Exact Chebyshev Trajectory Compilation (`L_fit = 6`, 12 total effective depths!)
        t0 = time.time()
        cc_a = _get_cons("A", 12, 240, "dual_tied")
        mc_a, lay_ca, info_ca = compile_chameleon38_zero_shot(c_cfg, cc_a, t_ids_list, zc_c, device, target_cycles=6)
        dt_ca = time.time() - t0
        mres["G_A_r240_sweep_and_controls"] = {}
        for label, fkw, do_full in [
            ("L0_normal", {"cycles": 0, "cheb_mode": "normal"}, False),
            ("L3_normal", {"cycles": 3, "cheb_mode": "normal"}, False),
            ("L6_normal", {"cycles": 6, "cheb_mode": "normal"}, True),
            ("L6_basis0_only", {"cycles": 6, "cheb_mode": "basis0_only"}, False),
            ("L6_reverse_tau", {"cycles": 6, "cheb_mode": "reverse_tau"}, False),
            ("L9_normal", {"cycles": 9, "cheb_mode": "normal"}, False),
            ("L12_normal", {"cycles": 12, "cheb_mode": "normal"}, False),
            ("L18_normal", {"cycles": 18, "cheb_mode": "normal"}, False),
        ]:
            res_l = _eval_and_log(
                f"chameleon38/G_A_{label}", mc_a, layout=lay_ca, cons=cc_a, fkw=fkw,
                run_gen=do_full, run_tasks=do_full, compile_s=(dt_ca if do_full else 0.0),
            )
            mres["G_A_r240_sweep_and_controls"][label] = res_l
        mres["G_A_r240_compile_info"] = info_ca
        del mc_a

        # Bundle B (Hula-1B exact vocab): both dual_tied r=240 AND full-width shared_tied r=480!
        for b_tag, b_rank, b_rmode in (("G_B_hula1b_L6", 240, "dual_tied"), ("G_B_hula1b_L6_r480_shared", 480, "shared_tied")):
            t0 = time.time()
            cc_b = _get_cons("B", 12, b_rank, b_rmode)
            zc_cb = ZeroShotConfig(rank=b_rank, readout_mode=b_rmode, logit_mode="raw_mean")  # type: ignore[arg-type]
            mc_b, lay_cb, info_cb = compile_chameleon38_zero_shot(c_cfg, cc_b, t_ids_list, zc_cb, device, target_cycles=6)
            mres[b_tag] = _eval_and_log(
                f"chameleon38/{b_tag}", mc_b, layout=lay_cb, cons=cc_b, fkw={"cycles": 6, "cheb_mode": "normal"},
                run_gen=True, run_tasks=True, compile_s=time.time() - t0,
            )
            mres[b_tag]["compile_info"] = info_cb
            del mc_b
            torch.cuda.empty_cache()
        results["models"]["chameleon38"] = mres
        _save()
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 5. MANTIS-RAPTOR (50.07M, d=512, 4 untied Sync + 64-exp MoE Burrow)
    # =========================================================================
    if "mantis_raptor" in wanted:
        print("\n=== [5/8] Mantis-Raptor (50.07M, d=512, 4 untied Sync + 64-exp MoE) ===")
        mres = results["models"].get("mantis_raptor", {})
        r_cfg = MantisRaptorModelConfig()
        torch.manual_seed(1729)
        mr_scr = MantisRaptorTransformer(r_cfg).to(device).float()
        mres["Scratch_0"] = _eval_and_log("mantis_raptor/Scratch_0", mr_scr, fkw={"cycles": 3}, run_gen=False, run_tasks=False)
        compile_emb_only_universal(mr_scr, dk_a, data_a)
        mres["E_full_A"] = _eval_and_log("mantis_raptor/E_full_A", mr_scr, fkw={"cycles": 3}, run_gen=False, run_tasks=False)
        del mr_scr

        zc_r = ZeroShotConfig(rank=240, readout_mode="dual_tied", logit_mode="raw_mean")
        c_ra = _get_cons("A", 9, 240, "dual_tied")
        t0 = time.time()
        mr_a, lay_ra, info_ra = compile_mantis_raptor_zero_shot(r_cfg, c_ra, t_ids_list, zc_r, device, target_cycles=3)
        dt_ra = time.time() - t0
        mres["G_A_r240_depth_sweep"] = {}
        for cyc in (0, 1, 3, 6, 9):
            res_c = _eval_and_log(
                f"mantis_raptor/G_A_C{cyc}", mr_a, layout=lay_ra, cons=c_ra, fkw={"cycles": cyc},
                run_gen=(cyc == 3), run_tasks=(cyc == 3), compile_s=(dt_ra if cyc == 3 else 0.0),
            )
            mres["G_A_r240_depth_sweep"][f"C{cyc}"] = res_c
        mres["G_A_r240_compile_info"] = info_ra
        del mr_a

        t0 = time.time()
        c_rb = _get_cons("B", 9, 240, "dual_tied")
        mr_b, lay_rb, info_rb = compile_mantis_raptor_zero_shot(r_cfg, c_rb, t_ids_list, zc_r, device, target_cycles=3)
        mres["G_B_hula1b_C3"] = _eval_and_log(
            "mantis_raptor/G_B_hula1b_C3", mr_b, layout=lay_rb, cons=c_rb, fkw={"cycles": 3},
            run_gen=True, run_tasks=True, compile_s=time.time() - t0,
        )
        mres["G_B_hula1b_C3"]["compile_info"] = info_rb
        del mr_b
        results["models"]["mantis_raptor"] = mres
        _save()
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 6. KESTREL-25M (25.21M, d=512, tied Sync x 4 + 32 FiLM Specialists)
    # =========================================================================
    if "kestrel25" in wanted:
        print("\n=== [6/8] Kestrel-25M (25.21M, d=512, tied Sync x 4 + 32 FiLM) ===")
        mres = results["models"].get("kestrel25", {})
        k_cfg = Kestrel25ModelConfig()
        torch.manual_seed(1729)
        mk_scr = Kestrel25Transformer(k_cfg).to(device).float()
        mres["Scratch_0"] = _eval_and_log("kestrel25/Scratch_0", mk_scr, fkw={"r_burrow": 4}, run_gen=False, run_tasks=False)
        compile_emb_only_universal(mk_scr, dk_a, data_a)
        mres["E_full_A"] = _eval_and_log("kestrel25/E_full_A", mk_scr, fkw={"r_burrow": 4}, run_gen=False, run_tasks=False)
        del mk_scr

        zc_k = ZeroShotConfig(rank=240, readout_mode="dual_tied", logit_mode="raw_mean")
        c_ka = _get_cons("A", 10, 240, "dual_tied")
        t0 = time.time()
        mk_a, lay_ka, info_ka = compile_kestrel25_zero_shot(k_cfg, c_ka, t_ids_list, zc_k, device, target_cycles=4)
        dt_ka = time.time() - t0
        mres["G_A_r240_depth_sweep"] = {}
        for label, fkw, do_full in [
            ("R0", {"r_burrow": 0}, False),
            ("R2", {"r_burrow": 2}, False),
            ("R4", {"r_burrow": 4}, True),
            ("R4_no_film", {"r_burrow": 4, "disable_conditioning": True}, False),
            ("R8", {"r_burrow": 8}, False),
            ("R12", {"r_burrow": 12}, False),
        ]:
            res_k = _eval_and_log(
                f"kestrel25/G_A_{label}", mk_a, layout=lay_ka, cons=c_ka, fkw=fkw,
                run_gen=do_full, run_tasks=do_full, compile_s=(dt_ka if do_full else 0.0),
            )
            mres["G_A_r240_depth_sweep"][label] = res_k
        mres["G_A_r240_compile_info"] = info_ka
        del mk_a

        t0 = time.time()
        c_kb = _get_cons("B", 10, 240, "dual_tied")
        mk_b, lay_kb, info_kb = compile_kestrel25_zero_shot(k_cfg, c_kb, t_ids_list, zc_k, device, target_cycles=4)
        mres["G_B_hula1b_R4"] = _eval_and_log(
            "kestrel25/G_B_hula1b_R4", mk_b, layout=lay_kb, cons=c_kb, fkw={"r_burrow": 4},
            run_gen=True, run_tasks=True, compile_s=time.time() - t0,
        )
        mres["G_B_hula1b_R4"]["compile_info"] = info_kb
        del mk_b
        results["models"]["kestrel25"] = mres
        _save()
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 7. FIREFLY-27M (27.14M, d=512, Kuramoto Oscillators + 32-exp MoE)
    # =========================================================================
    if "firefly27" in wanted:
        print("\n=== [7/8] Firefly-27M (27.14M, d=512, Kuramoto Phase Oscillators) ===")
        mres = results["models"].get("firefly27", {})
        f_cfg = Firefly27ModelConfig()
        torch.manual_seed(1729)
        mf_scr = Firefly27Transformer(f_cfg).to(device).float()
        mres["Scratch_0"] = _eval_and_log("firefly27/Scratch_0", mf_scr, fkw={"cycles": 3}, run_gen=False, run_tasks=False)
        compile_emb_only_universal(mf_scr, dk_a, data_a)
        mres["E_full_A"] = _eval_and_log("firefly27/E_full_A", mf_scr, fkw={"cycles": 3}, run_gen=False, run_tasks=False)
        del mf_scr

        zc_f = ZeroShotConfig(rank=240, readout_mode="dual_tied", logit_mode="raw_mean")
        c_fa = _get_cons("A", 9, 240, "dual_tied")
        t0 = time.time()
        mf_a, lay_fa, info_fa = compile_firefly27_zero_shot(f_cfg, c_fa, t_ids_list, zc_f, device, target_cycles=3)
        dt_fa = time.time() - t0
        mres["G_A_r240_depth_sweep"] = {}
        for label, fkw, do_full in [
            ("C0", {"cycles": 0, "phase_mode": "normal"}, False),
            ("C1", {"cycles": 1, "phase_mode": "normal"}, False),
            ("C3_normal", {"cycles": 3, "phase_mode": "normal"}, True),
            ("C3_zero_nope", {"cycles": 3, "phase_mode": "zero_nope_phase"}, False),
            ("C3_uncoupled", {"cycles": 3, "phase_mode": "uncoupled"}, False),
            ("C6", {"cycles": 6, "phase_mode": "normal"}, False),
            ("C9", {"cycles": 9, "phase_mode": "normal"}, False),
        ]:
            res_f = _eval_and_log(
                f"firefly27/G_A_{label}", mf_a, layout=lay_fa, cons=c_fa, fkw=fkw,
                run_gen=do_full, run_tasks=do_full, compile_s=(dt_fa if do_full else 0.0),
            )
            mres["G_A_r240_depth_sweep"][label] = res_f
        mres["G_A_r240_compile_info"] = info_fa
        del mf_a

        t0 = time.time()
        c_fb = _get_cons("B", 9, 240, "dual_tied")
        mf_b, lay_fb, info_fb = compile_firefly27_zero_shot(f_cfg, c_fb, t_ids_list, zc_f, device, target_cycles=3)
        mres["G_B_hula1b_C3"] = _eval_and_log(
            "firefly27/G_B_hula1b_C3", mf_b, layout=lay_fb, cons=c_fb, fkw={"cycles": 3, "phase_mode": "normal"},
            run_gen=True, run_tasks=True, compile_s=time.time() - t0,
        )
        mres["G_B_hula1b_C3"]["compile_info"] = info_fb
        del mf_b
        results["models"]["firefly27"] = mres
        _save()
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 8. GEMMA-48M (47.98M, d=1536, d_ff=6144): Raw Copy (F) vs Full-Width Spectral Graft (G-full)!
    # =========================================================================
    if "gemma48" in wanted:
        print("\n=== [8/8] Gemma-48M (47.98M, d=1536, d_ff=6144): Raw Copy F vs Full-Width G-full ===")
        mres = results["models"].get("gemma48", {})
        g_cfg = Gemma48ModelConfig()
        torch.manual_seed(1729)
        mg_scr = Gemma48Transformer(g_cfg).to(device).float()
        mres["Scratch_0"] = _eval_and_log("gemma48/Scratch_0", mg_scr, fkw={"passes": 4}, run_gen=False, run_tasks=False)
        compile_emb_only_universal(mg_scr, dk_a, data_a)
        mres["E_full_A"] = _eval_and_log("gemma48/E_full_A", mg_scr, fkw={"passes": 4}, run_gen=False, run_tasks=False)
        del mg_scr

        # Raw Gemma-4-E2B Layer-0 Copy (`F`): both raw default scale (0.25) AND fit-calibrated scale!
        raw_f_pt = bundles_root / "gemma48_raw_F.pt"
        if raw_f_pt.exists():
            ckpt_f = torch.load(raw_f_pt, map_location=device, weights_only=True)
            mg_f = Gemma48Transformer(g_cfg).to(device).float()
            mg_f.load_state_dict({k: v.float() for k, v in ckpt_f["state_dict"].items()})
            mres["RawCopy_F_default_P4"] = _eval_and_log(
                "gemma48/RawCopy_F_default_P4", mg_f, fkw={"passes": 4}, run_gen=False, run_tasks=False
            )
            # Fit-only 1-scalar calibration of `logit_log_scale` for fair Step-0 BPB comparison!
            mg_f.eval()
            h_l, y_l, tot = [], [], 0
            for i, ids in enumerate(t_ids_list):
                if i in val_idx_set or len(ids) < 2:
                    continue
                t_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
                ho, _ = mg_f.forward_hidden(t_in, passes=4, intra_doc_mask=False, use_flex_mask=False)
                h_l.append(ho[0].float())
                y_l.append(torch.tensor(ids[1:], dtype=torch.long, device=device))
                tot += len(ids) - 1
                if tot >= 2048:
                    break
            raw_lg = F.linear(torch.cat(h_l, dim=0), mg_f.tok_emb.weight.float())
            y_cat = torch.cat(y_l, dim=0)
            cap = float(g_cfg.logit_softcap)
            best_ls = golden_section_min(
                lambda ls: float(F.cross_entropy(cap * torch.tanh(math.exp(ls) * raw_lg / cap), y_cat).item()),
                lo=-3.0, hi=4.0, iters=32,
            )
            with torch.no_grad():
                mg_f.logit_log_scale.fill_(best_ls)
            mres["RawCopy_F_cal_P4"] = _eval_and_log(
                "gemma48/RawCopy_F_cal_P4", mg_f, fkw={"passes": 4}, run_gen=True, run_tasks=True
            )
            mres["RawCopy_F_cal_P1"] = _eval_and_log(
                "gemma48/RawCopy_F_cal_P1", mg_f, fkw={"passes": 1}, run_gen=False, run_tasks=False
            )
            del mg_f

        # Full-Width Spectral Graft into Gemma-48M (`rank = 512`, `d_ff = 6,144`!)
        zc_g = ZeroShotConfig(rank=512, readout_mode="dual_tied", logit_mode="raw_mean")
        c_ga = _get_cons("A", 4, 512, "dual_tied")
        t0 = time.time()
        mg_a1, lay_ga1, info_ga1 = compile_gemma48_zero_shot(g_cfg, c_ga, t_ids_list, zc_g, device, target_passes=1)
        mres["G_A_r512_P1"] = _eval_and_log(
            "gemma48/G_A_r512_P1", mg_a1, layout=lay_ga1, cons=c_ga, fkw={"passes": 1},
            run_gen=True, run_tasks=True, compile_s=time.time() - t0,
        )
        mres["G_A_r512_P1"]["compile_info"] = info_ga1
        del mg_a1

        t0 = time.time()
        mg_a4, lay_ga4, info_ga4 = compile_gemma48_zero_shot(g_cfg, c_ga, t_ids_list, zc_g, device, target_passes=4)
        dt_ga4 = time.time() - t0
        mres["G_A_r512_P4_sweep"] = {}
        for p_eval in (1, 2, 4):
            res_p = _eval_and_log(
                f"gemma48/G_A_r512_P4eval{p_eval}", mg_a4, layout=lay_ga4, cons=c_ga, fkw={"passes": p_eval},
                run_gen=(p_eval == 4), run_tasks=(p_eval == 4), compile_s=(dt_ga4 if p_eval == 4 else 0.0),
            )
            mres["G_A_r512_P4_sweep"][f"P{p_eval}"] = res_p
        mres["G_A_r512_P4_compile_info"] = info_ga4
        del mg_a4

        # Bundle B (Hula-1B exact vocab, r=512 -> capped at bundle B r_fit=512!)
        t0 = time.time()
        c_gb = _get_cons("B", 4, 512, "dual_tied")
        mg_b, lay_gb, info_gb = compile_gemma48_zero_shot(g_cfg, c_gb, t_ids_list, zc_g, device, target_passes=1)
        mres["G_B_hula1b_r512_P1"] = _eval_and_log(
            "gemma48/G_B_hula1b_r512_P1", mg_b, layout=lay_gb, cons=c_gb, fkw={"passes": 1},
            run_gen=True, run_tasks=True, compile_s=time.time() - t0,
        )
        mres["G_B_hula1b_r512_P1"]["compile_info"] = info_gb
        del mg_b
        results["models"]["gemma48"] = mres
        _save()
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n[Phase 2] COMPLETE! Saved full zoo audit to {res_path}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("phase1a", "phase1b", "phase2"), required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--bundles-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hula1b-ckpt", type=Path, default=Path("/bundles/hula1b_teachers/mantis_raptor_1b_ema.pt"))
    ap.add_argument("--n-grid", type=int, default=16)
    ap.add_argument("--r-fit", type=int, default=512)
    ap.add_argument("--models", type=str, default="")
    args = ap.parse_args()

    if args.mode == "phase1a":
        run_phase1_capture_crosslab(args.data_dir, args.bundles_dir, n_grid=args.n_grid, r_fit=args.r_fit)
    elif args.mode == "phase1b":
        run_phase1b_hula1b_and_scratch_curve(args.data_dir, args.bundles_dir, args.hula1b_ckpt, n_grid=args.n_grid, r_fit=args.r_fit)
    else:
        mlist = [x.strip() for x in args.models.split(",") if x.strip()] or None
        run_phase2_zoo_benchmark(args.data_dir, args.bundles_dir, args.out_dir, n_grid=args.n_grid, r_fit=args.r_fit, models_to_run=mlist)


if __name__ == "__main__":
    main()
