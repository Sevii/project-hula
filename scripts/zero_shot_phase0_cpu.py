"""Phase 0 ($0, Local CPU) — Pure Step-0 Ceiling Lab on Loop30.

Compares on cached cross-lab bundles (`tmp/hf_donor_bundles/hula_anchors_v1_g8_r384_t192`)
AND local exact-vocab 1B Mantis-Raptor donor (`runs/mantis_raptor/mantis_raptor_continue_1b_l40s_v1`):
  1. Scratch-0 (random init)
  2. Emp-1gram & Emp-2gram (fit-only n-gram baselines!)
  3. E512_dual_emb (embedding-only baseline)
  4. G_v3_baseline (prior training-init recipe: rank=96, n_proto=512, raw_mean)
  5. Lever ablations on Loop30 Stage 1:
     - L1: rank=240 dual_tied + zero free noise + logprob_clipped + auto_ridge
     - L2: + 100% d_ff spherical k-means + bilinear channels
     - L3: + 2-layer induction scratchpad (`sp_dim=32`, rank=224)
     - L4: joint_shared_tied rank=384 (100% of cached r_fit!)
     - L5: Loop30 Stage 2 (`two_pass_gated`, 12 effective layers!)
  6. Cross-Lab (3B-4B) vs Exact-Vocab Hula-1B (`Mantis-Raptor` 1B) head-to-head!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from models.loop30.config import Loop30ModelConfig
from models.loop30.model import Loop30Transformer
from scripts.loop30_stage0_worker import TOKENIZER_PATH, load_donor_bundles, loop30_model_cfg
from shared.spectral_graft.hula_anchors import get_hula_anchors
from shared.spectral_graft.stage0_loop30 import (
    build_fitwide_consensus,
    capture_local_hula_donor,
    compile_loop30_emb512_dual,
    compile_loop30_stage0,
)
from shared.spectral_graft.zero_shot.adapters.dense_seq import (
    compile_loop30_twopass_zero_shot,
    compile_loop30_zero_shot,
)
from shared.spectral_graft.zero_shot.core import (
    ZeroShotConfig,
    build_zero_shot_consensus,
)
from shared.spectral_graft.zero_shot.eval_suite import (
    EmpiricalNgramBaseline,
    Step0EvalBundle,
    build_synthetic_induction_battery,
    evaluate_step0_model,
)

BUNDLES_DIR = Path("tmp/hf_donor_bundles/hula_anchors_v1_g8_r384_t192")
RAPTOR_1B_RUN = Path("runs/mantis_raptor/mantis_raptor_continue_1b_l40s_v1")
LOCAL_LUA_VAL = Path("data/loop_fuel/lua_eval_v1/eval/val_pairs.jsonl")
LOCAL_QUICK_MID = Path("data/eval/quick_mid_2048_v1.json")
OUT_JSON = Path("tmp/zero_shot_phase0_cpu_results.json")


def _load_local_eval_docs(tok: Tokenizer, max_per_dom: int = 10) -> list[tuple[str, list[int], int]]:
    """Load disjoint local prose & Lua eval docs from `quick_mid_2048_v1.json` & `val_pairs.jsonl`."""
    docs: list[tuple[str, list[int], int]] = []
    prose_have = 0
    if LOCAL_QUICK_MID.exists():
        raw = json.loads(LOCAL_QUICK_MID.read_text())
        for item in raw.get("items", []):
            if prose_have >= max_per_dom:
                break
            pref = item.get("prefix")
            if isinstance(pref, list) and len(pref) >= 48:
                ids = [int(x) for x in pref[:256]]
            elif isinstance(pref, str) and len(pref) >= 200:
                ids = tok.encode(pref[:1600], add_special_tokens=False).ids[:256]
            else:
                continue
            if len(ids) >= 48:
                rest_b = len(tok.decode(ids[1:], skip_special_tokens=False).encode("utf-8"))
                if rest_b > 0:
                    docs.append(("prose", ids, rest_b))
                    prose_have += 1
    lua_have = 0
    if LOCAL_LUA_VAL.exists():
        for line in LOCAL_LUA_VAL.read_text().splitlines():
            if lua_have >= max_per_dom:
                break
            row = json.loads(line)
            txt = row["a"]["prompt"] + str(row["a"]["answer"])
            ids = tok.encode(txt, add_special_tokens=False).ids[:256]
            if len(ids) >= 24:
                rest_b = len(tok.decode(ids[1:], skip_special_tokens=False).encode("utf-8"))
                if rest_b > 0:
                    docs.append(("lua", ids, rest_b))
                    lua_have += 1
    return docs


def _load_local_lua_pairs(limit: int = 80) -> list[dict[str, Any]]:
    if not LOCAL_LUA_VAL.exists():
        return []
    pairs = []
    for line in LOCAL_LUA_VAL.read_text().splitlines():
        if len(pairs) >= limit:
            break
        pairs.append(json.loads(line))
    return pairs


def _print_row(name: str, res: dict[str, Any], compile_s: float = 0.0) -> None:
    av = res["anchor_val"]
    le = res.get("local_eval", {})
    ind = res["induction"]
    lc = res.get("lua_contrastive", {})
    diag = res.get("diagnostics", {})
    print(
        f"{name:28s} | anc_bpb={av['bpb']:.4f} ppl={av['ppl']:7.1f} t1={av['top1']*100:4.1f}% t5={av['top5']*100:4.1f}% | "
        f"loc_bpb={le.get('pooled_bpb', float('nan')):.4f} | "
        f"ind_t1={ind['overall_top1']*100:4.1f}% ind_foil={ind['overall_beat_foil']*100:4.1f}% | "
        f"lua_pair={lc.get('pair_both_acc', float('nan'))*100:4.1f}% | "
        f"sp={str(diag.get('spine_cos')):>6s} rk={str(diag.get('eff_rank')):>5s} | {compile_s:5.1f}s"
    )


def main() -> None:
    device = torch.device("cpu")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    anchors = get_hula_anchors()
    anchor_texts = [txt for _, txt in anchors]
    t_ids_list = [tok.encode(txt, add_special_tokens=False).ids[:192] for txt in anchor_texts]
    val_idx_set = set(range(5, len(t_ids_list), 7))
    val_indices = sorted(val_idx_set)
    fit_seqs = [t_ids_list[i] for i in range(len(t_ids_list)) if i not in val_idx_set]
    val_seqs = [t_ids_list[i] for i in val_indices]

    print(f"Loaded {len(t_ids_list)} anchors ({len(fit_seqs)} fit, {len(val_seqs)} val).")
    donor_keys_xl, data_xl, t_ids_saved = load_donor_bundles(BUNDLES_DIR, 8)
    if t_ids_saved is not None:
        t_ids_list = t_ids_saved
        val_idx_set = set(range(5, len(t_ids_list), 7))
        val_indices = sorted(val_idx_set)
        fit_seqs = [t_ids_list[i] for i in range(len(t_ids_list)) if i not in val_idx_set]
        val_seqs = [t_ids_list[i] for i in val_indices]
    print(f"Loaded cached cross-lab donors: {donor_keys_xl}")

    # Build shared Phase-0 eval bundle
    ind_battery = build_synthetic_induction_battery(tok, lags=(4, 16, 64, 128), n_per_lag=20, seed=1729)
    local_docs = _load_local_eval_docs(tok, max_per_dom=10)
    lua_pairs = _load_local_lua_pairs(limit=60)
    eval_bundle = Step0EvalBundle(
        hula_tok=tok,
        t_ids_list=t_ids_list,
        val_indices=val_indices,
        induction_battery=ind_battery,
        local_prose_code_docs=local_docs,
        lua_pairs=lua_pairs,
    )

    results: dict[str, Any] = {"donors_crosslab": donor_keys_xl, "arms": {}}

    # 0. Fit-only Empirical 1-gram and 2-gram baselines!
    ngram = EmpiricalNgramBaseline(vocab_size=tok.get_vocab_size())
    ng_hp = ngram.fit(fit_seqs)
    val_bytes = sum(max(1, len(tok.decode(s[1:], skip_special_tokens=False).encode("utf-8"))) for s in val_seqs)
    loc_seqs = [ids for _, ids, _ in local_docs]
    loc_bytes = sum(nb for _, _, nb in local_docs)
    for ord_n in (1, 2):
        anc_ng = ngram.score_sequences(val_seqs, val_bytes, order=ord_n)
        loc_ng = ngram.score_sequences(loc_seqs, loc_bytes, order=ord_n)
        results["arms"][f"Emp_{ord_n}gram"] = {"anchor_val": anc_ng, "local_eval": loc_ng, "hp": ng_hp}
        print(
            f"{f'Emp_{ord_n}gram':28s} | anc_bpb={anc_ng['bpb']:.4f} ppl={anc_ng['ppl']:7.1f} t1={anc_ng['top1']*100:4.1f}% t5={anc_ng['top5']*100:4.1f}% | "
            f"loc_bpb={loc_ng['bpb']:.4f} (fit-only n-gram baseline)"
        )

    cfg1 = loop30_model_cfg()

    # 1. Scratch-0
    torch.manual_seed(1729)
    m_scr = Loop30Transformer(cfg1).float()
    r_scr = evaluate_step0_model(m_scr, eval_bundle, run_generation=False, max_lua_pairs=60)
    results["arms"]["Scratch_0"] = r_scr
    _print_row("Scratch_0", r_scr)

    # 2. E512_dual_emb
    t0 = time.time()
    m_e512 = compile_loop30_emb512_dual(cfg1, donor_keys_xl, data_xl, seed=1729)
    dt = time.time() - t0
    r_e512 = evaluate_step0_model(m_e512, eval_bundle, run_generation=False, max_lua_pairs=60)
    results["arms"]["E512_dual_emb"] = r_e512
    _print_row("E512_dual_emb", r_e512, dt)

    # 3. Prior champion training-init recipe (`G_v3_attn_induct`, rank=96, n_proto=512, raw_mean)
    t0 = time.time()
    cons_v3 = build_fitwide_consensus(donor_keys_xl, data_xl, t_ids_list, 8, r_fit=384, rank=96, device=device)
    m_v3, lay_v3, _ = compile_loop30_stage0(
        cfg1,
        cons_v3,
        t_ids_list,
        rank=96,
        device=device,
        readout_mode="dual_tied",
        attn_mode="multi_horizon_induction",
        b0=5.0,
        univ_scale_end=4.0,
        dial_emb_std=0.05,
        out_emb_std=None,
        bias_emb_std=None,
        equalize_final_norm=True,
        free_out_std=0.005,
        n_proto=512,
        seed=1729,
    )
    dt = time.time() - t0
    r_v3 = evaluate_step0_model(
        m_v3, eval_bundle, layout=lay_v3, h_cons_last=cons_v3["H_cons"][-1], val_mask=cons_v3["val_mask"],
        run_generation=True, max_lua_pairs=60,
    )
    r_v3["ceiling_ppl"] = cons_v3["ceiling_ppl"]
    results["arms"]["G_v3_baseline_r96"] = r_v3
    _print_row("G_v3_baseline_r96", r_v3, dt)

    # 4. Step-0 Ceiling Ablations on Cross-Lab Cached Bundle (using Phase-0 tuned raw_mean + sharp attn=10 + block-CV!)
    configs = [
        (
            "ZS_r192_raw_fullff",
            ZeroShotConfig(rank=192, readout_mode="dual_tied", logit_mode="raw_mean", dial_emb_std=0.0),
            0,
        ),
        (
            "ZS_r240_raw_fullff",
            ZeroShotConfig(rank=240, readout_mode="dual_tied", logit_mode="raw_mean", dial_emb_std=0.0),
            0,
        ),
        (
            "ZS_r224_raw_indpad32",
            ZeroShotConfig(rank=224, readout_mode="dual_tied", logit_mode="raw_mean", dial_emb_std=0.0),
            32,
        ),
        (
            "ZS_r384_joint_shared",
            ZeroShotConfig(rank=384, readout_mode="joint_shared_tied", logit_mode="raw_mean", dial_emb_std=0.0),
            32,
        ),
    ]

    for name, zc, sp_dim in configs:
        t0 = time.time()
        cons_z = build_zero_shot_consensus(
            donor_keys_xl,
            data_xl,
            t_ids_list,
            n_layers=8,
            r_fit=384,
            rank=zc.rank,
            device=device,
            logit_mode=zc.logit_mode,
            readout_mode=zc.readout_mode,
        )
        m_z, lay_z, info_z = compile_loop30_zero_shot(
            cfg1, cons_z, t_ids_list, zc, device=device, induction_scratchpad_dim=sp_dim
        )
        dt = time.time() - t0
        h_last_eval = cons_z["H_cons"][-1] if lay_z.readout_mode == "dual_tied" else cons_z["H_readout_shared"]
        r_z = evaluate_step0_model(
            m_z, eval_bundle, layout=lay_z, h_cons_last=h_last_eval, val_mask=cons_z["val_mask"],
            run_generation=True, max_lua_pairs=60,
        )
        r_z["ceiling_ppl"] = cons_z["ceiling_ppl"] if lay_z.readout_mode == "dual_tied" else cons_z["ceiling_shared_ppl"]
        r_z["compile_info"] = info_z
        results["arms"][name] = r_z
        _print_row(f"{name} (c={r_z['ceiling_ppl']:.0f})", r_z, dt)

    # 5. Loop30 Stage-2 Two-Pass Gated (`2 in + 4 core x 2 + 2 out`, 12 effective layers!)
    t0 = time.time()
    cfg2 = Loop30ModelConfig(mode="two_pass_gated")
    zc2 = ZeroShotConfig(rank=192, readout_mode="dual_tied", logit_mode="raw_mean", dial_emb_std=0.0)
    cons_12 = build_zero_shot_consensus(
        donor_keys_xl, data_xl, t_ids_list, n_layers=12, r_fit=384, rank=zc2.rank, device=device,
        logit_mode=zc2.logit_mode, readout_mode=zc2.readout_mode,
    )
    m_2p, lay_2p, info_2p = compile_loop30_twopass_zero_shot(cfg2, cons_12, t_ids_list, zc2, device=device)
    dt = time.time() - t0
    r_2p = evaluate_step0_model(
        m_2p, eval_bundle, layout=lay_2p, h_cons_last=cons_12["H_cons"][-1], val_mask=cons_12["val_mask"],
        run_generation=True, max_lua_pairs=60,
    )
    r_2p["ceiling_ppl"] = cons_12["ceiling_ppl"]
    r_2p["compile_info"] = info_2p
    results["arms"]["ZS_loop30_2pass_r192"] = r_2p
    _print_row(f"ZS_loop30_2pass_r192 (c={r_2p['ceiling_ppl']:.0f})", r_2p, dt)

    # 6. Exact-8K-Vocab Local Hula-1B Donor (`Mantis-Raptor` 1B) head-to-head!
    if (RAPTOR_1B_RUN / "ckpt_final.pt").exists():
        print("\nCapturing local exact-8K-vocab Mantis-Raptor 1B donor on CPU...")
        t0 = time.time()
        fit_mask_b = np.concatenate([np.full(len(t_ids_list[i]), i not in val_idx_set, dtype=bool) for i in range(len(t_ids_list))])
        sink_free_b = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
        raptor_bundle = capture_local_hula_donor(
            RAPTOR_1B_RUN, t_ids_list, fit_mask_b & sink_free_b, fit_mask_b, n_grid=8, r_fit=384, device=device
        )
        data_h1b = {"mantis_raptor_1b": raptor_bundle}
        zc_h = ZeroShotConfig(rank=192, readout_mode="dual_tied", logit_mode="raw_mean", dial_emb_std=0.0)
        cons_h = build_zero_shot_consensus(
            ["mantis_raptor_1b"], data_h1b, t_ids_list, n_layers=8, r_fit=384, rank=zc_h.rank, device=device,
            logit_mode=zc_h.logit_mode, readout_mode=zc_h.readout_mode,
        )
        m_h, lay_h, info_h = compile_loop30_zero_shot(cfg1, cons_h, t_ids_list, zc_h, device=device)
        dt = time.time() - t0
        r_h = evaluate_step0_model(
            m_h, eval_bundle, layout=lay_h, h_cons_last=cons_h["H_cons"][-1], val_mask=cons_h["val_mask"],
            run_generation=True, max_lua_pairs=60,
        )
        r_h["ceiling_ppl"] = cons_h["ceiling_ppl"]
        r_h["compile_info"] = info_h
        results["arms"]["ZS_hula1b_raptor_r192"] = r_h
        _print_row(f"ZS_hula1b_raptor (c={r_h['ceiling_ppl']:.0f})", r_h, dt)

        # Also try 4-donor hybrid: Cross-Lab (3B-4B) + Hula-1B Exact-Vocab!
        t0 = time.time()
        data_hyb = {**data_xl, **data_h1b}
        cons_hyb = build_zero_shot_consensus(
            sorted(data_hyb.keys()), data_hyb, t_ids_list, n_layers=8, r_fit=384, rank=zc_h.rank, device=device,
            logit_mode=zc_h.logit_mode, readout_mode=zc_h.readout_mode,
        )
        m_hyb, lay_hyb, info_hyb = compile_loop30_zero_shot(cfg1, cons_hyb, t_ids_list, zc_h, device=device)
        dt = time.time() - t0
        r_hyb = evaluate_step0_model(
            m_hyb, eval_bundle, layout=lay_hyb, h_cons_last=cons_hyb["H_cons"][-1], val_mask=cons_hyb["val_mask"],
            run_generation=True, max_lua_pairs=60,
        )
        r_hyb["ceiling_ppl"] = cons_hyb["ceiling_ppl"]
        r_hyb["compile_info"] = info_hyb
        results["arms"]["ZS_hybrid4_r192"] = r_hyb
        _print_row(f"ZS_hybrid4_r192 (c={r_hyb['ceiling_ppl']:.0f})", r_hyb, dt)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Phase-0 CPU results to {OUT_JSON}")

    # Print sample generation gallery from top arms
    print("\n=== STEP-0 RAW GENERATION GALLERY (GREEDY, 0 TRAINING STEPS) ===")
    for arm_name in ("G_v3_baseline_r96", "ZS_r192_raw_fullff", "ZS_r240_raw_fullff", "ZS_hula1b_raptor_r192", "ZS_hybrid4_r192"):
        if arm_name in results["arms"] and "generation_gallery" in results["arms"][arm_name]:
            print(f"\n--- {arm_name} ---")
            for k, v in results["arms"][arm_name]["generation_gallery"].items():
                print(f"  [{k}]: {v!r}")


if __name__ == "__main__":
    main()
