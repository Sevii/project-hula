"""Local CPU verification of the Loop30 Stage-0 tied-embedding compiler on real Hula donors.

Captures 3 local 1B-trained Hula donors (Mantis-Prime, Mantis-Hive, Mantis-Raptor),
compiles strictly tied Loop30 Stage-1 checkpoints (`29,368,832` exact params), and
verifies:
  1. Massive Step-0 BPB / PPL drop on held-out anchor passages AND independent
     `quick_mid_2048_v1.json` prefixes (`loss/prose`, `loss/code`, `loss/synth`).
  2. `dual_tied` vs `shared_tied` vs `emb_only` vs `shuffled` vs `scratch`.
  3. Exact FP32/BF16 Step-0 parity.
  4. Clean finite gradients & ballast-rail preservation under `RailSafeNorMuonAdamW`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from models.loop30.config import Loop30ModelConfig
from models.loop30.model import Loop30Transformer
from shared.spectral_graft.diagnostics import measure_spine_diagnostics
from shared.spectral_graft.hula_anchors import get_hula_anchors
from shared.spectral_graft.rail_safe_muon import (
    RailSafeNorMuonAdamW,
    build_loop30_rail_safe_param_groups,
)
from shared.spectral_graft.stage0_loop30 import (
    build_fitwide_consensus,
    capture_local_hula_donor,
    compile_loop30_emb_only,
    compile_loop30_stage0,
    evaluate_step0_passages,
    shuffle_consensus_targets,
)

TOKENIZER_PATH = Path("data/lua_sft/tokenizer.json")
LOCAL_DONORS = [
    ("mantis_prime", Path("runs/mantis_prime/mantis_prime_continue_1b_v1")),
    ("mantis_hive", Path("runs/mantis_hive/mantis_hive_continue_1b_h100_v1")),
    ("mantis_raptor", Path("runs/mantis_raptor/mantis_raptor_continue_1b_l40s_v1")),
]


def load_quick_mid_eval(tok: Tokenizer, max_per_group: int = 8, max_tokens: int = 96):
    path = Path("data/eval/quick_mid_2048_v1.json")
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text())
    groups: dict[str, list[list[int]]] = {}
    wanted = ("loss/prose", "loss/code", "loss/synth")
    for item in raw["items"]:
        g = item["group"]
        if g not in wanted:
            continue
        bucket = groups.setdefault(g, [])
        if len(bucket) >= max_per_group:
            continue
        ids = [int(i) for i in item["ids"][:max_tokens]]
        if len(ids) >= 16:
            bucket.append(ids)
    return groups


def score_groups(model: Loop30Transformer, groups: dict[str, list[list[int]]], tok: Tokenizer, device: torch.device):
    out = {}
    for name, seqs in groups.items():
        res = evaluate_step0_passages(model, seqs, range(len(seqs)), tok, device)
        out[name] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ranks", type=int, nargs="+", default=[64, 96, 128])
    ap.add_argument("--r-fit", type=int, default=256)
    ap.add_argument("--max-anchor-tokens", type=int, default=128)
    ap.add_argument("--cache-dir", type=Path, default=Path("tmp/loop30_stage0_cpu_cache"))
    args = ap.parse_args()

    torch.set_num_threads(4)
    device = torch.device("cpu")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))

    tagged = get_hula_anchors()
    anchor_texts = [txt for _, txt in tagged]
    t_ids_list = [tok.encode(txt, add_special_tokens=False).ids[: args.max_anchor_tokens] for txt in anchor_texts]
    n_tok = sum(len(x) for x in t_ids_list)
    val_idx = set(range(5, len(t_ids_list), 7))
    fit_mask = np.concatenate(
        [np.full(len(t_ids_list[i]), i not in val_idx, dtype=bool) for i in range(len(t_ids_list))]
    )
    sink_free = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
    fit_sf = fit_mask & sink_free
    print(
        f"Anchors: {len(t_ids_list)} passages ({len(val_idx)} held-out val), {n_tok} Hula tokens "
        f"(fit_sf={int(fit_sf.sum())})",
        flush=True,
    )

    cfg = Loop30ModelConfig(mode="one_pass", max_seq_len=2048, intra_doc_mask=True)
    n_layers = cfg.n_distinct_blocks

    # Capture or load cached local donors.
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    donor_data = {}
    for key, run_dir in LOCAL_DONORS:
        cpath = args.cache_dir / f"{key}_g{n_layers}_r{args.r_fit}_t{args.max_anchor_tokens}.npz"
        t0 = time.perf_counter()
        if cpath.exists():
            with np.load(cpath) as z:
                donor_data[key] = {
                    "Z_pca": [z[f"Z_{s}"].astype(np.float32) for s in range(n_layers + 1)],
                    "emb_pca": z["emb_pca"].astype(np.float32),
                    "H_last_svd_u": z["H_last_svd_u"].astype(np.float32),
                    "head_last_svd": z["head_last_svd"].astype(np.float32),
                }
            print(f"Loaded cached {key} in {time.perf_counter() - t0:.2f}s", flush=True)
        else:
            b = capture_local_hula_donor(run_dir, t_ids_list, fit_sf, fit_mask, n_layers, args.r_fit, device)
            donor_data[key] = b
            save_d = {
                "emb_pca": b["emb_pca"].astype(np.float16),
                "H_last_svd_u": b["H_last_svd_u"].astype(np.float16),
                "head_last_svd": b["head_last_svd"].astype(np.float16),
            }
            for s in range(n_layers + 1):
                save_d[f"Z_{s}"] = b["Z_pca"][s].astype(np.float16)
            np.savez(cpath, **save_d)
            print(f"Captured & cached {key} in {time.perf_counter() - t0:.1f}s", flush=True)

    donor_keys = [k for k, _ in LOCAL_DONORS]
    val_list = sorted(val_idx)
    eval_groups = load_quick_mid_eval(tok)

    # Scratch reference
    torch.manual_seed(1729)
    scratch = Loop30Transformer(cfg).eval()
    sc_val = evaluate_step0_passages(scratch, t_ids_list, val_list, tok, device)
    sc_qm = score_groups(scratch, eval_groups, tok, device)
    print(f"\n[Scratch] anchor_val={sc_val} | quick_mid={ {k: v['bpb'] for k, v in sc_qm.items()} }", flush=True)

    for rank in args.ranks:
        t0 = time.perf_counter()
        cons = build_fitwide_consensus(donor_keys, donor_data, t_ids_list, n_layers, args.r_fit, rank, device)
        print(
            f"\n=== Rank={rank} (r_fit={cons['r_fit_used']}, SharedVar={cons['shared_var_pct']}%, "
            f"ceil_dual PPL={cons['ceiling_ppl']}, ceil_shared PPL={cons['ceiling_shared_ppl']}) ===",
            flush=True,
        )

        # Emb-Only baseline
        emb_m = compile_loop30_emb_only(cfg, cons, rank=rank, seed=1729)
        eo_val = evaluate_step0_passages(emb_m, t_ids_list, val_list, tok, device)
        print(f"  [Emb-Only R={rank}] anchor_val={eo_val}", flush=True)

        for mode in ("dual_tied", "shared_tied"):
            t1 = time.perf_counter()
            model, layout, lms = compile_loop30_stage0(
                cfg, cons, t_ids_list, rank=rank, device=device, readout_mode=mode, seed=1729
            )
            dt = time.perf_counter() - t1
            val_fp32 = evaluate_step0_passages(model, t_ids_list, val_list, tok, device)
            # BF16 parity check
            model_bf16 = model.to(torch.bfloat16)
            val_bf16 = evaluate_step0_passages(model_bf16, t_ids_list, val_list, tok, device)
            model.float()
            qm_res = score_groups(model, eval_groups, tok, device)
            diag = measure_spine_diagnostics(
                model, layout, t_ids_list, val_list, cons["H_cons"][-1], cons["val_mask"], device
            )
            val_cos_str = " -> ".join(f"L{m['layer']}:{m['val_cos']:.3f}" for m in lms)
            print(
                f"  [Stage-0 {mode:11s} R={rank:3d}] compile={dt:.1f}s | "
                f"val_fp32 BPB={val_fp32['bpb']:.4f} (PPL={val_fp32['ppl']:.1f}) | "
                f"val_bf16 BPB={val_bf16['bpb']:.4f} | "
                f"quick_mid BPB={ {k: v['bpb'] for k, v in qm_res.items()} } | diag={diag}",
                flush=True,
            )
            print(f"      layer val_cos: {val_cos_str}", flush=True)

            # Check shuffled-target compiled control & 2-step RailSafeNorMuon sanity on rank 96 dual_tied
            if rank == 96 and mode == "dual_tied":
                cons_sh = shuffle_consensus_targets(cons, t_ids_list, tok, seed=1729 + 901)
                sh_m, _, _ = compile_loop30_stage0(
                    cfg, cons_sh, t_ids_list, rank=rank, device=device, readout_mode=mode, seed=1729
                )
                sh_val = evaluate_step0_passages(sh_m, t_ids_list, val_list, tok, device)
                sh_qm = score_groups(sh_m, eval_groups, tok, device)
                print(
                    f"  [Shuffled {mode:10s} R={rank:3d}] val BPB={sh_val['bpb']:.4f} (PPL={sh_val['ppl']:.1f}) | "
                    f"quick_mid BPB={ {k: v['bpb'] for k, v in sh_qm.items()} }",
                    flush=True,
                )

                # Verify 2 optimizer steps with RailSafeNorMuonAdamW preserve ballast rail exactly.
                model.train()
                groups = build_loop30_rail_safe_param_groups(
                    model,
                    rail_start=layout.rail_start,
                    d_star=layout.d_star,
                    spine_end=layout.readout_slice.stop,
                )
                opt = RailSafeNorMuonAdamW(
                    groups,
                    muon_lr=0.003,
                    adam_lr=3e-4,
                    freeze_ballast_rail=True,
                    spine_warmup_steps=10,
                )
                b_ids = torch.tensor([t_ids_list[0][:64], t_ids_list[1][:64]], dtype=torch.long)
                rail_before = model.tok_emb.weight[:, layout.d_star].detach().clone()
                wo_rail_before = [b.wo.weight[layout.d_star].detach().clone() for b in model.all_blocks()]
                losses = []
                for step in range(2):
                    opt.zero_grad(set_to_none=True)
                    _, loss, _ = model(b_ids[:, :-1], targets=b_ids[:, 1:], intra_doc_mask=True, use_flex_mask=False)
                    assert loss is not None and math.isfinite(float(loss.item()))
                    loss.backward()
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                    assert math.isfinite(grad_norm)
                    opt.step()
                    losses.append(round(float(loss.item()), 4))
                rail_diff = float((model.tok_emb.weight[:, layout.d_star] - rail_before).abs().max().item())
                wo_diff = max(
                    float((b.wo.weight[layout.d_star] - prev).abs().max().item())
                    for b, prev in zip(model.all_blocks(), wo_rail_before, strict=True)
                )
                print(
                    f"  [RailSafeNorMuon 2-step check] losses={losses} | "
                    f"emb_rail_max_diff={rail_diff:.2e} | wo_rail_max_diff={wo_diff:.2e}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
