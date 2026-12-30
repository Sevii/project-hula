"""Loop30 Stage-1 100M Stage-0 Spectral Graft screen worker.

Runs a tightly paired 100M-position H100 screen comparing:
  - S_adamw  : Scratch + AdamW
  - E_adamw  : 100%-mapped Consensus Emb-Only + AdamW
  - G_adamw  : Full Tied Stage-0 (`dual_tied`) + AdamW
  - S_rsmuon : Scratch + NorMuon (fair optimizer baseline, no rails)
  - G_rsmuon : Full Tied Stage-0 (`dual_tied`) + RailSafeNorMuonAdamW
  - Gs_rsmuon: Shuffled-Target Stage-0 (`dual_tied`) + RailSafeNorMuonAdamW

Uses the exact pinned `kestrel_v3` 100M data stream, domain pools, 135-doc BPB cohort,
reserved 137-doc cohort, and 600 Lua execution pairs, while logging Prose+Code BPB
separately from PrOntoQA, `SpineCos` retention curves, and final Dual-Organ Knockout.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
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
from models.loop30.config import LOOP30_STAGE1_EXACT_PARAMS, Loop30ModelConfig
from models.loop30.model import Loop30Transformer
from shared.data import DomainShardStream, resolve_domain_dir
from shared.evaluation.lua_exec import check_lua_exec
from shared.evaluation.manifest import digest, fingerprint
from shared.optim import (
    ModelEMA,
    evaluate_val_losses,
    weighted_cross_entropy_sum_and_z_loss,
    wsd_lr_at_tokens,
)
from shared.spectral_graft import prontoqa, recipient_eval
from shared.spectral_graft.cohorts import (
    DOMAINS,
    bits_per_byte,
    build_cohorts,
    documents,
    pack,
    scored_bytes,
)
from shared.spectral_graft.diagnostics import dual_organ_knockout, measure_spine_diagnostics
from shared.spectral_graft.hula_anchors import anchor_suite_sha256, get_hula_anchors
from shared.spectral_graft.pilot import inventory, tensor_hash
from shared.spectral_graft.rail_safe_muon import (
    RailSafeNorMuonAdamW,
    build_loop30_rail_safe_param_groups,
)
from shared.spectral_graft.rules import paired_effect
from shared.spectral_graft.stage0_loop30 import (
    ReadoutMode,
    Stage0Layout,
    build_fitwide_consensus,
    compile_loop30_emb_only,
    compile_loop30_stage0,
    evaluate_step0_passages,
    make_layout,
    shuffle_consensus_targets,
)

TOKENIZER_PATH = Path("data/lua_sft/tokenizer.json")
DEFAULT_ARMS = ("S_adamw", "E_adamw", "G_adamw", "S_rsmuon", "G_rsmuon", "Gs_rsmuon")
V2_ARMS = (
    "S_rsmuon",
    "E384_rsmuon",
    "G_v2_rsmuon",
    "G_v2_wide_rsmuon",
    "Gs_v2_wide_rsmuon",
)
V2_300M_ARMS = (
    "S_rsmuon",
    "E384_rsmuon",
    "G_v2_wide_rsmuon",
)
ALL_ARMS = (
    *DEFAULT_ARMS,
    "Gs_adamw",
    "E_rsmuon",
    "E384_rsmuon",
    "G_v2_rsmuon",
    "Gs_v2_rsmuon",
    "G_v2_wide_rsmuon",
    "Gs_v2_wide_rsmuon",
)
RAIL_FAMILIES = frozenset(
    {"stage0", "shuffled", "stage0_v2", "shuffled_v2", "stage0_v2_wide", "shuffled_v2_wide"}
)
MILESTONE_TOKENS = (
    3_000_000,
    10_000_000,
    20_000_000,
    30_000_000,
    50_000_000,
    65_000_000,
    70_000_000,
    75_000_000,
    80_000_000,
    90_000_000,
)
SPINE_DIAG_TOKENS = {0, 3_000_000, 20_000_000, 50_000_000, 80_000_000}


def _milestones_for_budget(budget_m: int) -> tuple[tuple[int, ...], set[int]]:
    """Return evaluation token milestones & spine-diagnostic milestones covering `budget_m`."""
    if budget_m <= 100:
        return MILESTONE_TOKENS, set(SPINE_DIAG_TOKENS)
    if budget_m == 300:
        ms = (
            9_000_000,
            20_000_000,
            30_000_000,
            50_000_000,
            75_000_000,
            100_000_000,
            125_000_000,
            150_000_000,
            175_000_000,
            200_000_000,
            215_000_000,
            230_000_000,
            240_000_000,
            255_000_000,
            270_000_000,
            285_000_000,
        )
        sp = {0, 9_000_000, 50_000_000, 100_000_000, 150_000_000, 200_000_000, 240_000_000}
        return ms, sp
    total = budget_m * 1_000_000
    fracs = (0.03, 0.10, 0.20, 0.30, 0.50, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
    ms = tuple(int(round(total * f)) for f in fracs)
    sp = {0, ms[0], ms[2], ms[4], ms[6], ms[8]}
    return ms, sp


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def v3_data_cfg(data_dir: Path, budget_m: int = 100, seed: int = 1729, micro_batch_size: int = 8) -> Kestrel25TrainConfig:
    """Reuse the exact pinned v3 data/schedule plan without Kestrel depth scheduling."""
    cfg = Kestrel25TrainConfig(seed=seed)
    cfg.apply_data_mix("v3_1b")
    cfg.apply_pilot_scale(budget_m / 1000.0)
    cfg.micro_batch_size = micro_batch_size
    cfg.data_dir = str(data_dir)
    return cfg


def loop30_model_cfg() -> Loop30ModelConfig:
    return Loop30ModelConfig(
        mode="one_pass",
        max_seq_len=2048,
        intra_doc_mask=True,
        eos_id=1,
    )


def build_eval_cohorts(cfg: Kestrel25TrainConfig, tok: Tokenizer) -> tuple[dict[str, Any], list[Any]]:
    """Build the exact pinned 135-doc BPB cohort, per-domain masks, and 137-doc reserved cohort."""
    # Always derive cohorts from the 100M reference plan so shorter budgets share identical eval docs.
    ref_cfg = v3_data_cfg(Path(cfg.data_dir), budget_m=100, seed=1729, micro_batch_size=4)
    packed, info = build_cohorts(ref_cfg, tok)
    x, mask = packed["val"]
    cohorts: dict[str, Any] = {
        "all": {"tokens": x, "mask": mask, "bytes": info["bytes"]},
        "hash": fingerprint([tensor_hash(x), tensor_hash(mask), info["bytes"]]),
    }
    start = 0
    ix = mask.nonzero()
    for d in DOMAINS:
        count = info["counts"][d]["val"]
        selected = ix[start : start + count]
        m = torch.zeros_like(mask)
        m[selected[:, 0], selected[:, 1]] = True
        cohorts[d] = {"tokens": x, "mask": m, "bytes": info["counts"][d]["bytes"]}
        start += count

    # Reserved disjoint held-out documents matching scripts/kestrel_bc.py exactly.
    blocked = {r[-1] for rows in info["roster"].values() for r in rows}
    special = set(tok.get_added_tokens_decoder())
    reserved, roster = [], []
    total = 0
    for d in DOMAINS:
        folder = resolve_domain_dir(Path(ref_cfg.data_dir), d, ref_cfg.seq_len, prefer_binpack=True)
        path = folder / "val"
        if (path / "paired_manifest.json").exists():
            path /= read_json(path / "paired_manifest.json").get("twin_a", "twin_a")
        stream = DomainShardStream(path, ref_cfg.seq_len)
        used = {r[1] for r in info["roster"]["val"] if r[0] == d}
        if stream.pack_mode != "binpack":
            used.update(j + offset for j in list(used) for offset in (-1, 1))
        n = 0
        blocks = (b for b in reversed(range(stream.num_blocks)) if b not in used)
        for loc, seq in documents(stream, blocks):
            if len(seq) >= ref_cfg.seq_len or special.intersection(seq):
                continue
            checksum = fingerprint(seq)
            size = scored_bytes(tok, seq)
            if not size or checksum in blocked:
                continue
            blocked.add(checksum)
            roster.append([d, *loc, checksum])
            reserved.append((seq, len(seq) - 1))
            total += size
            n += len(seq) - 1
            if n >= 8192:
                break
    rx, rmask = pack(reserved, ref_cfg.seq_len)
    cohorts["reserved"] = {"tokens": rx, "mask": rmask, "bytes": total}
    return cohorts, roster


def load_donor_bundles(
    bundles_dir: Path, n_layers: int
) -> tuple[list[str], dict[str, dict[str, Any]], list[list[int]] | None]:
    manifest_path = bundles_dir / "donors_manifest.json"
    t_ids_saved: list[list[int]] | None = None
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        entries = manifest["donors"]
        if "anchor_suite_sha256" in manifest and manifest["anchor_suite_sha256"] != anchor_suite_sha256():
            raise ValueError("Donor bundle anchor_suite_sha256 differs from local hula_anchors.py")
        if "t_ids_list" in manifest:
            t_ids_saved = [[int(i) for i in seq] for seq in manifest["t_ids_list"]]
    else:
        entries = [{"key": p.stem, "file": p.name} for p in sorted(bundles_dir.glob("*.npz"))]
    if not entries:
        raise FileNotFoundError(f"No donor .npz bundles found in {bundles_dir}")
    donor_keys: list[str] = []
    data: dict[str, dict[str, Any]] = {}
    for ent in entries:
        key = ent["key"]
        p = bundles_dir / ent["file"]
        with np.load(p, allow_pickle=False) as z:
            data[key] = {
                "Z_pca": [z[f"Z_{s}"].astype(np.float32) for s in range(n_layers + 1)],
                "emb_pca": z["emb_pca"].astype(np.float32),
                "H_last_svd_u": z["H_last_svd_u"].astype(np.float32),
                "head_last_svd": z["head_last_svd"].astype(np.float32),
            }
        donor_keys.append(key)
    return donor_keys, data, t_ids_saved


@torch.no_grad()
def prepare_arms(
    root: Path,
    bundles_dir: Path,
    data_dir: Path,
    *,
    rank: int = 96,
    r_fit: int = 384,
    readout_mode: ReadoutMode = "dual_tied",
    seed: int = 1729,
    budget_m: int = 100,
    arms: Sequence[str] = DEFAULT_ARMS,
    max_anchor_tokens: int = 192,
    cpu_check: bool = False,
) -> dict[str, Any]:
    """Compile all Stage-0, Emb-Only, Shuffled, and Scratch initializations and verify Step-0 BPB."""
    device = torch.device("cpu" if cpu_check or not torch.cuda.is_available() else "cuda")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    cfg_data = v3_data_cfg(data_dir, budget_m=budget_m, seed=seed)
    manifest_sha = verify_manifest(cfg_data)
    budget_plan(cfg_data)  # verify pool capacities for target budget before GPU work
    cohorts, reserved_roster = build_eval_cohorts(cfg_data, tok)

    mcfg = loop30_model_cfg()
    n_layers = mcfg.n_distinct_blocks
    donor_keys, donor_data, t_ids_saved = load_donor_bundles(bundles_dir, n_layers)
    if t_ids_saved is not None:
        t_ids_list = t_ids_saved
    else:
        tagged = get_hula_anchors()
        t_ids_list = [tok.encode(txt, add_special_tokens=False).ids[:max_anchor_tokens] for _, txt in tagged]
    expected_n_tok = int(donor_data[donor_keys[0]]["Z_pca"][0].shape[0])
    if sum(len(x) for x in t_ids_list) != expected_n_tok:
        raise ValueError(
            f"Anchor token count mismatch: {sum(len(x) for x in t_ids_list)} != bundle {expected_n_tok}"
        )

    t0 = time.perf_counter()
    cons = build_fitwide_consensus(donor_keys, donor_data, t_ids_list, n_layers, r_fit, rank, device)

    arm_family = {
        "S_adamw": "scratch",
        "S_rsmuon": "scratch",
        "E_adamw": "emb_only",
        "E_rsmuon": "emb_only",
        "E384_rsmuon": "emb_only_wide",
        "G_adamw": "stage0",
        "G_rsmuon": "stage0",
        "Gs_adamw": "shuffled",
        "Gs_rsmuon": "shuffled",
        "G_v2_rsmuon": "stage0_v2",
        "Gs_v2_rsmuon": "shuffled_v2",
        "G_v2_wide_rsmuon": "stage0_v2_wide",
        "Gs_v2_wide_rsmuon": "shuffled_v2_wide",
    }
    needed_families = {arm_family[a] for a in arms}
    need_shuf = bool(needed_families & {"shuffled", "shuffled_v2", "shuffled_v2_wide"})
    need_wide = bool(needed_families & {"emb_only_wide", "stage0_v2_wide", "shuffled_v2_wide"})
    cons_sh = shuffle_consensus_targets(cons, t_ids_list, tok, seed=seed + 901) if need_shuf else None
    wide_rank = min(int(cons["r_fit_used"]), mcfg.d_model - 2)
    cons_wide = (
        build_fitwide_consensus(donor_keys, donor_data, t_ids_list, n_layers, r_fit, wide_rank, device)
        if need_wide
        else None
    )

    init_dir = root / "init"
    init_dir.mkdir(parents=True, exist_ok=True)
    torch.save(cohorts, init_dir / "cohorts.pt")
    torch.save(
        {
            "H_cons_last": cons["H_cons"][-1],
            "val_mask": cons["val_mask"],
            "val_idx": sorted(cons["val_idx"]),
            "t_ids_list": t_ids_list,
        },
        init_dir / "spine_probe.pt",
    )

    v1_layout = make_layout(mcfg.d_model, rank, readout_mode)
    v2_kwargs = dict(
        b0=5.0,
        univ_scale_end=4.0,
        dial_emb_std=0.05,
        out_emb_std=None,
        bias_emb_std=None,
        equalize_final_norm=True,
        free_out_std=0.005,
    )

    # Compile only the unique initial weight families requested by `arms`.
    families: dict[str, Loop30Transformer] = {}
    family_layouts: dict[str, Stage0Layout] = {}
    layer_metrics_by_family: dict[str, list[dict[str, Any]]] = {}

    if "scratch" in needed_families:
        torch.manual_seed(seed)
        m_scratch = Loop30Transformer(mcfg).to(device).float()
        assert m_scratch.count_parameters() == LOOP30_STAGE1_EXACT_PARAMS
        families["scratch"] = m_scratch
        family_layouts["scratch"] = v1_layout

    if "emb_only" in needed_families:
        families["emb_only"] = compile_loop30_emb_only(mcfg, cons, rank=rank, seed=seed).to(device)
        family_layouts["emb_only"] = v1_layout

    if "emb_only_wide" in needed_families:
        assert cons_wide is not None
        families["emb_only_wide"] = compile_loop30_emb_only(mcfg, cons_wide, rank=wide_rank, seed=seed).to(device)
        family_layouts["emb_only_wide"] = v1_layout

    if "stage0" in needed_families:
        m_g, lay_g, lms_g = compile_loop30_stage0(
            mcfg, cons, t_ids_list, rank=rank, device=device, readout_mode=readout_mode, seed=seed
        )
        families["stage0"] = m_g
        family_layouts["stage0"] = lay_g
        layer_metrics_by_family["stage0"] = lms_g

    if "shuffled" in needed_families:
        assert cons_sh is not None
        m_s, lay_s, lms_s = compile_loop30_stage0(
            mcfg, cons_sh, t_ids_list, rank=rank, device=device, readout_mode=readout_mode, seed=seed
        )
        families["shuffled"] = m_s
        family_layouts["shuffled"] = lay_s
        layer_metrics_by_family["shuffled"] = lms_s

    if "stage0_v2" in needed_families:
        m_g2, lay_g2, lms_g2 = compile_loop30_stage0(
            mcfg, cons, t_ids_list, rank=rank, device=device, readout_mode=readout_mode, seed=seed, **v2_kwargs
        )
        families["stage0_v2"] = m_g2
        family_layouts["stage0_v2"] = lay_g2
        layer_metrics_by_family["stage0_v2"] = lms_g2

    if "shuffled_v2" in needed_families:
        assert cons_sh is not None
        m_s2, lay_s2, lms_s2 = compile_loop30_stage0(
            mcfg, cons_sh, t_ids_list, rank=rank, device=device, readout_mode=readout_mode, seed=seed, **v2_kwargs
        )
        families["shuffled_v2"] = m_s2
        family_layouts["shuffled_v2"] = lay_s2
        layer_metrics_by_family["shuffled_v2"] = lms_s2

    if "stage0_v2_wide" in needed_families:
        assert cons_wide is not None
        m_gw, lay_gw, lms_gw = compile_loop30_stage0(
            mcfg,
            cons,
            t_ids_list,
            rank=rank,
            device=device,
            readout_mode=readout_mode,
            seed=seed,
            wide_tok_emb_u=cons_wide["tok_emb_u"],
            **v2_kwargs,
        )
        families["stage0_v2_wide"] = m_gw
        family_layouts["stage0_v2_wide"] = lay_gw
        layer_metrics_by_family["stage0_v2_wide"] = lms_gw

    if "shuffled_v2_wide" in needed_families:
        assert cons_sh is not None and cons_wide is not None
        # Permute wide consensus embeddings with the EXACT same length-matched vocab permutation `v_perm`.
        wide_shuf_u = cons_wide["tok_emb_u"][cons_sh["v_perm"]].copy()
        m_sw, lay_sw, lms_sw = compile_loop30_stage0(
            mcfg,
            cons_sh,
            t_ids_list,
            rank=rank,
            device=device,
            readout_mode=readout_mode,
            seed=seed,
            wide_tok_emb_u=wide_shuf_u,
            **v2_kwargs,
        )
        families["shuffled_v2_wide"] = m_sw
        family_layouts["shuffled_v2_wide"] = lay_sw
        layer_metrics_by_family["shuffled_v2_wide"] = lms_sw

    compile_s = time.perf_counter() - t0
    primary_layout = next(iter(family_layouts.values()))

    val_list = sorted(cons["val_idx"])
    step0_summary: dict[str, Any] = {}
    family_hashes: dict[str, str] = {}
    for fname, model in families.items():
        sd_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        h = fingerprint(inventory(model))
        family_hashes[fname] = h
        torch.save(sd_cpu, init_dir / f"{fname}.pt")

        anc_val = evaluate_step0_passages(model, t_ids_list, val_list, tok, device)
        bpb_all = bits_per_byte(model, cohorts["all"], batch_size=2)
        bpb_doms = {d: bits_per_byte(model, cohorts[d], batch_size=2) for d in DOMAINS}
        bpb_pc = (
            bpb_doms["prose"] * cohorts["prose"]["bytes"]
            + bpb_doms["lua_starcoder"] * cohorts["lua_starcoder"]["bytes"]
        ) / (cohorts["prose"]["bytes"] + cohorts["lua_starcoder"]["bytes"])
        flay = family_layouts[fname]
        diag = measure_spine_diagnostics(model, flay, t_ids_list, val_list, cons["H_cons"][-1], cons["val_mask"], device)
        step0_summary[fname] = {
            "weights_sha256": h,
            "b0": flay.b0,
            "anchor_val": anc_val,
            "cohort_bpb": round(bpb_all, 5),
            "prose_code_bpb": round(bpb_pc, 5),
            "domain_bpb": {d: round(v, 5) for d, v in bpb_doms.items()},
            "spine_diag": diag,
        }
        print(
            f"[Step-0 {fname:16s}] cohort_bpb={bpb_all:.4f} | prose+lua={bpb_pc:.4f} | "
            f"anchor_ppl={anc_val['ppl']:.1f} | spine_cos={diag['spine_cos']:.4f}",
            flush=True,
        )

    meta = {
        "format": "loop30-stage0-screen-v2" if any("v2" in f for f in needed_families) else "loop30-stage0-screen-v1",
        "seed": seed,
        "budget_m": budget_m,
        "rank": rank,
        "wide_rank": wide_rank if need_wide else None,
        "r_fit": cons["r_fit_used"],
        "readout_mode": readout_mode,
        "layout": primary_layout.to_dict(),
        "family_layouts": {k: v.to_dict() for k, v in family_layouts.items()},
        "donors": donor_keys,
        "shared_var_pct": cons["shared_var_pct"],
        "ceiling_ppl": cons["ceiling_ppl"],
        "ceiling_shared_ppl": cons["ceiling_shared_ppl"],
        "anchor_suite_sha256": anchor_suite_sha256(),
        "manifest_sha256": manifest_sha,
        "cohort_hash": cohorts["hash"],
        "reserved_sha256": fingerprint(reserved_roster),
        "bytes": {d: cohorts[d]["bytes"] for d in DOMAINS},
        "total_bytes": cohorts["all"]["bytes"],
        "compile_seconds": round(compile_s, 2),
        "layer_metrics_by_family": layer_metrics_by_family,
        "layer_metrics_stage0": layer_metrics_by_family.get("stage0", layer_metrics_by_family.get("stage0_v2_wide", [])),
        "layer_metrics_shuffled": layer_metrics_by_family.get("shuffled", layer_metrics_by_family.get("shuffled_v2_wide", [])),
        "step0": step0_summary,
        "arms": {
            a: {
                "family": arm_family[a],
                "weights_sha256": family_hashes[arm_family[a]],
                "b0": family_layouts[arm_family[a]].b0,
            }
            for a in arms
        },
        "cpu_check": cpu_check,
        "param_count": LOOP30_STAGE1_EXACT_PARAMS,
    }
    write_json(init_dir / "manifest.json", meta)
    return meta


def _eval_cohort_domains(model: Loop30Transformer, cohorts: dict[str, Any], *, want_docs: bool = False) -> dict[str, Any]:
    docs = {d: [] for d in DOMAINS}
    scores = {
        d: bits_per_byte(model, cohorts[d], batch_size=2, document_bits=docs[d] if want_docs else None)
        for d in DOMAINS
    }
    tot_bytes = cohorts["all"]["bytes"]
    overall = sum(scores[d] * cohorts[d]["bytes"] for d in DOMAINS) / tot_bytes
    pc_bytes = cohorts["prose"]["bytes"] + cohorts["lua_starcoder"]["bytes"]
    prose_code = (
        scores["prose"] * cohorts["prose"]["bytes"] + scores["lua_starcoder"] * cohorts["lua_starcoder"]["bytes"]
    ) / pc_bytes
    out: dict[str, Any] = {
        "bpb": round(overall, 6),
        "prose_code_bpb": round(prose_code, 6),
        "domain_bpb": {d: round(scores[d], 6) for d in DOMAINS},
    }
    if want_docs:
        out["document_bits"] = docs
    return out


@torch.inference_mode()
def score_lua_loop30(model: Loop30Transformer, tok: Tokenizer, lua_path: Path) -> list[dict[str, Any]]:
    """Greedy-decode all 600 pinned Lua execution pairs using Loop30KVCache."""
    pairs = read_json(lua_path)
    result = [{k: p[k] for k in ("pair_id", "hops")} for p in pairs]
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
        for grouped in by_length.values():
            for st in range(0, len(grouped), 64):
                batch = grouped[st : st + 64]
                bsz = len(batch)
                plen = len(batch[0][2])
                x = torch.tensor([row[2] for row in batch], dtype=torch.long, device=device)
                cache = model.make_cache(batch_size=bsz, max_seq_len=plen + 16, dtype=dtype, device=device)
                gen_cols: list[torch.Tensor] = []
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits, _, _ = model(x, cache=cache)
                    assert logits is not None
                    nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gen_cols.append(nxt)
                    for _ in range(11):
                        logits, _, _ = model(nxt, cache=cache)
                        assert logits is not None
                        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        gen_cols.append(nxt)
                gen_ids = torch.cat(gen_cols, dim=1).tolist()
                for (i, side, _, answer), ids in zip(batch, gen_ids, strict=True):
                    ended = eos in ids
                    text = tok.decode(ids[: ids.index(eos)] if ended else ids, skip_special_tokens=False)
                    result[i][side] = check_lua_exec(answer, text, ended) == "exact_match"
    finally:
        model.train(was_training)
    for r in result:
        r["both"] = r["a"] and r["b"]
    return result


def train_arm(
    root: Path,
    data_dir: Path,
    arm: str,
    *,
    lua_path: Path | None = None,
    peak_adam_lr: float = 3e-4,
    peak_muon_lr: float = 0.003,
    micro_batch_size: int = 8,
    compile_model: bool = True,
    rail_freeze_steps: int | None = None,
) -> dict[str, Any]:
    """Train one Loop30 Stage-1 arm on the exact pinned v3 100M stream."""
    meta = read_json(root / "init/manifest.json")
    if meta.get("cpu_check"):
        raise ValueError("Cannot train from a cpu_check manifest")
    if arm not in meta["arms"]:
        raise ValueError(f"Arm {arm!r} not in manifest {list(meta['arms'])}")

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
    budget_plan(cfg_data)  # verify pool capacities

    mcfg = loop30_model_cfg()
    raw_model = Loop30Transformer(mcfg).to(device).float()
    family = meta["arms"][arm]["family"]
    sd = torch.load(root / "init" / f"{family}.pt", map_location="cpu", weights_only=True)
    raw_model.load_state_dict(sd, strict=True)
    if fingerprint(inventory(raw_model)) != meta["arms"][arm]["weights_sha256"]:
        raise ValueError(f"Initial weight hash mismatch for {arm}")

    arm_b0 = meta["arms"][arm].get("b0")
    layout = make_layout(mcfg.d_model, int(meta["rank"]), meta["readout_mode"], b0=arm_b0)
    cohorts = torch.load(root / "init/cohorts.pt", map_location="cpu", weights_only=True)
    probe = torch.load(root / "init/spine_probe.pt", map_location="cpu", weights_only=False)

    # Exact paired data stream & validation batches.
    train_loader = training_loader(cfg_data, _build_role_weights(cfg_data))
    val_weights, _, val_batches = validation_data(cfg_data, device)

    # Compute exact total updates matching Kestrel v3 100M (1,984 updates, 100,007,936 positions).
    total_updates = len(cfg_data.build_depth_schedule())
    warmup_tokens = cfg_data.warmup_tokens
    stable_end_tokens = cfg_data.stable_end_tokens
    total_tokens = cfg_data.total_tokens

    # Build optimizer.
    use_rsmuon = arm.endswith("_rsmuon")
    has_rails = family in RAIL_FAMILIES
    if use_rsmuon:
        # Warm up spine LR across the exact same 3M warmup window (~92 steps).
        spine_warmup_steps = max(1, warmup_tokens // cfg_data.initial_batch_tokens) if has_rails else 0
        groups = build_loop30_rail_safe_param_groups(
            raw_model,
            rail_start=layout.rail_start if has_rails else None,
            d_star=layout.d_star if has_rails else None,
            spine_end=layout.readout_slice.stop if has_rails else 0,
            muon_weight_decay=0.05,
            adam_weight_decay=0.1,
        )
        opt: Any = RailSafeNorMuonAdamW(
            groups,
            muon_lr=peak_muon_lr,
            adam_lr=peak_adam_lr,
            muon_weight_decay=0.05,
            adam_weight_decay=0.1,
            freeze_ballast_rail=has_rails,
            rail_freeze_steps=rail_freeze_steps if has_rails else None,
            spine_warmup_steps=spine_warmup_steps,
            spine_warmup_mult=0.1,
        )
    else:
        opt = torch.optim.AdamW(
            raw_model.param_groups(weight_decay=0.1),
            lr=peak_adam_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=use_bf16,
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
            f"[{arm:10s}] step={step:4d} pos={seen:10,d} bpb={m['bpb']:.5f} "
            f"prose+lua={m['prose_code_bpb']:.5f} pqa={m['domain_bpb']['prontoqa']:.5f}",
            flush=True,
        )

    # Step 0 milestone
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
        # Data transitions matching Kestrel v3 exactly.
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
        if use_rsmuon:
            opt.set_lrs(adam_lr=adam_lr, muon_lr=muon_lr)
        else:
            for pg in opt.param_groups:
                pg["lr"] = adam_lr * float(pg.get("lr_mult", 1.0))

        t_step = time.perf_counter()
        step_batch = train_loader.next_step_batch(grad_accum_steps=grad_accum, device=device)
        opt.zero_grad(set_to_none=True)
        g_w = max(float(step_batch.global_weight_sum), 1e-6)
        g_v = max(int(step_batch.global_valid_tokens), 1)
        inv_w = 1.0 / g_w
        inv_v = 1.0 / g_v

        raw_model.train()
        step_loss = 0.0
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
            step_loss += float(w_ce_sum.detach().item()) * inv_w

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

    # Final evaluation (raw + EMA, original + reserved + weighted loss w/o PrOntoQA + 588-pair PrOntoQA + knockout + Lua exec).
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    raw_final = _eval_cohort_domains(raw_model, cohorts, want_docs=True)
    reserved_bpb = bits_per_byte(raw_model, cohorts["reserved"], batch_size=2)
    val_raw = evaluate_val_losses(
        raw_model, val_batches, val_weights, use_bf16, device.type, forward_kwargs={"intra_doc_mask": True, "use_flex_mask": False}
    )
    vlosses_raw = recipient_eval.validation_losses(val_raw, val_weights)
    paired_pqa_docs = prontoqa.validation_documents(data_dir, tok)
    pqa_rows = prontoqa.score_documents(raw_model, paired_pqa_docs, batch_size=32)
    pqa_summary = prontoqa.summarize(paired_pqa_docs, pqa_rows)
    knockout_raw = dual_organ_knockout(raw_model, cohorts["all"], layout, batch_size=2)
    spine_final = measure_spine_diagnostics(
        raw_model, layout, probe["t_ids_list"], probe["val_idx"], probe["H_cons_last"], probe["val_mask"], device
    )

    if ema is not None:
        with ema.apply_to(raw_model):
            ema_final = _eval_cohort_domains(raw_model, cohorts, want_docs=False)
            val_ema = evaluate_val_losses(
                raw_model, val_batches, val_weights, use_bf16, device.type, forward_kwargs={"intra_doc_mask": True, "use_flex_mask": False}
            )
            vlosses_ema = recipient_eval.validation_losses(val_ema, val_weights)
    else:
        ema_final = raw_final
        val_ema = val_raw
        vlosses_ema = vlosses_raw

    lua_correct = None
    if lua_path is not None and lua_path.is_file():
        lua_rows = score_lua_loop30(raw_model, tok, lua_path)
        write_json(arm_dir / "lua.json", lua_rows)
        lua_correct = sum(1 for r in lua_rows if r["both"])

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

    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if use_bf16 else 0.0
    metrics = {
        "arm": arm,
        "family": family,
        "optimizer": "RailSafeNorMuonAdamW" if use_rsmuon else "AdamW",
        "positions": tokens_seen,
        "updates": total_updates,
        "cohort_sha256": meta["cohort_hash"],
        "mix_sha256": vlosses_raw["mix_sha256"],
        "raw_bpb": raw_final["bpb"],
        "legacy_overall_bpb": raw_final["bpb"],
        "prose_code_bpb": raw_final["prose_code_bpb"],
        "domain_bpb": raw_final["domain_bpb"],
        "document_bits": raw_final["document_bits"],
        "reserved_bpb": round(reserved_bpb, 6),
        "ema_bpb": ema_final["bpb"],
        "ema_prose_code_bpb": ema_final["prose_code_bpb"],
        "weighted_loss": round(float(vlosses_raw["weighted_loss"]), 6),
        "weighted_loss_without_prontoqa": round(float(vlosses_raw["weighted_loss_without_prontoqa"]), 6),
        "ema_weighted_loss": round(float(vlosses_ema["weighted_loss"]), 6),
        "ema_weighted_loss_without_prontoqa": round(float(vlosses_ema["weighted_loss_without_prontoqa"]), 6),
        "prontoqa": pqa_summary,
        "lua_correct_pairs": lua_correct,
        "spine_final": spine_final,
        "knockout": knockout_raw,
        "training_steps_s": round(training_s, 2),
        "wall_s": round(time.perf_counter() - t_wall0, 2),
        "peak_gib": peak_gib,
    }
    write_json(arm_dir / "curve.json", curve)
    write_json(arm_dir / "metrics.json", metrics)
    print(
        f"[DONE {arm:10s}] prose+lua={metrics['prose_code_bpb']:.5f} "
        f"wloss_no_pqa={metrics['weighted_loss_without_prontoqa']:.5f} "
        f"legacy_bpb={metrics['raw_bpb']:.5f} res={metrics['reserved_bpb']:.5f} "
        f"lua={lua_correct}/600 pqa_acc={pqa_summary['accuracy_pct']:.1f}% "
        f"(both={pqa_summary['both_correct']}/588) spine_cos={spine_final['spine_cos']:.4f} "
        f"ko_spine={knockout_raw['ratios']['del_spine_ppl_mult']}x ({metrics['wall_s']}s)",
        flush=True,
    )
    return metrics


def _paired_bpb_gain(ref: dict[str, Any], trial: dict[str, Any], domains: Sequence[str], seed: int = 1729) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sample = np.zeros((10000, 2), dtype=np.float64)
    for d in domains:
        pairs = np.column_stack((ref["document_bits"][d], trial["document_bits"][d]))
        for st in range(0, 10000, 500):
            ids = rng.integers(len(pairs), size=(500, len(pairs)))
            sample[st : st + 500] += pairs[ids].sum(axis=1)
    gains = 100.0 * (1.0 - sample[:, 1] / sample[:, 0])
    ref_tot = sum(sum(ref["document_bits"][d]) for d in domains)
    tri_tot = sum(sum(trial["document_bits"][d]) for d in domains)
    return {
        "gain_pct": round(100.0 * (1.0 - tri_tot / ref_tot), 4),
        "ci95_pct": [round(float(x), 4) for x in np.percentile(gains, [2.5, 97.5])],
    }


def _iso_loss_crossing(curve: dict[str, Any], field: str, target_val: float) -> dict[str, Any] | None:
    pts = sorted(((int(v["tokens_seen"]), float(v[field])) for v in curve.values()), key=lambda x: x[0])
    for i in range(1, len(pts)):
        t0, y0 = pts[i - 1]
        t1, y1 = pts[i]
        if y1 <= target_val < y0:
            frac = (y0 - target_val) / max(1e-12, y0 - y1)
            t_cross = t0 + frac * (t1 - t0)
            return {"tokens": round(t_cross), "ratio_vs_100m": round(pts[-1][0] / max(1.0, t_cross), 3)}
    return None


def compare_arms(root: Path) -> dict[str, Any]:
    meta = read_json(root / "init/manifest.json")
    arms_done = [a for a in meta["arms"] if (root / "arms" / a / "metrics.json").is_file()]
    metrics = {a: read_json(root / "arms" / a / "metrics.json") for a in arms_done}
    curves = {a: read_json(root / "arms" / a / "curve.json") for a in arms_done}
    lua_data = {
        a: read_json(root / "arms" / a / "lua.json")
        for a in arms_done
        if (root / "arms" / a / "lua.json").is_file()
    }

    # Verify strict data-cursor parity across all completed arms.
    ref_cursors = None
    for a in arms_done:
        c = [(int(k), v["tokens_seen"], v["cursor_hash"]) for k, v in sorted(curves[a].items(), key=lambda p: int(p[0]))]
        if ref_cursors is None:
            ref_cursors = c
        elif c != ref_cursors:
            raise ValueError(f"Data cursor divergence detected in arm {a}")

    pairs_to_compare = [
        ("G_adamw", "S_adamw"),
        ("G_adamw", "E_adamw"),
        ("E_adamw", "S_adamw"),
        ("G_rsmuon", "S_adamw"),
        ("G_rsmuon", "S_rsmuon"),
        ("G_rsmuon", "G_adamw"),
        ("G_rsmuon", "Gs_rsmuon"),
        ("Gs_rsmuon", "S_rsmuon"),
        ("G_adamw", "Gs_adamw"),
        # Stage-0 v2 & Emb-Only NorMuon contrasts
        ("E_rsmuon", "S_rsmuon"),
        ("E384_rsmuon", "S_rsmuon"),
        ("E384_rsmuon", "E_rsmuon"),
        ("G_v2_rsmuon", "S_rsmuon"),
        ("G_v2_rsmuon", "E384_rsmuon"),
        ("G_v2_rsmuon", "Gs_v2_rsmuon"),
        ("Gs_v2_rsmuon", "S_rsmuon"),
        ("G_v2_wide_rsmuon", "S_rsmuon"),
        ("G_v2_wide_rsmuon", "E384_rsmuon"),
        ("G_v2_wide_rsmuon", "G_v2_rsmuon"),
        ("G_v2_wide_rsmuon", "Gs_v2_wide_rsmuon"),
        ("Gs_v2_wide_rsmuon", "S_rsmuon"),
    ]
    contrasts: dict[str, Any] = {}
    for trial, ref in pairs_to_compare:
        if trial not in metrics or ref not in metrics:
            continue
        entry: dict[str, Any] = {
            "overall_bpb": _paired_bpb_gain(metrics[ref], metrics[trial], DOMAINS, seed=meta["seed"]),
            "prose_code_bpb": _paired_bpb_gain(metrics[ref], metrics[trial], ("prose", "lua_starcoder"), seed=meta["seed"]),
            "prontoqa_bpb": _paired_bpb_gain(metrics[ref], metrics[trial], ("prontoqa",), seed=meta["seed"]),
            "weighted_loss_gain_pct": round(100.0 * (1.0 - metrics[trial]["weighted_loss"] / metrics[ref]["weighted_loss"]), 4),
            "weighted_loss_without_prontoqa_gain_pct": round(
                100.0
                * (
                    1.0
                    - metrics[trial]["weighted_loss_without_prontoqa"]
                    / metrics[ref]["weighted_loss_without_prontoqa"]
                ),
                4,
            ),
            "reserved_bpb_gain_pct": round(100.0 * (1.0 - metrics[trial]["reserved_bpb"] / metrics[ref]["reserved_bpb"]), 4),
        }
        if trial in lua_data and ref in lua_data:
            entry["lua_exec"] = paired_effect(lua_data[trial], lua_data[ref], meta["seed"])
            # Official unified Hula promotion check (pooled Prose+Lua BPB, loss w/o PrOntoQA,
            # domain guardrails, Lua CI, and 588-pair balanced PrOntoQA reasoning diagnostic).
            ref_eval = {**metrics[ref], "lua": lua_data[ref]}
            tri_eval = {**metrics[trial], "lua": lua_data[trial]}
            entry["recipient_eval"] = recipient_eval.compare(ref_eval, tri_eval, seed=meta["seed"])
        contrasts[f"{trial}_vs_{ref}"] = entry

    iso_crossings: dict[str, Any] = {}
    for ref_arm in ("S_adamw", "S_rsmuon"):
        if ref_arm not in metrics:
            continue
        s_final_bpb = metrics[ref_arm]["raw_bpb"]
        s_final_pc = metrics[ref_arm]["prose_code_bpb"]
        for a in arms_done:
            iso_crossings.setdefault(a, {})[f"vs_{ref_arm}_final_bpb"] = _iso_loss_crossing(curves[a], "bpb", s_final_bpb)
            iso_crossings[a][f"vs_{ref_arm}_final_prose_code"] = _iso_loss_crossing(curves[a], "prose_code_bpb", s_final_pc)

    summary = {
        "manifest": meta,
        "arms": {
            a: {
                k: ({pk: pv for pk, pv in v.items() if pk != "pair_correct"} if k == "prontoqa" else v)
                for k, v in m.items()
                if k != "document_bits"
            }
            for a, m in metrics.items()
        },
        "contrasts": contrasts,
        "iso_crossings": iso_crossings,
    }
    write_json(root / "comparison.json", summary)
    print(json.dumps({"contrasts": contrasts, "iso_crossings": iso_crossings}, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "cpu-check", "train", "compare"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--bundles", type=Path, default=Path("/bundles"))
    ap.add_argument("--data", type=Path, default=Path("/tmp/shards_8k_kestrel_v3"))
    ap.add_argument("--lua", type=Path, default=Path("lua.json"))
    ap.add_argument("--arm", choices=ALL_ARMS, default="S_adamw")
    ap.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(DEFAULT_ARMS))
    ap.add_argument("--rank", type=int, default=96)
    ap.add_argument("--r-fit", type=int, default=384)
    ap.add_argument("--readout-mode", choices=("dual_tied", "shared_tied"), default="dual_tied")
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--micro-batch-size", type=int, default=8)
    ap.add_argument("--rail-freeze-steps", type=int, default=None)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    if args.action in ("prepare", "cpu-check"):
        prepare_arms(
            args.root,
            args.bundles,
            args.data,
            rank=args.rank,
            r_fit=args.r_fit,
            readout_mode=args.readout_mode,
            seed=args.seed,
            budget_m=args.budget,
            arms=args.arms,
            cpu_check=(args.action == "cpu-check"),
        )
    elif args.action == "train":
        train_arm(
            args.root,
            args.data,
            args.arm,
            lua_path=args.lua,
            micro_batch_size=args.micro_batch_size,
            compile_model=not args.no_compile,
            rail_freeze_steps=args.rail_freeze_steps,
        )
    else:
        compare_arms(args.root)


if __name__ == "__main__":
    main()
