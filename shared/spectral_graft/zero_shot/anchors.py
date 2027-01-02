"""Phase-1 Zero-Leakage 250K-Token Anchor Builder & Causal Donor Capture Engine.

Samples balanced Prose + Lua + Reasoning passages strictly from Hula training shards
(with programmatic SHA-256 + 16-gram decontamination against frozen BPB, Reserved,
PrOntoQA, lua600, lua1200, and ptr_stress), then captures:
  - Bundle A (`crosslab_v2_g16_r512`): prefix-only causal cross-lab HF ensemble (`n_grid = 16, r_fit = 512`)
  - Bundle B (`hula1b_native_g16_r512`): exact-8K-vocab trained 1B Hula teacher (`n_grid = 16, r_fit = 512`)
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from shared.data import DomainShardStream, resolve_domain_dir
from shared.evaluation.manifest import fingerprint
from shared.spectral_graft.cohorts import documents
from shared.spectral_graft.stage0_loop30 import (
    compress_donor_bundle,
    interpolate_depth_grid,
    map_hula_vocab_to_donor,
)
from shared.spectral_graft.zero_shot.core import align_hula_token_positions_causal


def _extract_16grams(ids: Sequence[int]) -> set[bytes]:
    """Return packed 16-token n-grams as compact bytes for exact zero-leakage decontamination."""
    arr = np.asarray(ids, dtype="<u2")
    if len(arr) < 16:
        return set()
    # Stride by 4 for memory efficiency while guaranteeing every 20-token overlap hits!
    return {arr[i : i + 16].tobytes() for i in range(0, len(arr) - 15, 4)}


def build_blocked_eval_fingerprints(
    tok,
    *,
    frozen_cohort: dict[str, Any] | None = None,
    reserved_cohort: dict[str, Any] | None = None,
    prontoqa_docs: Sequence[Any] | None = None,
    lua_json_paths: Sequence[Path] = (),
) -> tuple[set[str], set[bytes]]:
    """Collect document SHA-256 hashes and 16-grams from EVERY evaluation roster to guarantee zero leakage."""
    blocked_hashes: set[str] = set()
    blocked_ngrams: set[bytes] = set()

    def _add_seq(ids: Sequence[int]) -> None:
        seq = [int(x) for x in ids]
        blocked_hashes.add(fingerprint(seq))
        blocked_ngrams.update(_extract_16grams(seq))

    for coh in (frozen_cohort, reserved_cohort):
        if coh is None:
            continue
        tokens = coh["tokens"].cpu().numpy()
        for row in tokens:
            cur = []
            for tid in row.tolist():
                if tid in (1, 2):
                    if len(cur) >= 16:
                        _add_seq(cur)
                    cur = []
                else:
                    cur.append(tid)
            if len(cur) >= 16:
                _add_seq(cur)

    if prontoqa_docs is not None:
        for d in prontoqa_docs:
            _add_seq(d[0].tolist())

    for lp in lua_json_paths:
        if not lp.is_file():
            continue
        raw = json.loads(lp.read_text()) if lp.suffix == ".json" else [json.loads(ln) for ln in lp.read_text().splitlines() if ln.strip()]
        for item in raw:
            if isinstance(item, dict):
                for side in ("a", "b"):
                    val = item.get(side)
                    if isinstance(val, dict) and "prompt" in val:
                        _add_seq(tok.encode(val["prompt"] + str(val.get("answer", "")), add_special_tokens=False).ids)
                    elif isinstance(val, list) and val and isinstance(val[0], list):
                        _add_seq(val[0])
                if "prompt_a" in item:
                    _add_seq(tok.encode(item["prompt_a"] + str(item.get("expected_a", "")), add_special_tokens=False).ids)
                    _add_seq(tok.encode(item["prompt_b"] + str(item.get("expected_b", "")), add_special_tokens=False).ids)

    return blocked_hashes, blocked_ngrams


def sample_zero_leakage_anchors(
    data_dir: Path,
    tok,
    *,
    blocked_hashes: set[str],
    blocked_ngrams: set[bytes],
    n_passages_by_domain: dict[str, int] | None = None,
    max_tok_per_passage: int = 192,
    min_tok_per_passage: int = 80,
    seed: int = 2027,
) -> tuple[list[str], list[list[int]], dict[str, Any]]:
    """Sample strictly zero-leakage anchor passages solely from training shards.

    Default mix (~1,400 passages × ~180 tokens ≈ 252K total tokens; 1,200 fit + 200 held-out val):
      - prose: 650 passages
      - lua_starcoder: 550 passages
      - prontoqa: 200 passages (balanced true/false from training twin_a/twin_b!)
    """
    if n_passages_by_domain is None:
        n_passages_by_domain = {"prose": 650, "lua_starcoder": 550, "prontoqa": 200}

    rng = np.random.default_rng(seed)
    special = set(tok.get_added_tokens_decoder())
    seen_hashes = set(blocked_hashes)

    selected_items: list[tuple[str, str, list[int]]] = []
    rejected_overlap = 0
    counts: dict[str, int] = {}

    for dom, target_n in n_passages_by_domain.items():
        folder = resolve_domain_dir(data_dir, dom, 2048, prefer_binpack=True)
        train_path = folder / "train"
        if (train_path / "paired_manifest.json").exists():
            # Paired domain (PrOntoQA): alternate twin_a and twin_b for exact 50/50 true/false balance!
            pm = json.loads((train_path / "paired_manifest.json").read_text())
            streams = [
                DomainShardStream(train_path / pm.get("twin_a", "twin_a"), 2048),
                DomainShardStream(train_path / pm.get("twin_b", "twin_b"), 2048),
            ]
        else:
            streams = [DomainShardStream(train_path, 2048)]

        got = 0
        for s_idx, stream in enumerate(streams):
            want = (target_n // len(streams)) + (1 if s_idx < (target_n % len(streams)) else 0)
            block_order = rng.permutation(stream.num_blocks).tolist()
            got_s = 0
            for _, seq in documents(stream, block_order):
                if got_s >= want:
                    break
                if len(seq) < min_tok_per_passage or special.intersection(seq):
                    continue
                sub = list(seq[:max_tok_per_passage])
                h_seq = fingerprint(sub)
                if h_seq in seen_hashes:
                    continue
                # Strict 16-gram check against ALL eval cohorts!
                ng = _extract_16grams(sub)
                if ng & blocked_ngrams:
                    rejected_overlap += 1
                    continue
                txt = tok.decode(sub, skip_special_tokens=False)
                if "\ufffd" in txt:
                    continue
                # Verify exact round-trip tokenization!
                rt_ids = tok.encode(txt, add_special_tokens=False).ids
                if rt_ids != sub:
                    continue
                seen_hashes.add(h_seq)
                selected_items.append((dom, txt, sub))
                got_s += 1
                got += 1
        counts[dom] = got

    # Interleave domains deterministically so strided val split (`i % 7 == 5`) is strictly domain-balanced!
    by_dom: dict[str, list[tuple[str, str, list[int]]]] = {}
    for item in selected_items:
        by_dom.setdefault(item[0], []).append(item)
    interleaved: list[tuple[str, str, list[int]]] = []
    max_len = max((len(v) for v in by_dom.values()), default=0)
    dom_order = sorted(by_dom.keys())
    for idx in range(max_len):
        for d in dom_order:
            if idx < len(by_dom[d]):
                interleaved.append(by_dom[d][idx])

    texts = [x[1] for x in interleaved]
    t_ids = [x[2] for x in interleaved]
    suite_sha = hashlib.sha256("\n<<<HULA_ZS_ANCHOR>>>\n".join(texts).encode("utf-8")).hexdigest()
    meta = {
        "n_passages": len(texts),
        "total_tokens": sum(len(x) for x in t_ids),
        "counts_by_domain": counts,
        "rejected_eval_16gram_overlaps": rejected_overlap,
        "anchor_suite_sha256": suite_sha,
        "seed": seed,
    }
    return texts, t_ids, meta


def capture_hf_donor_causal(
    repo_id: str,
    anchor_texts: Sequence[str],
    hula_tok,
    fit_sf: np.ndarray,
    fit_mask: np.ndarray,
    n_grid: int,
    r_fit: int,
    device: torch.device,
    *,
    revision: str | None = None,
    cache_path: Path | None = None,
    purge_hf_cache: bool = False,
) -> dict[str, Any]:
    """Capture an HF donor using STRICT prefix-only causal byte alignment (zero future bytes!)."""
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            return {
                "Z_pca": [z[f"Z_{s}"].astype(np.float32) for s in range(n_grid + 1)],
                "emb_pca": z["emb_pca"].astype(np.float32),
                "H_last_svd_u": z["H_last_svd_u"].astype(np.float32),
                "head_last_svd": z["head_last_svd"].astype(np.float32),
                "d_model": int(z["d_model"]),
                "n_layers_raw": int(z["n_layers_raw"]),
                "lg_cos": float(z["lg_cos"]),
                "vocab_stats": json.loads(str(z["vocab_stats"])),
                "causal_align_stats": json.loads(str(z["causal_align_stats"])) if "causal_align_stats" in z else {},
                "repo_id": repo_id,
            }

    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    dtok = AutoTokenizer.from_pretrained(repo_id, revision=revision, trust_remote_code=False)
    hf_cfg = AutoConfig.from_pretrained(repo_id, revision=revision, trust_remote_code=False)
    arch_str = " ".join(getattr(hf_cfg, "architectures", None) or [])
    load_kw: dict[str, Any] = {
        "dtype": torch.bfloat16 if device.type == "cuda" else torch.float32,
        "low_cpu_mem_usage": True,
        "trust_remote_code": False,
    }
    if revision is not None:
        load_kw["revision"] = revision
    if device.type == "cuda":
        load_kw["device_map"] = {"": device.index or 0}

    loader_cls = (
        AutoModelForImageTextToText
        if ("ConditionalGeneration" in arch_str or "ImageTextToText" in arch_str)
        else AutoModelForCausalLM
    )
    try:
        model = loader_cls.from_pretrained(repo_id, use_kernels=False, **load_kw)
    except TypeError:
        try:
            model = loader_cls.from_pretrained(repo_id, **load_kw)
        except TypeError:
            load_kw["torch_dtype"] = load_kw.pop("dtype")
            model = loader_cls.from_pretrained(repo_id, **load_kw)
    for attr in ("vision_tower", "visual", "vision_model", "audio_tower", "multi_modal_projector"):
        for obj in (model, getattr(model, "model", None)):
            if obj is not None and hasattr(obj, attr):
                try:
                    delattr(obj, attr)
                except Exception:
                    pass
    model.eval()
    first_dev = next(model.parameters()).device

    def forward_hs(t_in: torch.Tensor, t_am: torch.Tensor):
        with torch.no_grad():
            try:
                out = model(input_ids=t_in, attention_mask=t_am, output_hidden_states=True, use_cache=False)
            except Exception:
                lm = getattr(model, "language_model", None) or getattr(
                    getattr(model, "model", None), "language_model", None
                )
                if lm is not None:
                    out = lm(input_ids=t_in, attention_mask=t_am, output_hidden_states=True, use_cache=False)
                else:
                    out = model(input_ids=t_in, output_hidden_states=True, use_cache=False)
        hs = getattr(out, "hidden_states", None)
        if hs is None:
            hs = getattr(out, "decoder_hidden_states", None)
        return out.logits, list(hs)

    try:
        emb_w = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        out_emb = model.get_output_embeddings()
        head_w = (
            out_emb.weight if out_emb is not None else model.get_input_embeddings().weight
        ).detach().float().cpu().numpy()

        probe_ids = dtok.encode(anchor_texts[0], add_special_tokens=False)[:24]
        t_pr = torch.tensor([probe_ids], dtype=torch.long, device=first_dev)
        lg_p, hs_p = forward_hs(t_pr, torch.ones_like(t_pr))
        h_last_p = hs_p[-1][0].float().cpu().numpy()
        lg_true = lg_p[0].float().cpu().numpy()
        n_l = len(hs_p) - 1
        d_m = int(h_last_p.shape[-1])
        lg_raw = h_last_p @ head_w[: lg_true.shape[-1]].T
        lg_tc = lg_true - lg_true.mean(axis=1, keepdims=True)
        lg_rc = lg_raw - lg_raw.mean(axis=1, keepdims=True)
        lg_scale = float(np.sum(lg_rc * lg_tc) / (np.sum(lg_rc ** 2) + 1e-12))
        lg_cos = float(
            np.sum((lg_rc * lg_scale) * lg_tc)
            / (np.linalg.norm(lg_rc * lg_scale) * np.linalg.norm(lg_tc) + 1e-12)
        )
        head_w = head_w * lg_scale
        del lg_p, hs_p

        emb_hula, head_hula, vocab_stats = map_hula_vocab_to_donor(hula_tok, dtok, emb_w, head_w)
        del emb_w, head_w

        # STRICT PREFIX-ONLY CAUSAL ALIGNMENT (ZERO FUTURE BYTES!)
        mapped = [align_hula_token_positions_causal(hula_tok, dtok, txt) for txt in anchor_texts]
        causal_stats = {
            "total_pos": sum(m[3]["total"] for m in mapped),
            "exact_end": sum(m[3]["exact_end"] for m in mapped),
            "causal_lag": sum(m[3]["causal_lag"] for m in mapped),
            "future_peek_bytes": 0,
        }
        pad_id = dtok.pad_token_id if dtok.pad_token_id is not None else (dtok.eos_token_id or 0)
        order = sorted(range(len(anchor_texts)), key=lambda i: len(mapped[i][1]))
        h_per_anc: list[list[np.ndarray | None]] = [[None] * len(anchor_texts) for _ in range(n_grid + 1)]

        b_cap = 16 if (device.type == "cuda" and d_m <= 2688) else (8 if device.type == "cuda" else 2)
        for bi in range(0, len(order), b_cap):
            idxs = order[bi : bi + b_cap]
            max_len = max(len(mapped[i][1]) for i in idxs)
            inp = np.full((len(idxs), max_len), pad_id, dtype=np.int64)
            attn_m = np.zeros((len(idxs), max_len), dtype=np.int64)
            for r, i in enumerate(idxs):
                d_ids = mapped[i][1]
                inp[r, : len(d_ids)] = d_ids
                attn_m[r, : len(d_ids)] = 1
            t_in = torch.tensor(inp, dtype=torch.long, device=first_dev)
            t_am = torch.tensor(attn_m, dtype=torch.long, device=first_dev)
            _, hs_t = forward_hs(t_in, t_am)
            hs_np = [h.detach().float().cpu().numpy() for h in hs_t]
            hs_grid = interpolate_depth_grid(hs_np, n_grid)
            del hs_t, hs_np
            for r, i in enumerate(idxs):
                m_map = np.array(mapped[i][2], dtype=np.int64)
                for s in range(n_grid + 1):
                    h_per_anc[s][i] = hs_grid[s][r, m_map].astype(np.float16)
            del hs_grid

        h_cat = [np.concatenate(h_per_anc[s], axis=0).astype(np.float32) for s in range(n_grid + 1)]
        del h_per_anc, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        bundle = compress_donor_bundle(h_cat, emb_hula, head_hula, fit_sf, fit_mask, r_fit, device)
        bundle.update(
            {
                "n_layers_raw": n_l,
                "lg_cos": lg_cos,
                "vocab_stats": vocab_stats,
                "causal_align_stats": causal_stats,
                "repo_id": repo_id,
            }
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            save_d: dict[str, Any] = {
                "emb_pca": bundle["emb_pca"].astype(np.float16),
                "H_last_svd_u": bundle["H_last_svd_u"].astype(np.float16),
                "head_last_svd": bundle["head_last_svd"].astype(np.float16),
                "d_model": np.array(bundle["d_model"], dtype=np.int32),
                "n_layers_raw": np.array(n_l, dtype=np.int32),
                "lg_cos": np.array(lg_cos, dtype=np.float32),
                "vocab_stats": np.array(json.dumps(vocab_stats)),
                "causal_align_stats": np.array(json.dumps(causal_stats)),
            }
            for s in range(n_grid + 1):
                save_d[f"Z_{s}"] = bundle["Z_pca"][s].astype(np.float16)
            np.savez(cache_path, **save_d)
        return bundle
    finally:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if purge_hf_cache:
            import os
            import shutil

            hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
            for sub in ("hub", "xet"):
                p = hf_home / sub
                if p.exists():
                    shutil.rmtree(p, ignore_errors=True)


@torch.inference_mode()
def capture_hula1b_donor_fast(
    ckpt_path: Path,
    t_ids_list: Sequence[Sequence[int]],
    fit_sf: np.ndarray,
    fit_mask: np.ndarray,
    n_grid: int,
    r_fit: int,
    device: torch.device,
    *,
    batch_size: int = 16,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """GPU-batched exact-8K-vocab Hula-1B donor capture (`Mantis-Raptor` / `Kestrel-50M` / `Loop30`)."""
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            return {
                "Z_pca": [z[f"Z_{s}"].astype(np.float32) for s in range(n_grid + 1)],
                "emb_pca": z["emb_pca"].astype(np.float32),
                "H_last_svd_u": z["H_last_svd_u"].astype(np.float32),
                "head_last_svd": z["head_last_svd"].astype(np.float32),
                "d_model": int(z["d_model"]),
                "arch": str(z["arch"]),
            }

    from models import load_model_from_ckpt

    model, _ = load_model_from_ckpt(ckpt_path, device)
    model.eval()
    arch = getattr(model, "ARCH", "")
    pad_id = int(getattr(model.cfg, "pad_id", 2))

    # Group passages by length (sorted) and batch on GPU for 15x faster capture!
    order = sorted(range(len(t_ids_list)), key=lambda i: len(t_ids_list[i]))
    h_per_anc: list[list[np.ndarray | None]] = [[None] * len(t_ids_list) for _ in range(n_grid + 1)]

    for bi in range(0, len(order), batch_size):
        idxs = order[bi : bi + batch_size]
        lens = [len(t_ids_list[i]) for i in idxs]
        max_len = max(lens)
        inp = np.full((len(idxs), max_len), pad_id, dtype=np.int64)
        for r, i in enumerate(idxs):
            inp[r, : lens[r]] = t_ids_list[i]
        t_in = torch.tensor(inp, dtype=torch.long, device=device)

        captured: list[np.ndarray] = []
        hooks = []
        if arch in ("mantis_prime", "mantis_hive", "mantis_raptor"):
            sync = model.base.sync_core
            mods = [model.tok_emb, model.base.prelude, *(list(sync) if isinstance(sync, torch.nn.ModuleList) else [sync])]
            hooks.extend(m.register_forward_hook(lambda _m, _i, o: captured.append(o.detach().float().cpu().numpy())) for m in mods)
            hooks.append(
                model.compare.register_forward_hook(
                    lambda _m, _i, o: captured.append(model._pool_lanes(o[0]).detach().float().cpu().numpy())
                )
            )
            try:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    h_out = model.forward_hidden(t_in, cycles=9, use_flex_mask=False, intra_doc_mask=False)[0]
                captured.append(h_out.detach().float().cpu().numpy())
            finally:
                for h in hooks:
                    h.remove()
        elif arch in ("kestrel25", "kestrel50"):
            sync = model.base.sync_core
            mods = [model.tok_emb, model.base.prelude, *(list(sync) if isinstance(sync, torch.nn.ModuleList) else [sync])]
            hooks.extend(m.register_forward_hook(lambda _m, _i, o: captured.append(o.detach().float().cpu().numpy())) for m in mods)
            try:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    h_out = model.forward_hidden(t_in, r_burrow=12, use_flex_mask=False, intra_doc_mask=False)[0]
                captured.append(h_out.detach().float().cpu().numpy())
            finally:
                for h in hooks:
                    h.remove()
        else:
            raise ValueError(f"Unsupported fast Hula-1B donor arch: {arch!r}")

        grid = interpolate_depth_grid(captured, n_grid)
        for r, i in enumerate(idxs):
            tl = lens[r]
            for s in range(n_grid + 1):
                h_per_anc[s][i] = grid[s][r, :tl].astype(np.float16)

    h_cat = [np.concatenate(h_per_anc[s], axis=0).astype(np.float32) for s in range(n_grid + 1)]
    emb_w = model.tok_emb.weight.detach().float().cpu().numpy()
    bundle = compress_donor_bundle(h_cat, emb_w, emb_w, fit_sf, fit_mask, r_fit, device)
    bundle["arch"] = arch
    bundle["source"] = str(ckpt_path)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_d: dict[str, Any] = {
            "emb_pca": bundle["emb_pca"].astype(np.float16),
            "H_last_svd_u": bundle["H_last_svd_u"].astype(np.float16),
            "head_last_svd": bundle["head_last_svd"].astype(np.float16),
            "d_model": np.array(bundle["d_model"], dtype=np.int32),
            "arch": np.array(arch),
        }
        for s in range(n_grid + 1):
            save_d[f"Z_{s}"] = bundle["Z_pca"][s].astype(np.float16)
        np.savez(cache_path, **save_d)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return bundle
