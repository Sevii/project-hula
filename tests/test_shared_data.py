"""Unit tests for upgraded shared/data.py and shared/optim.py (Phase 2).

Covers:
  1. Legacy `stream` shards and `next_batch()` backward compatibility.
  2. `binpack` shards with 4-role sidecars (`0=pad, 1=prompt, 2=answer, 3=eos`) and EOS-transition zeroing.
  3. Lockstep `PairedDomainShardStream` twin placement in adjacent rows of the same microbatch.
  4. Exact global-step weighted loss gradient parity: 1 full batch vs. 4 accumulated microbatches (< 1e-5 FP32).
  5. Token-driven `wsd_lr_at_tokens` invariance to mid-run batch-size warmup.
  6. Atomic deterministic mid-run resume across batch-size, domain-weight, and split transitions.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from shared.data import (
    ROLE_ANSWER,
    ROLE_EOS,
    ROLE_PAD,
    ROLE_PROMPT,
    TRAPDOOR_REASONING_WEIGHTS,
    MultiDomainDataLoader,
    RoleWeights,
    resolve_domain_dir,
)
from shared.optim import (
    capture_rng_state,
    restore_rng_state,
    weighted_cross_entropy_sum_and_z_loss,
    wsd_lr_at_tokens,
)


def _write_stream_domain(dir_path: Path, domain: str, n_tokens: int, vocab_size: int = 64, seed: int = 0) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    toks = rng.integers(2, vocab_size, size=n_tokens, dtype=np.uint16)
    toks[15::16] = 1  # EOS
    shard_name = f"{domain}_0000.bin"
    toks.tofile(dir_path / shard_name)
    manifest = {
        "domain": domain,
        "dtype": "uint16",
        "vocab_size": vocab_size,
        "eos_id": 1,
        "total_tokens": int(n_tokens),
        "total_docs": int((toks == 1).sum()),
        "shards": [{"file": shard_name, "tokens": int(n_tokens)}],
    }
    (dir_path / "manifest.json").write_text(json.dumps(manifest))


def _make_binpack_blocks(
    n_blocks: int,
    seq_len: int,
    *,
    tag_offset: int,
    eos_id: int = 1,
    pad_id: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create `n_blocks` whole-puzzle binpack blocks of stride `seq_len + 1` with 4 exact roles."""
    stride = seq_len + 1
    toks = np.full((n_blocks, stride), pad_id, dtype=np.uint16)
    roles = np.full((n_blocks, stride), ROLE_PAD, dtype=np.uint8)
    for b in range(n_blocks):
        # Pack two short puzzles of length 6 (4 prompt + 1 answer + 1 eos) per block, leaving pad tail
        # Encode unique block identity in token 0 so twin lockstep is verifiable!
        pos = 0
        for p in range(2):
            doc_len = 6 if (b + p) % 2 == 0 else 7
            if pos + doc_len > stride:
                break
            n_prompt = doc_len - 2
            for k in range(n_prompt):
                toks[b, pos + k] = np.uint16(10 + ((b * 7 + p * 3 + k + tag_offset) % 40))
                roles[b, pos + k] = ROLE_PROMPT
            # Put deterministic pair-id marker at first prompt token
            toks[b, pos] = np.uint16(100 + b)
            # Answer token
            toks[b, pos + n_prompt] = np.uint16(200 + tag_offset)
            roles[b, pos + n_prompt] = ROLE_ANSWER
            # Trailing EOS
            toks[b, pos + n_prompt + 1] = np.uint16(eos_id)
            roles[b, pos + n_prompt + 1] = ROLE_EOS
            pos += doc_len
    return toks.reshape(-1), roles.reshape(-1)


def _write_binpack_domain(
    dir_path: Path,
    domain: str,
    n_blocks: int,
    seq_len: int,
    *,
    tag_offset: int = 0,
) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    toks, roles = _make_binpack_blocks(n_blocks, seq_len, tag_offset=tag_offset)
    bin_name = f"{domain}_0000.bin"
    role_name = f"{domain}_0000.role.bin"
    toks.tofile(dir_path / bin_name)
    roles.tofile(dir_path / role_name)
    manifest = {
        "domain": domain,
        "dtype": "uint16",
        "vocab_size": 256,
        "eos_id": 1,
        "pad_id": 0,
        "pack_mode": "binpack",
        "block_size": seq_len,
        "block_stride": seq_len + 1,
        "has_roles": True,
        "total_tokens": int(len(toks)),
        "total_docs": n_blocks * 2,
        "total_blocks": n_blocks,
        "shards": [{"file": bin_name, "tokens": int(len(toks)), "role_file": role_name}],
    }
    (dir_path / "manifest.json").write_text(json.dumps(manifest))


def _write_paired_domain(dir_path: Path, domain: str, n_blocks: int, seq_len: int) -> None:
    _write_binpack_domain(dir_path / "twin_a", f"{domain}_a", n_blocks, seq_len, tag_offset=1)
    _write_binpack_domain(dir_path / "twin_b", f"{domain}_b", n_blocks, seq_len, tag_offset=2)
    paired_manifest = {
        "domain": domain,
        "pack_mode": "binpack",
        "block_size": seq_len,
        "block_stride": seq_len + 1,
        "eos_id": 1,
        "pad_id": 0,
        "has_roles": True,
        "total_pairs": n_blocks * 2,
        "total_blocks": n_blocks,
        "dropped_too_long": 0,
        "twin_a": "twin_a",
        "twin_b": "twin_b",
    }
    (dir_path / "paired_manifest.json").write_text(json.dumps(paired_manifest))


def test_binpack_roles_eos_transition_and_twin_pairing(tmp_path: Path) -> None:
    seq_len = 16
    _write_stream_domain(tmp_path / "prose" / "train", "prose", n_tokens=2048, seed=1)
    _write_paired_domain(tmp_path / "prontoqa" / "train", "prontoqa", n_blocks=32, seq_len=seq_len)

    loader = MultiDomainDataLoader(
        tmp_path,
        seq_len=seq_len,
        micro_batch_size=4,
        global_batch_seqs=8,
        weights={"prose": 0.5, "prontoqa": 0.5},
        role_weights={"prontoqa": TRAPDOOR_REASONING_WEIGHTS},
        seed=42,
    )

    # Check 30 steps: Twin A and Twin B must ALWAYS occupy adjacent rows in the same microbatch
    # with matching pair block-id token at position 0 and distinct answers (201 vs 202)!
    seen_pairs = 0
    for _ in range(30):
        sb = loader.next_step_batch(grad_accum_steps=2, device="cpu")
        for mb in sb.microbatches:
            i = 0
            while i < len(mb.domains):
                if mb.domains[i] == "prontoqa":
                    assert i + 1 < len(mb.domains) and mb.domains[i + 1] == "prontoqa"
                    xa = mb.input_ids[i]
                    xb = mb.input_ids[i + 1]
                    # Exact same lockstep block id encoded in token 0!
                    assert int(xa[0].item()) == int(xb[0].item())
                    # Twin A has answer 201, Twin B has answer 202
                    assert (mb.targets[i] == 201).any()
                    assert (mb.targets[i + 1] == 202).any()
                    # EOS-transition masking: every position t with x[t] == eos_id MUST have weight 0.0!
                    for row in (i, i + 1):
                        eos_pos = mb.input_ids[row] == 1
                        assert eos_pos.any()
                        assert torch.all(mb.token_weights[row][eos_pos] == 0.0)
                        assert torch.all(~mb.valid_mask[row][eos_pos])
                        # Answer body gets 6.0, trailing EOS (y == 1, role == ROLE_EOS) gets 1.0, pad gets 0.0
                        ans_mask = mb.roles[row] == ROLE_ANSWER
                        eos_tgt_mask = mb.roles[row] == ROLE_EOS
                        pad_mask = mb.roles[row] == ROLE_PAD
                        assert ans_mask.any() and eos_tgt_mask.any() and pad_mask.any()
                        assert torch.allclose(mb.token_weights[row][ans_mask], torch.tensor(6.0))
                        assert torch.allclose(mb.token_weights[row][eos_tgt_mask], torch.tensor(1.0))
                        assert torch.allclose(mb.token_weights[row][pad_mask], torch.tensor(0.0))
                    seen_pairs += 1
                    i += 2
                else:
                    i += 1
    assert seen_pairs == 60


def test_global_step_weighted_loss_gradient_parity(tmp_path: Path) -> None:
    """Mandatory Astra check: 1 full batch vs 4 accumulated microbatches with heterogeneous weights & pad."""
    seq_len = 16
    vocab = 256
    _write_stream_domain(tmp_path / "prose" / "train", "prose", n_tokens=2048, seed=7)
    _write_paired_domain(tmp_path / "prontoqa" / "train", "prontoqa", n_blocks=32, seq_len=seq_len)

    loader = MultiDomainDataLoader(
        tmp_path,
        seq_len=seq_len,
        micro_batch_size=2,
        global_batch_seqs=8,
        weights={"prose": 0.5, "prontoqa": 0.5},
        role_weights={"prontoqa": RoleWeights(w_prompt=0.25, w_answer=6.0, w_eos=1.0)},
        seed=123,
    )
    sb = loader.next_step_batch(grad_accum_steps=4, device="cpu")

    torch.manual_seed(0)
    m_full = nn.Sequential(nn.Embedding(vocab, 32), nn.Linear(32, vocab, bias=False))
    m_acc = nn.Sequential(nn.Embedding(vocab, 32), nn.Linear(32, vocab, bias=False))
    m_acc.load_state_dict(m_full.state_dict())

    # 1. Single full batch of size 8
    x_all = torch.cat([mb.input_ids for mb in sb.microbatches], dim=0)
    y_all = torch.cat([mb.targets for mb in sb.microbatches], dim=0)
    w_all = torch.cat([mb.token_weights for mb in sb.microbatches], dim=0)
    v_all = torch.cat([mb.valid_mask for mb in sb.microbatches], dim=0)

    ce_sum, _, valid_cnt, z_sum = weighted_cross_entropy_sum_and_z_loss(
        m_full(x_all), y_all, w_all, valid_mask=v_all, z_loss_coeff=1e-4
    )
    assert valid_cnt == sb.global_valid_tokens
    loss_full = ce_sum / sb.global_weight_sum + z_sum / max(1, sb.global_valid_tokens)
    loss_full.backward()

    # 2. Four accumulated microbatches of size 2 using global_weight_sum / global_valid_tokens
    loss_acc_val = 0.0
    for mb in sb.microbatches:
        ce_mb, _, _, z_mb = weighted_cross_entropy_sum_and_z_loss(
            m_acc(mb.input_ids), mb.targets, mb.token_weights, valid_mask=mb.valid_mask, z_loss_coeff=1e-4
        )
        loss_mb = ce_mb / sb.global_weight_sum + z_mb / max(1, sb.global_valid_tokens)
        loss_mb.backward()
        loss_acc_val += float(loss_mb.detach().item())

    assert abs(float(loss_full.item()) - loss_acc_val) < 1e-6
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_acc.named_parameters(), strict=True):
        assert n1 == n2
        max_diff = (p1.grad - p2.grad).abs().max().item()
        assert max_diff < 1e-5, f"Gradient parity mismatch on {n1}: {max_diff}"


def test_token_driven_wsd_schedule_under_batch_warmup() -> None:
    """Verify WSD milestones hit exact token counts regardless of batch-size ramp."""
    peak = 4e-4
    # Warmup: 0 -> 30M; Stable: 30M -> 800M; Decay: 800M -> 1000M
    assert wsd_lr_at_tokens(15_000_000, 30_000_000, 800_000_000, 1_000_000_000, peak) == peak * 0.5
    assert wsd_lr_at_tokens(30_000_000, 30_000_000, 800_000_000, 1_000_000_000, peak) == peak
    # At 740M tokens (where 80% of steps would have landed under 32k->65k ramp), LR MUST still be peak!
    assert wsd_lr_at_tokens(740_000_000, 30_000_000, 800_000_000, 1_000_000_000, peak) == peak
    assert wsd_lr_at_tokens(799_999_999, 30_000_000, 800_000_000, 1_000_000_000, peak) == peak
    assert wsd_lr_at_tokens(800_000_000, 30_000_000, 800_000_000, 1_000_000_000, peak) == peak
    # Mid-decay (900M = 50% decay progress): 1 - sqrt(0.5) ~ 0.2929
    mid = wsd_lr_at_tokens(900_000_000, 30_000_000, 800_000_000, 1_000_000_000, peak, min_lr_ratio=0.01)
    assert peak * 0.01 < mid < peak * 0.35
    assert abs(wsd_lr_at_tokens(1_000_000_000, 30_000_000, 800_000_000, 1_000_000_000, peak, min_lr_ratio=0.01) - peak * 0.01) < 1e-12


def test_deterministic_mid_run_resume_across_dynamic_transitions(tmp_path: Path) -> None:
    """Checkpoint right across batch-size, domain-weight, and split changes and assert exact parity."""
    seq_len = 16
    _write_stream_domain(tmp_path / "prose" / "train", "prose", n_tokens=4096, seed=11)
    _write_paired_domain(tmp_path / "prontoqa" / "train_easy", "prontoqa", n_blocks=24, seq_len=seq_len)
    _write_paired_domain(tmp_path / "prontoqa" / "train", "prontoqa", n_blocks=32, seq_len=seq_len)

    def make_loader() -> MultiDomainDataLoader:
        return MultiDomainDataLoader(
            tmp_path,
            seq_len=seq_len,
            micro_batch_size=2,
            global_batch_seqs=4,
            weights={"prose": 0.5, "prontoqa": 0.5},
            split="train_easy",
            role_weights={"prontoqa": TRAPDOOR_REASONING_WEIGHTS},
            seed=99,
        )

    # Note: prose doesn't have train_easy, so fallback opens prose/train cleanly; prontoqa opens train_easy
    l_ref = make_loader()
    rng_ref = random.Random(777)

    # Run 3 steps at global_batch_seqs=4 on train_easy
    for _ in range(3):
        _ = l_ref.next_step_batch(device="cpu")
        _ = rng_ref.choice([4, 8, 12, 16])

    # Apply dynamic transitions: switch prontoqa split -> train, ramp global_batch_seqs 4 -> 8, shift weights!
    l_ref.switch_domain_split("prontoqa", "train")
    l_ref.set_global_batch_seqs(8)
    l_ref.set_domain_weights({"prose": 0.75, "prontoqa": 0.25})

    # Take 1 step after transition, then snapshot state!
    _ = l_ref.next_step_batch(device="cpu")
    _ = rng_ref.choice([4, 8, 12, 16])
    snap_loader = l_ref.state_dict()
    snap_rng = capture_rng_state(rng_ref)

    # Continue reference for 6 more steps
    ref_trace = []
    for _ in range(6):
        sb = l_ref.next_step_batch(device="cpu")
        rb = rng_ref.choice([4, 8, 12, 16])
        ref_trace.append(([mb.input_ids.clone() for mb in sb.microbatches], [mb.token_weights.clone() for mb in sb.microbatches], rb))

    # Restore into brand-new loader & RNG and assert exact bit-for-bit parity!
    l_res = make_loader()
    rng_res = random.Random(1)
    l_res.load_state_dict(snap_loader)
    restore_rng_state(snap_rng, rng_res)

    for step_idx, (ref_xs, ref_ws, ref_rb) in enumerate(ref_trace):
        sb = l_res.next_step_batch(device="cpu")
        rb = rng_res.choice([4, 8, 12, 16])
        assert rb == ref_rb, f"Step {step_idx} depth RNG mismatch"
        assert len(sb.microbatches) == len(ref_xs)
        for mb, rx, rw in zip(sb.microbatches, ref_xs, ref_ws, strict=True):
            assert torch.equal(mb.input_ids, rx), f"Step {step_idx} input_ids mismatch after resume"
            assert torch.equal(mb.token_weights, rw), f"Step {step_idx} token_weights mismatch after resume"


def test_unified_shard_pool_domain_resolution(tmp_path: Path) -> None:
    """Unified shard pools hold stream `<domain>/` alongside binpack `<domain>_<seq_len>/`."""
    seq_len = 16
    _write_stream_domain(tmp_path / "prose" / "train", "prose", n_tokens=2048, seed=1)
    _write_stream_domain(tmp_path / "synth" / "train", "synth_stream", n_tokens=2048, seed=2)
    _write_binpack_domain(tmp_path / "synth_16" / "train", "synth_bp", n_blocks=16, seq_len=seq_len)
    _write_paired_domain(tmp_path / "prontoqa_16" / "train", "prontoqa", n_blocks=16, seq_len=seq_len)
    _write_paired_domain(tmp_path / "prontoqa_16" / "train_easy", "prontoqa_easy", n_blocks=16, seq_len=seq_len)

    assert resolve_domain_dir(tmp_path, "synth", seq_len, prefer_binpack=False) == tmp_path / "synth"
    assert resolve_domain_dir(tmp_path, "synth", seq_len, prefer_binpack=True) == tmp_path / "synth_16"
    assert resolve_domain_dir(tmp_path, "prose", seq_len, prefer_binpack=True) == tmp_path / "prose"
    assert resolve_domain_dir(tmp_path, "prontoqa", seq_len, prefer_binpack=False) == tmp_path / "prontoqa_16"

    # Stream loader gets stream synth even when synth_16 exists
    stream_loader = MultiDomainDataLoader(
        tmp_path, seq_len=seq_len, micro_batch_size=2, global_batch_seqs=4,
        weights={"prose": 0.5, "synth": 0.5}, prefer_binpack=False,
    )
    assert stream_loader.streams["synth"].pack_mode == "stream"

    # Binpack-preferring loader gets synth_16 and prontoqa_16, and supports switch_domain_split
    bp_loader = MultiDomainDataLoader(
        tmp_path, seq_len=seq_len, micro_batch_size=2, global_batch_seqs=4,
        weights={"prose": 0.25, "synth": 0.25, "prontoqa": 0.5},
        split="train_easy",
        prefer_binpack=True,
    )
    assert bp_loader.streams["prose"].pack_mode == "stream"
    assert bp_loader.streams["synth"].pack_mode == "binpack"
    assert bp_loader.streams["prontoqa"].pack_mode == "binpack"
    bp_loader.switch_domain_split("prontoqa", "train")
    assert bp_loader.active_splits["prontoqa"] == "train"
    sb = bp_loader.next_step_batch(device="cpu")
    assert len(sb.microbatches) == 2


def test_paired_edit_mask_sidecar_and_on_the_fly_alignment(tmp_path: Path) -> None:
    """Verify input-aligned edit_mask matches across packed .edit.bin sidecars and legacy paired shards."""
    from shared.data import compute_pair_prompt_edits

    seq_len = 16
    stride = seq_len + 1
    # Doc 0: moved token 14 across unchanged [11, 12, 13], flipped answer (40 vs 41)
    # Doc 1: unequal prompt length + edited final prompt token (21 vs [22, 23]), flipped answer (50 vs 51)
    toks_a = np.array([10, 11, 12, 13, 14, 40, 1, 20, 21, 50, 1, 0, 0, 0, 0, 0, 0], dtype=np.uint16)
    roles_a = np.array([1, 1, 1, 1, 1, 2, 3, 1, 1, 2, 3, 0, 0, 0, 0, 0, 0], dtype=np.uint8)
    toks_b = np.array([10, 14, 11, 12, 13, 41, 1, 20, 22, 23, 51, 1, 0, 0, 0, 0, 0], dtype=np.uint16)
    roles_b = np.array([1, 1, 1, 1, 1, 2, 3, 1, 1, 1, 2, 3, 0, 0, 0, 0, 0], dtype=np.uint8)
    assert len(toks_a) == stride and len(toks_b) == stride

    ea0, eb0 = compute_pair_prompt_edits(toks_a[:7], roles_a[:7], toks_b[:7], roles_b[:7])
    ea1, eb1 = compute_pair_prompt_edits(toks_a[7:11], roles_a[7:11], toks_b[7:12], roles_b[7:12])
    edits_a = np.zeros(stride, dtype=np.uint8)
    edits_b = np.zeros(stride, dtype=np.uint8)
    edits_a[:7], edits_a[7:11] = ea0, ea1
    edits_b[:7], edits_b[7:12] = eb0, eb1

    def write_pool(root: Path, with_edit_sidecar: bool) -> None:
        base = root / "twins" / "train"
        for side, tk, rl, ed in (("twin_a", toks_a, roles_a, edits_a), ("twin_b", toks_b, roles_b, edits_b)):
            sdir = base / side
            sdir.mkdir(parents=True, exist_ok=True)
            np.tile(tk, 4).tofile(sdir / f"{side}_0000.bin")
            np.tile(rl, 4).tofile(sdir / f"{side}_0000.role.bin")
            shard_entry: dict[str, object] = {
                "file": f"{side}_0000.bin",
                "tokens": 4 * stride,
                "role_file": f"{side}_0000.role.bin",
            }
            if with_edit_sidecar:
                np.tile(ed, 4).tofile(sdir / f"{side}_0000.edit.bin")
                shard_entry["edit_file"] = f"{side}_0000.edit.bin"
            man = {
                "domain": side,
                "dtype": "uint16",
                "vocab_size": 256,
                "eos_id": 1,
                "pad_id": 0,
                "pack_mode": "binpack",
                "block_size": seq_len,
                "block_stride": stride,
                "has_roles": True,
                "has_edits": with_edit_sidecar,
                "total_tokens": 4 * stride,
                "total_docs": 8,
                "total_blocks": 4,
                "shards": [shard_entry],
            }
            (sdir / "manifest.json").write_text(json.dumps(man))
        (base / "paired_manifest.json").write_text(
            json.dumps(
                {
                    "domain": "twins",
                    "pack_mode": "binpack",
                    "block_size": seq_len,
                    "block_stride": stride,
                    "eos_id": 1,
                    "pad_id": 0,
                    "has_roles": True,
                    "has_edits": with_edit_sidecar,
                    "total_blocks": 4,
                    "twin_a": "twin_a",
                    "twin_b": "twin_b",
                }
            )
        )

    write_pool(tmp_path / "with_sidecar", True)
    write_pool(tmp_path / "legacy_no_sidecar", False)

    mb_sidecar = MultiDomainDataLoader(
        tmp_path / "with_sidecar", seq_len=seq_len, micro_batch_size=2, global_batch_seqs=2, weights={"twins": 1.0}
    ).next_step_batch(device="cpu").microbatches[0]
    mb_legacy = MultiDomainDataLoader(
        tmp_path / "legacy_no_sidecar", seq_len=seq_len, micro_batch_size=2, global_batch_seqs=2, weights={"twins": 1.0}
    ).next_step_batch(device="cpu").microbatches[0]

    assert mb_sidecar.edit_mask is not None and mb_legacy.edit_mask is not None
    assert torch.equal(mb_sidecar.edit_mask, mb_legacy.edit_mask)
    # Twin A: pos 4 (moved 14) and pos 8 (final prompt token 21 whose target role is ROLE_ANSWER!)
    assert mb_sidecar.edit_mask[0].nonzero(as_tuple=False).flatten().tolist() == [4, 8]
    assert int(mb_sidecar.roles[0, 8].item()) == ROLE_ANSWER
    # Twin B: pos 1 (moved 14) and pos 8, 9 (edited prompt tokens 22, 23; pos 9 has target role ROLE_ANSWER!)
    assert mb_sidecar.edit_mask[1].nonzero(as_tuple=False).flatten().tolist() == [1, 8, 9]
    assert int(mb_sidecar.roles[1, 9].item()) == ROLE_ANSWER
