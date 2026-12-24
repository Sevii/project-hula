"""Phase 3 tests: masked chunked CE fix, SFT rendering, contracts, and whole-step loss parity."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import ByteLevel

from shared.kernels.torch_ops import cross_entropy_torch
from shared.posttrain.contracts import ConversationRecord, load_sft_bundles
from shared.posttrain.datasets import (
    SFTDataset,
    audit_v9_dataset,
    make_step_batch,
    supervised_cross_entropy_sum,
)
from shared.posttrain.format import (
    collate_sft_batch,
    render_conversation,
    special_token_ids,
)


def _make_byte_tokenizer() -> Tokenizer:
    """Tiny lossless byte-level tokenizer with <|bos|>, <|eos|>, <|pad|> for CPU tests."""
    # Use byte-level alphabet so every ASCII char round-trips exactly.
    alphabet = ByteLevel.alphabet()
    vocab = {"<|bos|>": 0, "<|eos|>": 1, "<|pad|>": 2}
    for ch in alphabet:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|pad|>"))
    tok.add_special_tokens(["<|bos|>", "<|eos|>", "<|pad|>"])
    # Character-level splitting after ByteLevel encoding
    from tokenizers import pre_tokenizers

    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            ByteLevel(add_prefix_space=False),
            pre_tokenizers.Split(pattern="", behavior="isolated"),
        ]
    )
    tok.decoder = ByteLevelDecoder()
    return tok


def _load_test_tokenizer() -> Tokenizer:
    real_path = Path("data/lua_sft/tokenizer.json")
    if real_path.is_file():
        return Tokenizer.from_file(str(real_path))
    return _make_byte_tokenizer()


def test_cross_entropy_torch_uniform_4096_vs_4097() -> None:
    """1,024 valid targets with uniform 4-class logits must yield ~ln(4)=1.386294 for 4,096 and 4,097."""
    expected = math.log(4.0)
    weight = torch.zeros(4, 8, dtype=torch.float32)
    for n_pos in (4096, 4097):
        hidden = torch.randn(1, n_pos, 8, dtype=torch.float32)
        targets = torch.full((1, n_pos), -100, dtype=torch.long)
        targets[0, :1024] = torch.arange(1024) % 4
        loss = cross_entropy_torch(hidden, weight, targets, chunk_tokens=4096)
        assert math.isclose(float(loss.item()), expected, rel_tol=1e-5, abs_tol=1e-5), (
            f"n_pos={n_pos}: got {loss.item()}, expected {expected}"
        )


def test_cross_entropy_torch_unmasked_and_fully_masked_chunk_parity() -> None:
    torch.manual_seed(42)
    hidden = torch.randn(3, 17, 12, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(19, 12, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, 19, (3, 17))

    # 1. Unmasked pretraining parity across chunk sizes
    ref = F.cross_entropy(F.linear(hidden.reshape(-1, 12), weight).float(), targets.reshape(-1))
    chunked = cross_entropy_torch(hidden, weight, targets, chunk_tokens=8)
    torch.testing.assert_close(chunked, ref, rtol=1e-5, atol=1e-5)

    # 2. Masked with a completely masked middle chunk
    masked_t = targets.clone()
    masked_t[0, :] = -100  # 17 positions masked -> spans >2 chunks of size 8
    masked_t[1, :5] = -100
    ref_m = F.cross_entropy(F.linear(hidden.reshape(-1, 12), weight).float(), masked_t.reshape(-1))
    chunked_m = cross_entropy_torch(hidden, weight, masked_t, chunk_tokens=8)
    torch.testing.assert_close(chunked_m, ref_m, rtol=1e-5, atol=1e-5)

    g_ref_h, g_ref_w = torch.autograd.grad(ref_m, (hidden, weight), retain_graph=True)
    g_chk_h, g_chk_w = torch.autograd.grad(chunked_m, (hidden, weight))
    torch.testing.assert_close(g_chk_h, g_ref_h, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_chk_w, g_ref_w, rtol=1e-5, atol=1e-5)

    # 3. All-ignored targets yield NaN just like PyTorch mean CE
    all_ignored = torch.full_like(targets, -100)
    assert torch.isnan(cross_entropy_torch(hidden, weight, all_ignored, chunk_tokens=8))


def test_render_conversation_p01_blank_lines_and_ga_m07_multiturn() -> None:
    tok = _load_test_tokenizer()
    eos_id, pad_id, _, _ = special_token_ids(tok)

    # P01-style leading and trailing blank lines preserved verbatim
    p01_answer = "\n0\n0\n"
    p01 = render_conversation(
        "P01",
        [
            {"role": "user", "content": "Print lines:\n```lua\nprint(0 and \"\")\n```"},
            {"role": "assistant", "content": p01_answer},
        ],
        tok,
        dataset="lua",
        primary_intent="predict",
        family_id="P01",
    )
    assert p01.labels[: len(p01.prompt_ids) - 1] == [-100] * (len(p01.prompt_ids) - 1)
    assert p01.labels[len(p01.prompt_ids) - 1] == p01.answer_ids[0]
    assert p01.labels[-1] == eos_id
    assert p01.labels.count(eos_id) == 1
    assert tok.decode(p01.answer_ids, skip_special_tokens=False) == p01_answer
    assert p01.input_ids[len(p01.prompt_ids) - 1] == p01.prompt_ids[-1]
    assert p01.input_ids[-1] == p01.answer_ids[-1]

    # GA-M07-style multi-turn: first assistant turn is strictly masked (-100)
    m07 = render_conversation(
        "GA-M07",
        [
            {"role": "user", "content": "I have 35 minutes. 10+15+8?"},
            {"role": "assistant", "content": "33 minutes. 2 minutes to spare."},
            {"role": "user", "content": "Dryer now takes 20 minutes. How late?"},
            {"role": "assistant", "content": "38 minutes total, 3 minutes late."},
        ],
        tok,
        dataset="assistant",
        primary_intent="multi_turn",
        family_id="GA-M07",
    )
    supervised_slice = [t for t in m07.labels if t != -100]
    assert supervised_slice == m07.answer_ids + [eos_id]
    assert "2 minutes to spare" not in tok.decode(supervised_slice[:-1], skip_special_tokens=False)
    assert tok.decode(supervised_slice[:-1], skip_special_tokens=False) == "38 minutes total, 3 minutes late."

    # Collating with extra right padding adds only PAD inputs and -100 labels
    mb = collate_sft_batch([p01, m07], pad_id=pad_id, pad_to_length=max(len(p01.input_ids), len(m07.input_ids)) + 7)
    assert mb.input_ids.shape[1] == max(len(p01.input_ids), len(m07.input_ids)) + 7
    assert (mb.input_ids[0, len(p01.input_ids) :] == pad_id).all()
    assert (mb.labels[0, len(p01.labels) :] == -100).all()
    assert int((mb.labels != -100).sum().item()) == p01.supervised_tokens + m07.supervised_tokens


def test_render_rejects_empty_control_tokens_and_overlength() -> None:
    tok = _load_test_tokenizer()

    with pytest.raises(ValueError, match="BAD-EMPTY"):
        render_conversation(
            "BAD-EMPTY",
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "   "}],
            tok,
        )

    for bad_text in ("hello <|eos|> world", "secret <think>plan</think>", "null\x00byte"):
        with pytest.raises(ValueError, match="BAD-CTRL"):
            render_conversation(
                "BAD-CTRL",
                [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": bad_text}],
                tok,
            )

    with pytest.raises(ValueError, match="BAD-LONG"):
        render_conversation(
            "BAD-LONG",
            [{"role": "user", "content": "word " * 80}, {"role": "assistant", "content": "reply " * 80}],
            tok,
            max_tokens=32,
        )


def test_supervised_loss_and_grad_parity_across_microbatches_and_padding() -> None:
    """Compare supervised chunked CE against dense FP32 reference across microbatching, padding, and short batches."""
    tok = _load_test_tokenizer()
    records = [
        ConversationRecord(
            id=f"EX-{i}",
            dataset="lua" if i % 2 == 0 else "assistant",
            primary_intent="implement" if i % 2 == 0 else "instruction",
            family_id=f"FAM-{i}",
            messages=[
                {"role": "user", "content": f"Prompt {i} " + ("detail " * (i + 1))},
                {"role": "assistant", "content": f"Answer {i} " + ("token " * ((i * 5) + 1))},
            ],
        )
        for i in range(5)  # 5 items -> tests unequal lengths AND short final batch (batch_size=3 -> 3 then 2)
    ]
    ds = SFTDataset.from_records(records, tok)
    vocab_size = tok.get_vocab_size()
    dim = 16

    torch.manual_seed(123)
    base_emb = torch.randn(vocab_size, dim, dtype=torch.float32)
    base_proj = torch.randn(dim, dim, dtype=torch.float32)

    def run_step(step_examples_order: list[int], batch_size: int, microbatch_size: int, pad_extra: int, chunk: int):
        emb = base_emb.clone().detach().requires_grad_(True)
        proj = base_proj.clone().detach().requires_grad_(True)
        step_batch, next_cur = make_step_batch(
            ds.examples,
            step_examples_order,
            step_index=0,
            cursor=0,
            batch_size=batch_size,
            microbatch_size=microbatch_size,
            pad_id=ds.pad_id,
            pad_to_length=(max(len(ds.examples[i].input_ids) for i in step_examples_order[:batch_size]) + pad_extra)
            if pad_extra > 0
            else None,
        )
        loss_accum = 0.0
        for mb in step_batch.microbatches:
            h = F.embedding(mb.input_ids, emb) @ proj
            loss_sum, count = supervised_cross_entropy_sum(h, emb, mb.labels, chunk_tokens=chunk)
            assert count == mb.supervised_tokens
            scaled = loss_sum / float(step_batch.total_supervised_tokens)
            scaled.backward()
            loss_accum += float(scaled.detach().item())
        return loss_accum, emb.grad.clone(), proj.grad.clone(), next_cur

    def dense_reference(indices: list[int]):
        emb = base_emb.clone().detach().requires_grad_(True)
        proj = base_proj.clone().detach().requires_grad_(True)
        mb = collate_sft_batch([ds.examples[i] for i in indices], pad_id=ds.pad_id)
        h = F.embedding(mb.input_ids, emb) @ proj
        logits = F.linear(h, emb).float()
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), mb.labels.reshape(-1), ignore_index=-100)
        loss.backward()
        return float(loss.detach().item()), emb.grad.clone(), proj.grad.clone()

    order = [0, 1, 2, 3, 4]
    # Full 4-item step: compare microbatch 1, 2, 4, extra right padding (+13), and small chunk_tokens=3
    ref_loss, ref_g_emb, ref_g_proj = dense_reference(order[:4])
    for mb_size in (1, 2, 4):
        for pad_extra in (0, 13):
            loss_val, g_emb, g_proj, next_cur = run_step(order, batch_size=4, microbatch_size=mb_size, pad_extra=pad_extra, chunk=3)
            assert next_cur == 4
            assert math.isclose(loss_val, ref_loss, rel_tol=1e-5, abs_tol=1e-5)
            torch.testing.assert_close(g_emb, ref_g_emb, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(g_proj, ref_g_proj, rtol=1e-5, atol=1e-5)

    # Short final batch: cursor=3, batch_size=4 -> only 2 items remain [3, 4]
    ref_short_loss, ref_short_emb, ref_short_proj = dense_reference(order[3:])
    step_short, next_cur = make_step_batch(
        ds.examples, order, step_index=1, cursor=3, batch_size=4, microbatch_size=1, pad_id=ds.pad_id
    )
    assert next_cur == 5
    assert step_short.example_ids == ["EX-3", "EX-4"]
    emb = base_emb.clone().detach().requires_grad_(True)
    proj = base_proj.clone().detach().requires_grad_(True)
    short_loss = 0.0
    for mb in step_short.microbatches:
        h = F.embedding(mb.input_ids, emb) @ proj
        ls, _ = supervised_cross_entropy_sum(h, emb, mb.labels, chunk_tokens=4)
        scaled = ls / float(step_short.total_supervised_tokens)
        scaled.backward()
        short_loss += float(scaled.detach().item())
    assert math.isclose(short_loss, ref_short_loss, rel_tol=1e-5, abs_tol=1e-5)
    torch.testing.assert_close(emb.grad, ref_short_emb, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(proj.grad, ref_short_proj, rtol=1e-5, atol=1e-5)

    # Fully masked microbatch returns 0 sum & finite zero grad without error
    h_zero = torch.randn(2, 5, dim, requires_grad=True)
    w_zero = torch.randn(vocab_size, dim, requires_grad=True)
    all_masked = torch.full((2, 5), -100, dtype=torch.long)
    z_loss, z_count = supervised_cross_entropy_sum(h_zero, w_zero, all_masked)
    assert z_count == 0
    assert float(z_loss.item()) == 0.0
    z_loss.backward()
    assert torch.all(h_zero.grad == 0)


def test_contracts_verify_hashes_splits_ids_and_exclusions(tmp_path: Path) -> None:
    def write_bundle(
        folder: Path,
        dataset: str,
        rows: list[dict],
        *,
        extra_cand_key: bool = False,
        corrupt_hash: bool = False,
    ) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        rec_bytes = "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")
        cands = [
            ({"id": r["id"], "messages": r["messages"], "leaked": 1} if extra_cand_key else {"id": r["id"], "messages": r["messages"]})
            for r in rows
        ]
        cand_bytes = "".join(json.dumps(c) + "\n" for c in cands).encode("utf-8")
        (folder / "records.jsonl").write_bytes(rec_bytes)
        (folder / "candidates.jsonl").write_bytes(cand_bytes)
        cand_sha = hashlib.sha256(cand_bytes).hexdigest()
        if corrupt_hash:
            cand_sha = "0" * 64
        manifest = {
            "dataset": dataset,
            "count": len(rows),
            "counts": {rows[0]["primary_intent"]: len(rows)},
            "sha256": {
                "records.jsonl": hashlib.sha256(rec_bytes).hexdigest(),
                "candidates.jsonl": cand_sha,
            },
        }
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    good_row = {
        "id": "I01",
        "split": "train",
        "family_id": "FAM-1",
        "primary_intent": "implement",
        "messages": [{"role": "user", "content": "Add"}, {"role": "assistant", "content": "function a() end"}],
    }
    write_bundle(tmp_path / "good", "lua", [good_row])
    loaded = load_sft_bundles([("lua", tmp_path / "good")])
    assert len(loaded.rows) == 1

    # Excluded family rejected
    with pytest.raises(ValueError, match="excluded family"):
        load_sft_bundles([("lua", tmp_path / "good")], excluded_families={("lua", "FAM-1")})

    # Corrupt hash rejected
    write_bundle(tmp_path / "bad_hash", "lua", [good_row], corrupt_hash=True)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_sft_bundles([("lua", tmp_path / "bad_hash")])

    # Extra key in candidates.jsonl rejected
    write_bundle(tmp_path / "leaked", "lua", [good_row], extra_cand_key=True)
    with pytest.raises(ValueError, match="unexpected keys"):
        load_sft_bundles([("lua", tmp_path / "leaked")])

    # Non-train split rejected
    bad_split = dict(good_row, split="test")
    write_bundle(tmp_path / "bad_split", "lua", [bad_split])
    with pytest.raises(ValueError, match="expected 'train'"):
        load_sft_bundles([("lua", tmp_path / "bad_split")])


@pytest.mark.skipif(
    not (Path("data/sft_reviewed_v9/lua_sft/candidates_1000/manifest.json").is_file() and Path("data/lua_sft/tokenizer.json").is_file()),
    reason="Reviewed v9 SFT data or tokenizer not present on this host",
)
def test_full_v9_dataset_audit_exact_counts() -> None:
    """Full-v9 audit matching SHREW16_SFT_EVAL_PLAN.md Section 3 table exactly."""
    summary = audit_v9_dataset(Path("data/sft_reviewed_v9"), Path("data/lua_sft/tokenizer.json"))
    assert summary["conversations"] == 2000
    assert summary["rendered_tokens"] == 381841
    assert summary["supervised_tokens"] == 169068
    assert summary["longest"] == 721

    assert summary["by_dataset"]["lua"] == {
        "conversations": 1000,
        "rendered_tokens": 217992,
        "supervised_tokens": 98752,
        "longest": 652,
    }
    assert summary["by_dataset"]["assistant"] == {
        "conversations": 1000,
        "rendered_tokens": 163849,
        "supervised_tokens": 70316,
        "longest": 721,
    }

    # Verify real P01 and GA-M07 rows from v9
    ds = SFTDataset.from_v9_root(Path("data/sft_reviewed_v9"), Path("data/lua_sft/tokenizer.json"))
    tok = Tokenizer.from_file("data/lua_sft/tokenizer.json")
    p01 = ds.by_id["P01"]
    assert tok.decode(p01.answer_ids, skip_special_tokens=False) == "\n0\n0\n"
    assert p01.supervised_tokens == 6

    m07 = ds.by_id["GA-M07"]
    assert m07.supervised_tokens == 39
    assert len(m07.prompt_ids) == 112
    assert m07.labels[:111] == [-100] * 111
    assert m07.labels[111:] == m07.target_ids
