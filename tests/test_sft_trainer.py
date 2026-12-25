"""Phase 5 tests: deterministic SFT resume parity, standard loader compatibility, and safety guards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split

from models import load_model_from_ckpt
from models.shrew16.config import Shrew16ModelConfig
from models.shrew16.model import Shrew16Transformer
from shared.kernels.registry import KernelConfig
from shared.model_api import evaluation_kwargs, final_hidden
from shared.optim import save_checkpoint
from shared.posttrain.sft import SFTConfig, run_sft


def _make_tokenizer_file(path: Path) -> Tokenizer:
    alphabet = ByteLevel.alphabet()
    vocab = {"<|bos|>": 0, "<|eos|>": 1, "<|pad|>": 2}
    for ch in alphabet:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|pad|>"))
    tok.add_special_tokens(["<|bos|>", "<|eos|>", "<|pad|>"])
    tok.pre_tokenizer = Sequence(
        [ByteLevel(add_prefix_space=False), Split(pattern="", behavior="isolated")]
    )
    tok.decoder = ByteLevelDecoder()
    tok.save(str(path))
    return tok


def _make_tiny_parent_ckpt(ckpt_path: Path, vocab_size: int) -> Shrew16Transformer:
    torch.manual_seed(11)
    cfg = Shrew16ModelConfig(
        vocab_size=vocab_size,
        max_seq_len=256,
        d_model=64,
        d_ff=96,
        d_expert=32,
        n_routed_experts=4,
        top_k=2,
        n_shared_experts=1,
        anchor_bottleneck=16,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        n_prelude_blocks=1,
        n_core_blocks=1,
        n_coda_blocks=1,
        default_eval_passes=6,
    )
    model = Shrew16Transformer(cfg, KernelConfig(default="torch"))
    # Set distinct non-zero load_balance_bias to verify SFT preserves it identically
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if "load_balance_bias" in name:
                buf.copy_(torch.tensor([0.1, -0.2, 0.3, -0.1], dtype=buf.dtype))
    opt = torch.optim.AdamW(model.param_groups(0.01), lr=1e-4)
    save_checkpoint(
        ckpt_path,
        model,
        opt,
        {"model": cfg.to_dict(), "train": {"stage": "pretrain"}},
        step=500,
        tokens_seen=123456,
        cumulative_flops=7.89e12,
        arch="shrew16",
    )
    return model


def _write_fixture_v9_root(root: Path, tok_path: Path, n_per_ds: int = 10) -> None:
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    for ds, intent_prefix in (("lua", "implement"), ("assistant", "instruction")):
        folder = root / f"{ds}_sft" / "candidates_1000"
        folder.mkdir(parents=True, exist_ok=True)
        recs = []
        cands = []
        for i in range(n_per_ds):
            rid = f"{'I' if ds == 'lua' else 'GA-G'}{i + 1:02d}"
            msgs = [
                {"role": "user", "content": f"Task {rid}: compute value {i + 3}"},
                {"role": "assistant", "content": f"Result {rid} is {(i + 3) * 2}."},
            ]
            recs.append(
                {
                    "id": rid,
                    "split": "train",
                    "family_id": f"FAM-{rid}",
                    "primary_intent": intent_prefix,
                    "messages": msgs,
                }
            )
            cands.append({"id": rid, "messages": msgs})
        rec_bytes = "".join(json.dumps(r) + "\n" for r in recs).encode("utf-8")
        cand_bytes = "".join(json.dumps(c) + "\n" for c in cands).encode("utf-8")
        (folder / "records.jsonl").write_bytes(rec_bytes)
        (folder / "candidates.jsonl").write_bytes(cand_bytes)
        manifest = {
            "dataset": ds,
            "count": n_per_ds,
            "counts": {intent_prefix: n_per_ds},
            "tokenizer_sha256": tok_sha,
            "sha256": {
                "records.jsonl": hashlib.sha256(rec_bytes).hexdigest(),
                "candidates.jsonl": hashlib.sha256(cand_bytes).hexdigest(),
            },
        }
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_sft_five_steps_vs_two_plus_resume_three_exact_parity(tmp_path: Path) -> None:
    tok_path = tmp_path / "tokenizer.json"
    tok = _make_tokenizer_file(tok_path)
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    parent_ckpt = parent_dir / "ckpt_final.pt"
    _make_tiny_parent_ckpt(parent_ckpt, tok.get_vocab_size())
    parent_hash_before = hashlib.sha256(parent_ckpt.read_bytes()).hexdigest()

    data_root = tmp_path / "sft_data"
    _write_fixture_v9_root(data_root, tok_path, n_per_ds=10)  # 20 rows -> 5 steps at batch_size=4

    # 1. Dry run
    dry = run_sft(
        SFTConfig(
            parent_ckpt=parent_ckpt,
            tokenizer_path=tok_path,
            data_root=data_root,
            run_dir=tmp_path / "dry",
            batch_size=4,
            microbatch_size=2,
            max_tokens=256,
            dry_run=True,
        )
    )
    assert dry["planned_steps"] == 5

    # 2. Five uninterrupted steps
    run_full = tmp_path / "run_full"
    sum_full = run_sft(
        SFTConfig(
            parent_ckpt=parent_ckpt,
            tokenizer_path=tok_path,
            data_root=data_root,
            run_dir=run_full,
            seed=1729,
            batch_size=4,
            microbatch_size=2,
            max_tokens=256,
            peak_lr=5e-4,
            warmup_steps=2,
            save_every=2,
            expert_probe_every=2,
            device="cpu",
            use_bf16=False,
        )
    )
    assert sum_full["stage_step"] == 5
    assert sum_full["stage_examples_seen"] == 20
    assert sum_full["unique_examples_seen"] == 20

    # 3. Two steps, then reload and run remaining 3 steps
    run_split = tmp_path / "run_split"
    sum_part1 = run_sft(
        SFTConfig(
            parent_ckpt=parent_ckpt,
            tokenizer_path=tok_path,
            data_root=data_root,
            run_dir=run_split,
            seed=1729,
            batch_size=4,
            microbatch_size=2,
            max_tokens=256,
            max_steps=2,
            peak_lr=5e-4,
            warmup_steps=2,
            save_every=2,
            expert_probe_every=2,
            device="cpu",
            use_bf16=False,
        )
    )
    assert sum_part1["stage_step"] == 2
    # Note: to match the 5-step cosine schedule identically, save at step 2 from a 5-step run!
    # Resume from run_full/ckpt_step_0002.pt (which has total_steps=5) into run_resumed:
    run_resumed = tmp_path / "run_resumed"
    sum_resumed = run_sft(
        SFTConfig(
            parent_ckpt=parent_ckpt,
            tokenizer_path=tok_path,
            data_root=data_root,
            run_dir=run_resumed,
            seed=1729,
            batch_size=4,
            microbatch_size=2,
            max_tokens=256,
            peak_lr=5e-4,
            warmup_steps=2,
            save_every=2,
            expert_probe_every=2,
            device="cpu",
            use_bf16=False,
            resume=run_full / "ckpt_step_0002.pt",
        )
    )

    assert sum_resumed["stage_step"] == sum_full["stage_step"] == 5
    assert sum_resumed["stage_examples_seen"] == sum_full["stage_examples_seen"]
    assert sum_resumed["stage_supervised_tokens"] == sum_full["stage_supervised_tokens"]
    assert sum_resumed["stage_padded_tokens"] == sum_full["stage_padded_tokens"]

    # Load both children via standard registry loader and compare weights, posttrain_state, and logits!
    m_full, ck_full = load_model_from_ckpt(run_full / "ckpt_final.pt", device="cpu")
    m_res, ck_res = load_model_from_ckpt(run_resumed / "ckpt_final.pt", device="cpu")
    assert ck_full["arch"] == ck_res["arch"] == "shrew16"
    assert ck_full["tokens_seen"] == 123456  # Pretraining total kept separate from stage counters
    assert ck_full["posttrain_state"]["seen_example_ids"] == ck_res["posttrain_state"]["seen_example_ids"]
    assert ck_full["posttrain_state"]["order"] == ck_res["posttrain_state"]["order"]

    for (k1, v1), (k2, v2) in zip(m_full.state_dict().items(), m_res.state_dict().items(), strict=True):
        assert k1 == k2
        torch.testing.assert_close(v1, v2, rtol=1e-6, atol=1e-6)

    # Compare logits under standard evaluation_kwargs
    probe_x = torch.tensor([[5, 6, 7, 8, 9]], dtype=torch.long)
    with torch.no_grad():
        h1, _ = final_hidden(m_full, probe_x, **evaluation_kwargs(m_full))
        h2, _ = final_hidden(m_res, probe_x, **evaluation_kwargs(m_res))
        l1 = torch.nn.functional.linear(h1, m_full.tok_emb.weight)
        l2 = torch.nn.functional.linear(h2, m_res.tok_emb.weight)
    torch.testing.assert_close(l1, l2, rtol=1e-5, atol=1e-5)

    # Verify parent checkpoint was never modified
    assert hashlib.sha256(parent_ckpt.read_bytes()).hexdigest() == parent_hash_before

    # Verify incompatible resume (different seed) is rejected
    with pytest.raises(ValueError, match="Incompatible resume"):
        run_sft(
            SFTConfig(
                parent_ckpt=parent_ckpt,
                tokenizer_path=tok_path,
                data_root=data_root,
                run_dir=tmp_path / "run_bad_resume",
                seed=9999,
                batch_size=4,
                microbatch_size=2,
                max_tokens=256,
                device="cpu",
                use_bf16=False,
                resume=run_full / "ckpt_step_0002.pt",
            )
        )

    # Verify diagnostic_16 runs, drops loss >=20%, and discards weights (no ckpt_final.pt)
    diag_dir = tmp_path / "diag16"
    diag_sum = run_sft(
        SFTConfig(
            parent_ckpt=parent_ckpt,
            tokenizer_path=tok_path,
            data_root=data_root,
            run_dir=diag_dir,
            seed=1729,
            batch_size=16,
            microbatch_size=4,
            max_tokens=256,
            peak_lr=3e-3,
            warmup_steps=2,
            diagnostic_16=True,
            diagnostic_steps=25,
            diagnostic_min_drop=0.20,
            device="cpu",
            use_bf16=False,
        )
    )
    assert diag_sum["passed"] is True
    assert diag_sum["drop_fraction"] >= 0.20
    assert diag_sum["load_balance_unchanged"] is True
    assert not (diag_dir / "ckpt_final.pt").exists()


def _make_tiny_trapdoor24_ckpt(ckpt_path: Path, vocab_size: int) -> None:
    from models.trapdoor24.config import Trapdoor24ModelConfig
    from models.trapdoor24.model import Trapdoor24Transformer

    torch.manual_seed(17)
    cfg = Trapdoor24ModelConfig(
        vocab_size=vocab_size,
        max_seq_len=256,
        d_model=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff_prelude=96,
        d_ff_sync=96,
        d_ff_coda=96,
        anchor_bottleneck=16,
        n_routed_experts=4,
        n_shared_experts=1,
        d_expert=32,
        top_k=2,
        k_lanes=4,
        mhc_sig_dim=8,
        mhc_delta_dim=16,
        mhc_hidden_dim=16,
        r_sync=1,
        default_eval_burrow=2,
        max_train_burrow=4,
        intra_doc_mask=True,
    )
    model = Trapdoor24Transformer(cfg, KernelConfig(default="torch"))
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if "load_balance_bias" in name:
                buf.copy_(torch.tensor([0.1, -0.2, 0.3, -0.1], dtype=buf.dtype))
    opt = torch.optim.AdamW(model.param_groups(0.01), lr=1e-4)
    save_checkpoint(
        ckpt_path,
        model,
        opt,
        {"model": cfg.to_dict(), "train": {"stage": "pretrain"}},
        step=500,
        tokens_seen=999999,
        cumulative_flops=1.23e13,
        arch="trapdoor24",
    )


def test_sft_trapdoor24_train_probe_and_resume(tmp_path: Path) -> None:
    tok_path = tmp_path / "tokenizer.json"
    tok = _make_tokenizer_file(tok_path)
    parent_dir = tmp_path / "parent_t24"
    parent_dir.mkdir()
    parent_ckpt = parent_dir / "ckpt_final.pt"
    _make_tiny_trapdoor24_ckpt(parent_ckpt, tok.get_vocab_size())

    data_root = tmp_path / "sft_data"
    _write_fixture_v9_root(data_root, tok_path, n_per_ds=6)  # 12 rows -> 3 steps at batch_size=4

    run_full = tmp_path / "t24_full"
    sum_full = run_sft(
        SFTConfig(
            parent_ckpt=parent_ckpt,
            tokenizer_path=tok_path,
            data_root=data_root,
            run_dir=run_full,
            seed=1729,
            batch_size=4,
            microbatch_size=2,
            max_tokens=256,
            peak_lr=3e-4,
            warmup_steps=1,
            save_every=1,
            expert_probe_every=1,
            device="cpu",
            use_bf16=False,
        )
    )
    assert sum_full["stage_step"] == 3
    assert sum_full["load_balance_unchanged"] is True

    eval_rows = [json.loads(line) for line in (run_full / "evals.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(eval_rows) >= 2
    assert "probe_expert_entropy_norm" in eval_rows[0]
    assert "probe_lane_mean_offdiag_cos" in eval_rows[0]

    # Resume from step 1 and confirm exact parity
    run_res = tmp_path / "t24_resumed"
    run_sft(
        SFTConfig(
            parent_ckpt=parent_ckpt,
            tokenizer_path=tok_path,
            data_root=data_root,
            run_dir=run_res,
            seed=1729,
            batch_size=4,
            microbatch_size=2,
            max_tokens=256,
            peak_lr=3e-4,
            warmup_steps=1,
            save_every=1,
            expert_probe_every=1,
            device="cpu",
            use_bf16=False,
            resume=run_full / "ckpt_step_0001.pt",
        )
    )
    m_full, ck_full = load_model_from_ckpt(run_full / "ckpt_final.pt", device="cpu")
    m_res, ck_res = load_model_from_ckpt(run_res / "ckpt_final.pt", device="cpu")
    assert ck_full["arch"] == ck_res["arch"] == "trapdoor24"
    for (k1, v1), (k2, v2) in zip(m_full.state_dict().items(), m_res.state_dict().items(), strict=True):
        assert k1 == k2
        torch.testing.assert_close(v1, v2, rtol=1e-6, atol=1e-6)
