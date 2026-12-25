"""Unit tests for Trapdoor Spider Stage 2 iCoT data builder and progressive step-dropping trainer."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from models.trapdoor24.config import Trapdoor24ModelConfig, Trapdoor24TrainConfig
from models.trapdoor24.icot import (
    Trapdoor24ICoTConfig,
    collate_icot_batch,
    paraphrase_prontoqa_prompt,
    run_icot,
    sample_drop_steps,
)
from models.trapdoor24.model import Trapdoor24Transformer
from scripts.prepare_icot_data import (
    extract_prontoqa_state,
    gen_pointer_chasing_with_trace,
    render_icot_target,
)
from shared.optim import save_checkpoint


def _make_tiny_tokenizer(path: Path) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    trainer = trainers.BpeTrainer(
        vocab_size=256,
        special_tokens=["<|pad|>", "<|eos|>", "<|unk|>"],
    )
    corpus = [
        "Max is a worpus. Every worpus is a jompus. Every jompus is not hot.",
        "True or false: Max is not hot. Answer: worpus -> jompus -> not hot | True False",
        "PTR: n001>n002; n002>n003; n003>n004; | START=n001 HOPS=3 = n002 -> n003 | n004",
    ]
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.save(str(path))
    return tok


def test_paraphrase_templates_disjoint_from_sealed_evals():
    prompt = "Every worpus is a jompus. Every ompus is not hot. Max is a worpus.\nTrue or false: Max is not hot.\nAnswer:"
    outs = [paraphrase_prontoqa_prompt(prompt, i) for i in range(5)]
    assert outs[0] == prompt
    assert len(set(outs)) == 5
    for idx, s in enumerate(outs):
        assert "Max is a worpus." in s
        assert "True or false: Max is not hot.\nAnswer:" in s
        # Strictly disjoint from sealed dev (`Each `) and sealed test_in_range/test_depth (`If someone `)
        assert "Each " not in s
        assert "If someone " not in s
        assert "then they are" not in s
        if idx > 0:
            assert "Every " not in s
    assert "an ompus" in outs[2]  # Correct indefinite article on vowel-initial noun


def test_extract_state_and_render_icot_zero_cot_parity():
    assert extract_prontoqa_state("Max is a worpus.") == "worpus"
    assert extract_prontoqa_state("Eli is an ompus.") == "ompus"
    assert extract_prontoqa_state("Max is not hot.") == "not hot"
    assert extract_prontoqa_state("Polly is liquid.") == "liquid"

    trace = ["worpus", "jompus", "not hot"]
    assert render_icot_target(trace, " True", 0) == (" worpus -> jompus -> not hot |", " True")
    assert render_icot_target(trace, " True", 1) == (" jompus -> not hot |", " True")
    assert render_icot_target(trace, " True", 2) == (" not hot |", " True")
    # Exact zero-CoT parity when all trace steps are dropped!
    assert render_icot_target(trace, " True", 3) == ("", " True")
    assert render_icot_target(trace, " True", 99) == ("", " True")


def test_pointer_chasing_trace_matches_hula_synth_format():
    rng = random.Random(42)
    rec = gen_pointer_chasing_with_trace(rng, hops=4, target_tokens=128)
    assert rec["prompt"].startswith("PTR: ")
    assert "HOPS=4 =" in rec["prompt"]
    assert len(rec["trace"]) == 3
    assert rec["answer"].startswith(" n")
    # Follow edges explicitly to verify trace & answer are 100% exact!
    edge_map: dict[str, str] = {}
    body = rec["prompt"].split("PTR:", 1)[1].split(" | ", 1)[0]
    for part in body.split(";"):
        p = part.strip()
        if ">" in p:
            u, v = p.split(">", 1)
            assert u != v, "Self-loop detected!"
            edge_map[u] = v
    cur = rec["prompt"].split("START=", 1)[1].split(" ", 1)[0]
    expected_nodes = []
    for _ in range(4):
        cur = edge_map[cur]
        expected_nodes.append(cur)
    assert expected_nodes[:-1] == rec["trace"]
    assert expected_nodes[-1] == rec["answer"].strip()


def test_collate_prompt_masking_and_answer_trigger_alignment(tmp_path: Path):
    tok = _make_tiny_tokenizer(tmp_path / "tok.json")
    eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")
    assert eos_id is not None and pad_id is not None

    prompt = "Max is a worpus. Answer:"
    trace = ["worpus", "not hot"]
    ans = " True"
    xs, ys, ws, vm, starts, lens = collate_icot_batch(
        tok,
        [(prompt, trace, ans, 0), (prompt, trace, ans, 2)],
        max_len=64,
        eos_id=eos_id,
        pad_id=pad_id,
        w_trace=1.0,
        w_answer=4.0,
        w_eos=1.0,
        device=torch.device("cpu"),
    )
    # Prompt tokens must have weight 0.0 and valid=False
    p_len = len(tok.encode(prompt, add_special_tokens=False).ids)
    assert float(ws[0, : p_len - 1].sum()) == 0.0
    assert float(ws[1, : p_len - 1].sum()) == 0.0
    # Answer trigger index predicts the exact first answer token for both d=0 and d=2!
    ans_first = tok.encode(ans, add_special_tokens=False).ids[0]
    assert int(ys[0, starts[0]]) == ans_first
    assert int(ys[1, starts[1]]) == ans_first
    assert float(ws[0, starts[0]]) == 4.0
    assert float(ws[1, starts[1]]) == 4.0
    assert starts[1] == p_len - 1  # Zero-CoT triggers right on `Answer:`!
    assert lens[0] == lens[1]


def test_stage2_icot_end_to_end_cpu_smoke(tmp_path: Path):
    tok_path = tmp_path / "tok.json"
    tok = _make_tiny_tokenizer(tok_path)
    vsize = tok.get_vocab_size()

    mcfg = Trapdoor24ModelConfig(
        vocab_size=vsize,
        d_model=64,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff_prelude=128,
        d_ff_sync=128,
        d_ff_coda=128,
        n_routed_experts=4,
        d_expert=32,
        r_sync=2,
        default_eval_burrow=2,
        max_train_burrow=4,
        max_seq_len=128,
    )
    model = Trapdoor24Transformer(mcfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "init.pt"
    save_checkpoint(ckpt_path, model, opt, Trapdoor24TrainConfig(model=mcfg), 10, 1000, 1e6, arch="trapdoor24")

    # Minimal iCoT JSONL directory
    icot_dir = tmp_path / "icot_data"
    icot_dir.mkdir()
    pair = {
        "pair_id": "p0",
        "family_id": "f0",
        "hops": 2,
        "a": {"prompt": "Max is a worpus. Answer:", "trace": ["worpus", "jompus", "not hot"], "answer": " True"},
        "b": {"prompt": "Max is a worpus. Answer:", "trace": ["worpus", "jompus", "hot"], "answer": " False"},
    }
    (icot_dir / "prontoqa_train_pairs.jsonl").write_text("\n".join(json.dumps(pair) for _ in range(8)) + "\n")
    (icot_dir / "prontoqa_dev_pairs.jsonl").write_text(json.dumps(pair) + "\n")
    ptr = {"hops": 3, "prompt": "PTR: n001>n002; n002>n003; n003>n004; | START=n001 HOPS=3 =", "trace": ["n002", "n003"], "answer": " n004"}
    (icot_dir / "pointer_train.jsonl").write_text("\n".join(json.dumps(ptr) for _ in range(8)) + "\n")
    (icot_dir / "pointer_val.jsonl").write_text(json.dumps(ptr) + "\n")

    # Verify sample_drop_steps boundaries
    r = random.Random(0)
    assert sample_drop_steps(3, 0, 2, 4, r) == 0
    assert sample_drop_steps(3, 4, 2, 4, r) == 3

    cfg = Trapdoor24ICoTConfig(
        init_from=str(ckpt_path),
        tokenizer_path=str(tok_path),
        icot_data_dir=str(icot_dir),
        run_name="icot_smoke",
        runs_dir=str(tmp_path / "runs"),
        total_steps=6,
        warmup_steps=1,
        phase2a_frac=0.34,  # p2a_end=2
        phase2b_frac=0.67,  # p2b_end=4
        pq_pairs_per_mb=2,
        pq_mbs_per_step=1,
        pq_max_len=64,
        ptr_batch_size=2,
        ptr_max_len=64,
        kl_coeff=0.5,
        teacher_r_burrow=2,
        optimizer="muon",
        device="cpu",
        compile_model=False,
        log_every=2,
        eval_every=3,
        eval_pq_pairs=1,
        eval_ptr_items=1,
    )
    out = run_icot(cfg)
    assert out.exists()
    assert (out.parent / "ckpt_teacher_cot.pt").exists()
    assert (out.parent / "ckpt_final_ema.pt").exists()
    assert (out.parent / "evals.jsonl").exists()
    from models import load_model_from_ckpt
    reloaded, _ = load_model_from_ckpt(out.parent / "ckpt_final_ema.pt", torch.device("cpu"))
    assert reloaded.count_parameters() == model.count_parameters()
