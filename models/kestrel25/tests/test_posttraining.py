"""Exercise the Loop Fuel to M5 EMA handoff on CPU with a tiny Kestrel."""

from dataclasses import replace
import json

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from models import load_model_from_ckpt
from models.kestrel25.model import Kestrel25Transformer
from models.kestrel25.tests.test_kestrel25 import _tiny_cfg
from models.trapdoor24.icot import Trapdoor24ICoTConfig, run_icot
from scripts.run_m5_alignment_sft import run_m5_sft
from shared.posttrain.sft import _snapshot_load_balance_buffers


def test_loop_fuel_then_sft(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tokenizer_path = tmp_path / "tok.json"
    vocab = ["<|pad|>", "<|eos|>", "<unk>", "add", "one", "two", "three", "four"]
    tok = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(vocab)}, unk_token="<unk>")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tokenizer_path))

    base = Kestrel25Transformer(replace(_tiny_cfg(), vocab_size=len(vocab)))
    init = tmp_path / "base.pt"
    torch.save(
        {
            "arch": base.ARCH,
            "model_config": base.cfg.to_dict(),
            "model_state_dict": base.state_dict(),
        },
        init,
    )
    examples = [
        ("add one one", "two"),
        ("add one two", "three"),
        ("add two two", "four"),
    ]

    def math_row(prompt, answer):
        return (
            json.dumps(
                {
                    "family": "word_math_steps",
                    "prompt": prompt,
                    "trace": ["add"],
                    "answer": answer,
                }
            )
            + "\n"
        )

    fuel = tmp_path / "fuel.jsonl"
    fuel.write_text("".join(math_row(p, a) for p, a in examples))
    val = tmp_path / "val.jsonl"
    val.write_text(math_row("add two one", "three"))
    sft = tmp_path / "sft.jsonl"
    sft.write_text(
        "".join(json.dumps({"prompt": p, "completion": a}) + "\n" for p, a in examples)
    )

    masks = []
    record_load = type(base.kestrel_ffn).record_load

    def check_load(self, idx, active_mask=None):
        masks.append(active_mask)
        record_load(self, idx, active_mask)

    monkeypatch.setattr(type(base.kestrel_ffn), "record_load", check_load)
    run_icot(
        Trapdoor24ICoTConfig(
            init_from=str(init),
            tokenizer_path=str(tokenizer_path),
            runs_dir=str(tmp_path),
            run_name="fuel",
            loop_fuel_jsonl=str(fuel),
            loop_fuel_val_jsonl=str(val),
            device="cpu",
            compile_model=False,
            total_steps=4,
            warmup_steps=1,
            lf_mbs_per_step=1,
            lf_batch_size=2,
            lf_max_len=16,
            kl_coeff=0.0,
            balance_mode="row",
        )
    )
    assert len(masks) == 4
    for mask in masks:
        assert mask[:, :3].all() and not mask[:, -1].any()

    logs = tmp_path / "fuel"
    metrics = [
        json.loads(line) for line in (logs / "metrics.jsonl").read_text().splitlines()
    ]
    assert [m["step"] for m in metrics] == [1, 4]
    final_eval = json.loads((logs / "evals.jsonl").read_text().splitlines()[-1])
    assert final_eval["tag"] == "final_ema"
    assert final_eval["lf_val_zerocot_rb12"]["word_math_steps"]["n_rows"] == 1

    path = tmp_path / "fuel" / "ckpt_final_ema.pt"
    model, ckpt = load_model_from_ckpt(path, "cpu")
    assert ckpt["is_ema"] and ckpt["step"] == 4
    before = _snapshot_load_balance_buffers(model)
    assert "kestrel_ffn.balance_bias" in before

    result = run_m5_sft(
        path,
        sft,
        tokenizer_path,
        tmp_path / "aligned",
        kernels="torch",
        batch_size=2,
        micro_batch_size=1,
        warmup_steps=1,
    )
    aligned, final = load_model_from_ckpt(result, "cpu")
    assert final["arch"] == "kestrel25" and final["is_ema"]
    assert final["step"] == 2 and final["tokens_seen"] == 3 * 32
    assert final["train_config"]["init_from"] == str(path)
    assert torch.equal(
        aligned.kestrel_ffn.balance_bias, before["kestrel_ffn.balance_bias"]
    )
    assert not torch.equal(aligned.tok_emb.weight, model.tok_emb.weight)
