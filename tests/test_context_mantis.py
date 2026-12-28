"""Exercise checkpoint metadata, full-sequence M5 and cached trial decoding on CPU."""

import importlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer

from scripts.run_m5_alignment_sft import run_m5_sft
from shared.evaluation.context.bundle import TOKENIZER, digest
from shared.evaluation.context.runs import native, preflight


@pytest.mark.parametrize("arch", ["prime", "hive", "raptor"])
@pytest.mark.skipif(not TOKENIZER.is_file(), reason="Local Hula tokenizer required")
def test_m5_to_trial(tmp_path, monkeypatch, arch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    module = importlib.import_module(f"models.mantis_{arch}.tests.test_model")
    model_type = getattr(module, f"Mantis{arch.title()}Transformer")
    cfg = replace(module.tiny(), vocab_size=8192, max_seq_len=2048)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        fixture = model_type(cfg)
        init = tmp_path / "init.pt"
        torch.save(
            {
                "arch": fixture.ARCH,
                "model_config": cfg.to_dict(),
                "model_state_dict": fixture.state_dict(),
            },
            init,
        )
        data = tmp_path / "sample.jsonl"
        data.write_text(
            json.dumps({"prompt": "What is 4 + 4?", "completion": "8"}) + "\n"
        )
        out = run_m5_sft(init, data, TOKENIZER, tmp_path / "m5", kernels="torch")
        checksum = digest(TOKENIZER)
        assert preflight({arch: out}, checksum, 2028)[arch] == digest(out)
        with pytest.raises(ValueError, match="final M5"):
            preflight({arch: init}, checksum, 2028)
        config = SimpleNamespace(device="cpu", kernels="torch", depth=9, context=2028)
        policy = native(
            out,
            Tokenizer.from_file(str(TOKENIZER)),
            {"tokenizer": checksum},
            config,
            arch,
        )
        assert (
            1 <= policy("User\nTwo plus two?\nAssistant\n", 4, False)["new_tokens"] <= 4
        )
    finally:
        torch.set_num_threads(before)
