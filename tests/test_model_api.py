"""Exercise the shared evaluation path against native CPU models."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from models.gecko50 import Gecko50ModelConfig, Gecko50Transformer
from models.loop30.config import Loop30ModelConfig
from models.loop30.model import Loop30Transformer
from models.probeloop50.config import ProbeLoop50ModelConfig
from models.probeloop50.model import ProbeLoop50Transformer
from models.shrew16 import Shrew16ModelConfig, Shrew16Transformer
from shared.bench import profile_model
from shared.evaluation.scoring import decode, evaluate_item, nll
from shared.model_api import evaluation_kwargs, final_hidden

CPU = torch.device("cpu")


def tiny(arch, length=64):
    torch.manual_seed(1729)
    cfg = {
        "vocab_size": 257,
        "d_model": 16,
        "d_ff": 32,
        "n_q_heads": 2,
        "n_kv_heads": 1,
        "head_dim": 8,
        "n_core_blocks": 1,
        "max_seq_len": length,
    }
    if arch == "shrew16":
        # Deliberately different checkpoint defaults to catch any unconfigured call.
        return Shrew16Transformer(
            Shrew16ModelConfig(
                **cfg,
                d_expert=8,
                n_routed_experts=3,
                anchor_bottleneck=4,
                default_eval_passes=2,
                kv_policy="loop1_shared",
            )
        ).eval()
    if arch == "gecko50":
        return Gecko50Transformer(Gecko50ModelConfig(**cfg)).eval()
    if arch == "probeloop50":
        return ProbeLoop50Transformer(
            ProbeLoop50ModelConfig(
                **cfg,
                probe_bottleneck=4,
                update_bottleneck=8,
                mode="probe",
            )
        ).eval()
    return Loop30Transformer(Loop30ModelConfig(**cfg, mode="two_pass_gated")).eval()


@pytest.mark.parametrize("arch", ["loop30", "probeloop50", "gecko50", "shrew16"])
@torch.inference_mode()
def test_shared_scoring_matches_native_model(arch):
    model = tiny(arch)
    vocab = {s: i for i, s in enumerate(["<|eos|>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.decoder = decoders.ByteLevel()
    settings = {"n_passes": 6, "kv_policy": "per_loop"} if arch == "shrew16" else {}
    assert evaluation_kwargs(model) == settings
    prefix, target = [11, 12, 13], [22, 23, 24]
    seq = torch.tensor([prefix + target])
    logits, loss, _ = model(seq[:, :-1], targets=seq[:, 1:], **settings)
    row = evaluate_item(
        model, tok, {"group": "loss/code", "id": "a", "ids": seq[0].tolist(), "stratum": "all"}, CPU
    )
    assert row["loss"] == pytest.approx(loss.item())
    logits, _, _ = model(seq, **settings)
    expected = F.cross_entropy(logits[0, len(prefix) - 1 : -1], torch.tensor(target), reduction="sum")
    assert nll(model, prefix, target, CPU) == pytest.approx(expected.item(), abs=1e-5)

    cache = model.make_cache(batch_size=1, max_seq_len=6, dtype=torch.float32, device=CPU, **settings)
    for start, end in ((0, 3), (3, 4), (4, 5), (5, 6)):
        h, _ = final_hidden(model, seq[:, start:end], cache=cache, **settings)
        torch.testing.assert_close(
            F.linear(h, model.tok_emb.weight), logits[:, start:end], atol=1e-5, rtol=1e-5
        )

    pred = decode(model, tok, prefix, "synth", CPU)
    expected_ids = []
    for _ in range(24):
        full, _, _ = model(torch.tensor([prefix + expected_ids]), **settings)
        expected_ids.append(full[0, -1].argmax().item())
        if expected_ids[-1] == 0:
            break
    assert pred["token_ids"] == expected_ids


@pytest.mark.parametrize(
    ("arch", "key", "mode"),
    [
        ("loop30", "gate_override", "disable_p2"),
        ("probeloop50", "eval_override", "zero_u"),
    ],
)
@torch.inference_mode()
def test_override_dispatch(arch, key, mode):
    model = tiny(arch)
    override = {"mode": mode}
    logits, _, _ = model(torch.tensor([[5, 6]]), **{key: override})
    expected = -logits[0, -1].log_softmax(-1)[7].item()
    assert nll(model, [5, 6], [7], CPU, override) == pytest.approx(expected)


def test_shrew_final_exit_preserves_gradients_and_diagnostics():
    model = tiny("shrew16").train()
    seq = torch.tensor([[1, 2, 3]])
    opts = {"n_passes": 3, "aux_mid_pass": 1, "collect_diagnostics": True, "kv_policy": "per_loop"}
    final, mid, _ = model.forward_hidden(seq, **opts)
    hidden, diag = final_hidden(model, seq, **opts)
    assert mid is not None and diag["n_passes"] == 3
    torch.testing.assert_close(hidden, final)
    hidden.sum().backward()
    grad = model.tok_emb.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize(
    "result",
    [
        (),
        (None,),
        (torch.zeros(2, 2), None),
        (torch.zeros(1, 2, 3), 1),
        (torch.zeros(1, 2, 3), torch.zeros(1, 1, 3), None),
        (1, 2, 3, 4),
    ],
)
def test_malformed_model_result(result):
    with pytest.raises(ValueError, match="forward_hidden"):
        final_hidden(SimpleNamespace(forward_hidden=lambda _: result), torch.ones(1, 2))


def test_shrew_cache_must_match_scoring_settings():
    model = tiny("shrew16")
    cache = model.make_cache(device=CPU, dtype=torch.float32, n_passes=2, kv_policy="per_loop")
    with pytest.raises(ValueError, match="n_passes"):
        final_hidden(model, torch.tensor([[1]]), cache=cache, **evaluation_kwargs(model))


@pytest.mark.parametrize("length", [1088, 1089])
def test_profile_counts_prefill_and_all_decode_steps(length):
    model = tiny("shrew16", length)
    result = profile_model(model, CPU, "quick")
    assert "512" in result["prefill_ms"]
    assert ("1024" in result["decode_ms"]) == (length == 1089)
    cache = model.make_cache(device=CPU, dtype=torch.float32, n_passes=6, kv_policy="per_loop")
    assert result["kv_mib"] == cache.persistent_bytes() / 2**20


def test_profile_uses_requested_depth_for_cache_and_inference():
    model = tiny("shrew16", 1089)
    result = profile_model(model, CPU, "quick", depth=2)
    cache = model.make_cache(device=CPU, dtype=torch.float32, n_passes=2, kv_policy="per_loop")
    assert result["kv_mib"] == cache.persistent_bytes() / 2**20
    assert result["decode_ms"]["1024"] > 0
    assert evaluation_kwargs(model)["n_passes"] == 6
