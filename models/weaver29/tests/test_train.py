"""Weaver-29M launcher, queue manifests, model registry, continuation and exact recovery tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis_turbo.eval import eval_lua_exec, eval_prontoqa_pairs
from models.trapdoor24.icot import Trapdoor24ICoTConfig, _depth_kw, run_icot
from models.weaver29 import Weaver29ModelConfig, Weaver29TrainConfig, Weaver29Transformer
from models.weaver29.preflight import (
    PILOT_TRAIN_ARGS,
    PREFLIGHT_MAX_DEPTH_CYCLES,
    PREFLIGHT_MAX_DEPTH_UPDATES,
    PREFLIGHT_MAX_RESERVED_GIB,
    check_gradients,
)
from models.weaver29.train import parse_args, run_training
from scripts.eval_mantis_lua_pairs import score as score_lua_pair_item
from scripts.eval_maze_cycle_sweep import make_policy as make_maze_policy
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import causal_interventions, evaluation_kwargs
from shared.optim import save_checkpoint
from shared.posttrain.sft import measure_expert_usage_unpadded
from shared.queue.manifest import load_manifest

from .test_model import tiny


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, Weaver29TrainConfig, tiny())


def test_preflight_and_pilot_queue_manifests():
    queues_dir = Path(__file__).parents[3] / "queues"

    preflight = load_manifest(queues_dir / "weaver29_preflight.yaml")
    (pjob,) = preflight.jobs
    assert preflight.snapshot and pjob.group == "gpu"
    assert pjob.cmd[:3] == ["python", "-m", "models.weaver29.preflight"]

    pilot = load_manifest(queues_dir / "weaver29_pilot_100m.yaml")
    (job,) = pilot.jobs
    assert pilot.snapshot and job.group == "gpu"
    assert job.cmd[:3] == ["python", "-m", "models.weaver29.train"]
    cfg = parse_args(job.cmd[3:])
    assert cfg.stage == "pilot" and cfg.run_name == job.name
    assert cfg.recipe == "mantis50_v1" and cfg.seed == 1729
    assert cfg.micro_batch_size == 4 and not cfg.model.grad_checkpoint_burrow
    assert cfg.zero_center_balance_bias and cfg.ckpt_c12_only and cfg.horizon_scaled_ema
    assert cfg.kernels.backend_for("trapdoor_sinkhorn") == "custom"
    assert cfg.kernels.backend_for("trapdoor_moe_decode") == "custom"
    assert cfg.resume_from is None and len(cfg.build_depth_schedule()) == 1984
    assert job.run_dir == f"{cfg.runs_dir}/{cfg.run_name}"
    assert job.artifact == f"{job.run_dir}/summary.json"

    # Preflight training flags must match the queued pilot exactly (aside from run_name)
    preflight_cfg = parse_args(["--stage", "pilot", "--run-name", job.name, *PILOT_TRAIN_ARGS])
    assert preflight_cfg == cfg
    assert PREFLIGHT_MAX_DEPTH_UPDATES == 20
    assert PREFLIGHT_MAX_DEPTH_CYCLES == 12
    assert PREFLIGHT_MAX_RESERVED_GIB == pytest.approx(12.0)

    # Pretraining rejects use_ctc_bridge=True so dead bridge weights cannot be created in pretraining
    with pytest.raises(ValueError, match="use_ctc_bridge=True"):
        Weaver29TrainConfig(model=Weaver29ModelConfig(use_ctc_bridge=True))
    with pytest.raises(SystemExit):
        parse_args(["--stage", "pilot", "--use-ctc-bridge"])


def test_continue_pilot_and_exact_resume(recipe, monkeypatch):
    cls = type(recipe)
    monkeypatch.setitem(cls.horizons, "pilot", 630)
    monkeypatch.setitem(cls.horizons, "continue_1b", 1000)

    pilot = run_training(replace(recipe, stage="pilot"))
    with pytest.raises(ValueError, match="resumable"):
        cls.continue_from_pilot(pilot / "ckpt_final_ema.pt", "ema")
    with pytest.raises(ValueError, match="completed pilot"):
        run_training(cls.continue_from_pilot(pilot / "ckpt_stable.pt", "early"))

    cfg = cls.continue_from_pilot(pilot / "ckpt_final.pt", "long")
    run = run_training(replace(cfg, ckpt_every=2))
    summary = json.loads((run / "summary.json").read_text())
    assert (summary["resumed_at"], summary["tokens_seen"]) == (13, 1024)

    first = torch.load(run / "ckpt_step_14.pt", weights_only=False)
    assert first["tokens_seen"] == 704 and "ema_state" not in first
    assert first["loader_state"]["weights"] == cfg.domain_weights

    branch = run_training(cls.resume(run / "ckpt_step_14.pt", "recovered"))
    expected = torch.load(run / "ckpt_final.pt", weights_only=False)
    actual = torch.load(branch / "ckpt_final.pt", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
    assert expected["loader_state"] == actual["loader_state"]
    assert expected["schedule_state"] == actual["schedule_state"]


def test_continue_from_1b_stable_to_2b_and_exact_resume(recipe, monkeypatch):
    cls = type(recipe)
    monkeypatch.setitem(cls.horizons, "pilot", 630)
    monkeypatch.setitem(cls.horizons, "1b", 630)
    monkeypatch.setitem(cls.horizons, "continue_2b", 1000)

    run_1b = run_training(replace(recipe, stage="1b", depth_schedule_mode="progressive"))
    stable_path = run_1b / "ckpt_stable.pt"
    assert stable_path.is_file()
    stable_state = torch.load(stable_path, weights_only=False)
    assert stable_state["step"] == 11

    with pytest.raises(ValueError, match="800M ckpt_stable.pt"):
        run_training(cls.continue_from_1b_stable(run_1b / "ckpt_final.pt", "bad_final"))

    cfg_2b = cls.continue_from_1b_stable(stable_path, "ext_2b")
    assert cfg_2b.stage == "continue_2b"
    assert cfg_2b.learning_rates(stable_state["tokens_seen"]) == (cfg_2b.peak_lr, cfg_2b.muon_lr)
    run_2b = run_training(replace(cfg_2b, ckpt_every=2))
    summary = json.loads((run_2b / "summary.json").read_text())
    assert (summary["resumed_at"], summary["tokens_seen"]) == (11, 1024)
    assert summary["provenance"]["parent"]["stage"] == "1b"

    mid = run_2b / "ckpt_step_12.pt"
    branch = run_training(cls.resume(mid, "ext_2b_resumed"))
    expected = torch.load(run_2b / "ckpt_final.pt", weights_only=False)
    actual = torch.load(branch / "ckpt_final.pt", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
    assert expected["loader_state"] == actual["loader_state"]
    assert expected["schedule_state"] == actual["schedule_state"]


def test_registry_model_api_and_posttrain_probe(recipe, monkeypatch):
    cls = type(recipe)
    monkeypatch.setitem(cls.horizons, "pilot", 630)
    run = run_training(replace(recipe, stage="pilot"))

    model, ckpt = load_model_from_ckpt(run / "ckpt_final_ema.pt", device="cpu")
    assert ckpt["arch"] == "weaver29"
    assert model.ARCH == "weaver29"
    assert evaluation_kwargs(model) == {"cycles": model.cfg.default_eval_cycles, "intra_doc_mask": False}
    assert resolve_depth_kwargs(model, None) == {"cycles": model.cfg.default_eval_cycles, "intra_doc_mask": False}
    assert _depth_kw(model, 9) == {"cycles": 9}

    probes = [SimpleNamespace(prompt_ids=[2, 3, 4, 5, 6, 7])]
    stats = measure_expert_usage_unpadded(model, probes, device=torch.device("cpu"), use_bf16=False)
    assert "probe_expert_entropy_norm" in stats
    assert "probe_lane_mean_offdiag_cos" in stats
    assert "probe_burrow_last_rel_delta" in stats


def test_shared_evaluators_and_weaver_interventions(tmp_path):
    class TinyTokenizer:
        vocab = {"<|eos|>": 1, "N": 2, "E": 3, "S": 4, "W": 5, "True": 6, "False": 7, "42": 8}

        def no_padding(self):
            return None

        def no_truncation(self):
            return None

        def token_to_id(self, tok: str):
            return self.vocab.get(tok)

        def encode(self, text: str, add_special_tokens: bool = False):
            del add_special_tokens
            if text in self.vocab:
                return SimpleNamespace(ids=[self.vocab[text]])
            return SimpleNamespace(ids=[2 + (ord(ch) % 50) for ch in text[:12]] or [2])

        def decode(self, ids, skip_special_tokens: bool = False):
            del skip_special_tokens
            rev = {v: k for k, v in self.vocab.items()}
            return "".join(rev.get(i, "x") for i in ids)

    torch.manual_seed(19)
    model = Weaver29Transformer(tiny()).eval()
    tok = TinyTokenizer()
    device = torch.device("cpu")

    c_causal, interventions = causal_interventions(model)
    assert c_causal == model.cfg.default_eval_cycles
    assert [label for label, _ in interventions] == ["continuous_bypass", "corrupt_tape_step"]

    prontoqa_file = tmp_path / "prontoqa.jsonl"
    prontoqa_file.write_text(
        json.dumps({"hops": 4, "a": {"prompt": "rule a", "answer": "True"}, "b": {"prompt": "rule b", "answer": "False"}})
        + "\n"
    )
    lua_file = tmp_path / "lua.jsonl"
    lua_file.write_text(json.dumps({"family": "arith", "prompt": "x=42", "answer": "42"}) + "\n")

    for mode in (None, "continuous_bypass", "corrupt_tape_step"):
        pq = eval_prontoqa_pairs(model, tok, prontoqa_file, cycles=4, fsq_mode=mode, max_pairs=1, device=device)
        assert pq["n_pairs"] == 1
        lu = eval_lua_exec(model, tok, lua_file, cycles=4, fsq_mode=mode, max_items=1, device=device)
        assert lu["n_items"] == 1
    assert isinstance(score_lua_pair_item(model, tok, device, 4, {"prompt": "x=42", "answer": "42"}), bool)

    with pytest.raises(ValueError, match="does not support gear"):
        eval_lua_exec(model, tok, lua_file, cycles=4, gear="skip", max_items=1, device=device)

    history = [{"position": (0, 0), "view": {"N": 0, "E": 1, "S": 1, "W": 0}}]
    for mode in (None, "continuous_bypass", "corrupt_tape_step"):
        extra = {"fsq_mode": mode} if mode is not None else {}
        pol = make_maze_policy(model, tok, device, cycles=4, **extra)
        assert pol((1, 1), history, ["N", "E", "S", "W"]) in ("N", "E", "S", "W")
    with pytest.raises(ValueError, match="does not support gear"):
        make_maze_policy(model, tok, device, cycles=4, gear="skip")


def test_preflight_check_gradients_and_full_gear_b_timing(monkeypatch):
    torch.manual_seed(5)
    model = Weaver29Transformer(tiny()).train()
    x = torch.randint(2, 64, (2, 8))
    y = torch.randint(2, 64, (2, 8))
    logits, _, _ = model(x, cycles=4)
    torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).backward()
    check_gradients(model)

    # Zeroing one OOD row of e_step.grad must fail check_gradients immediately
    model.fsq_gear.e_step.grad[-1].zero_()
    with pytest.raises(RuntimeError, match="Dead zero-gradient step-basis rows"):
        check_gradients(model)

    # Verify preflight.measure intercepts _gear_b_step (covering emit_step + stack + read_and_update)
    from models.weaver29 import preflight as w29_preflight

    class FakeEvent:
        def __init__(self, enable_timing=False):
            del enable_timing

        def record(self):
            return None

        def elapsed_time(self, other):
            del other
            return 1.25

    called = {"emit": 0, "read": 0}
    orig_emit = model.fsq_gear.emit_step
    orig_read = model.fsq_gear.read_and_update

    def spy_emit(*args, **kwargs):
        called["emit"] += 1
        return orig_emit(*args, **kwargs)

    def spy_read(*args, **kwargs):
        called["read"] += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(model.fsq_gear, "emit_step", spy_emit)
    monkeypatch.setattr(model.fsq_gear, "read_and_update", spy_read)
    model.eval()
    valid = torch.ones_like(x, dtype=torch.bool)
    out = w29_preflight.measure(model, x, valid)
    assert out["fsq_gear_ms_per_cycle"] == pytest.approx(1.25)
    # 3 timed forward passes x 9 cycles + 1 routing_diagnostics pass x default_eval_cycles(4) = 31 calls each
    assert called["emit"] == 3 * 9 + 4 and called["read"] == 3 * 9 + 4


def test_stage2_icot_padding_aware_routing_and_ctc_bridge_training(tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {
        "<|pad|>": 0,
        "<|eos|>": 1,
        "add": 2,
        "one": 3,
        "two": 4,
        "three": 5,
        "four": 6,
        "five": 7,
        "step1": 8,
        "step2": 9,
        "->": 10,
        "|": 11,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|pad|>"))
    tok.pre_tokenizer = Whitespace()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))

    torch.manual_seed(42)
    cfg_m = tiny(vocab_size=len(vocab), use_ctc_bridge=False, max_seq_len=64, default_eval_cycles=4)
    base = Weaver29Transformer(cfg_m)
    init_ckpt = tmp_path / "pretrained.pt"
    save_checkpoint(
        init_ckpt,
        base,
        torch.optim.AdamW(base.parameters(), lr=1e-4),
        {"model": cfg_m.to_dict(), "train": {}},
        step=1,
        tokens_seen=128,
        cumulative_flops=1e6,
        arch="weaver29",
    )

    def _row(prompt: str, ans: str) -> str:
        return json.dumps(
            {
                "family": "word_math_steps",
                "prompt": prompt,
                "trace": ["step1", "step2"],
                "answer": f" {ans}",
            }
        ) + "\n"

    examples = [
        ("add one two", "three"),
        ("add two two", "four"),
        ("add two three", "five"),
        ("add one three", "four"),
    ]
    fuel = tmp_path / "fuel.jsonl"
    fuel.write_text("".join(_row(p, a) for p, a in examples))
    val = tmp_path / "val.jsonl"
    val.write_text(_row("add three one", "four"))

    # Spy on BurrowMoE record_load to confirm active_mask excludes right-padding tokens
    seen_masks: list[torch.Tensor | None] = []
    seen_votes: list[float] = []
    orig_record_load = type(base.base.burrow_core.moe).record_load

    def _spy_record_load(self, idx, active_mask=None):
        seen_masks.append(active_mask.detach().clone() if active_mask is not None else None)
        before = float(self._load_total.item())
        orig_record_load(self, idx, active_mask)
        seen_votes.append(float(self._load_total.item()) - before)

    monkeypatch.setattr(type(base.base.burrow_core.moe), "record_load", _spy_record_load)

    # Capture initial W_ctc_bridge weights right when enable_ctc_bridge() attaches it
    init_bridge_weight: list[torch.Tensor] = []
    orig_enable = Weaver29Transformer.enable_ctc_bridge

    def _spy_enable(self):
        w = orig_enable(self)
        init_bridge_weight.append(w.weight.detach().clone())
        return w

    monkeypatch.setattr(Weaver29Transformer, "enable_ctc_bridge", _spy_enable)

    final_path = run_icot(
        Trapdoor24ICoTConfig(
            init_from=str(init_ckpt),
            tokenizer_path=str(tok_path),
            runs_dir=str(tmp_path),
            run_name="weaver_stage2_ctc",
            loop_fuel_jsonl=str(fuel),
            loop_fuel_val_jsonl=str(val),
            device="cpu",
            compile_model=False,
            total_steps=4,
            warmup_steps=1,
            phase2a_frac=0.25,
            phase2b_frac=0.75,
            lf_mbs_per_step=1,
            lf_batch_size=2,
            lf_max_len=16,
            kl_coeff=0.0,
            ctc_coeff=0.05,
            balance_mode="row",
            log_every=1,
        )
    )

    # 1. Padding-aware load tracking: every call received a boolean active_mask excluding pad tokens
    assert seen_masks and all(m is not None for m in seen_masks)
    assert any(not bool(m.all().item()) for m in seen_masks if m is not None), "Expected padded rows in test batch"
    for m, votes in zip(seen_masks, seen_votes, strict=True):
        assert m is not None
        expected_votes = float(m.sum().item() * cfg_m.top_k)
        assert votes == pytest.approx(expected_votes)

    # 2. CTC bridge was attached, trained (non-zero CTC loss + weight update), and reloads cleanly
    assert len(init_bridge_weight) == 1
    metrics = [
        json.loads(line) for line in (tmp_path / "weaver_stage2_ctc" / "metrics.jsonl").read_text().splitlines()
    ]
    assert any(m["ctc_loss"] > 0.0 and torch.isfinite(torch.tensor(m["ctc_loss"])) for m in metrics)

    reloaded, ckpt = load_model_from_ckpt(final_path, device="cpu")
    assert ckpt["arch"] == "weaver29"
    assert reloaded.cfg.use_ctc_bridge and reloaded.fsq_gear.w_ctc_bridge is not None
    diff = (reloaded.fsq_gear.w_ctc_bridge.weight.detach() - init_bridge_weight[0]).abs().max().item()
    assert diff > 0.0, "W_ctc_bridge weights were not updated during Stage-2 iCoT with ctc_coeff=0.05"


def test_custom_kernel_config_and_cpu_parity():
    from models.weaver29.train import weaver29_custom_kernels

    kc = weaver29_custom_kernels()
    expected_ops = (
        "trapdoor_sinkhorn",
        "trapdoor_mhc_scatter_combine",
        "trapdoor_mhc_mix_writeback",
        "trapdoor_moe_decode",
        "weaver_tape_attn",
        "weaver_fsq_quant",
        "weaver_lane_pool",
        "weaver_lane_scatter_add",
        "weaver_rms_free",
        "weaver_swiglu",
    )
    for op in expected_ops:
        assert kc.backend_for(op) == "custom", f"Expected {op} to use custom backend"

    torch.manual_seed(101)
    cfg = tiny()
    m_torch = Weaver29Transformer(cfg).train()
    m_cus = Weaver29Transformer(cfg, kc).train()
    m_cus.load_state_dict(m_torch.state_dict())

    ids = torch.randint(2, cfg.vocab_size, (2, 12))
    targets = torch.randint(2, cfg.vocab_size, (2, 12))

    for mode in ("fsq", "continuous_bypass", "corrupt_tape_step"):
        out_t, loss_t, _ = m_torch(ids, targets, cycles=4, fsq_mode=mode, corrupt_step=2)
        out_c, loss_c, _ = m_cus(ids, targets, cycles=4, fsq_mode=mode, corrupt_step=2)
        torch.testing.assert_close(out_c, out_t, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(loss_c, loss_t, rtol=1e-5, atol=1e-5)

    m_torch.zero_grad()
    m_cus.zero_grad()
    _, lt, _ = m_torch(ids, targets, cycles=4)
    _, lc, _ = m_cus(ids, targets, cycles=4)
    lt.backward()
    lc.backward()
    for (n, pt), (_, pc) in zip(m_torch.named_parameters(), m_cus.named_parameters(), strict=True):
        if pt.grad is None:
            assert pc.grad is None, f"Unexpected grad on {n}"
        else:
            torch.testing.assert_close(pc.grad, pt.grad, rtol=1e-5, atol=1e-5)
