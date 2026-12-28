"""Donor fork CLI, model registry, queue manifests, and exact resume for Mantis-Raptor-Split."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models import load_model_from_ckpt
from models.mantis50.tests.fixtures import tiny_recipe
from models.mantis_raptor import MantisRaptorModelConfig, MantisRaptorTransformer
from models.mantis_raptor_split import (
    RAPTOR_SPLIT_ARCH,
    MantisRaptorSplitTrainConfig,
    fork_raptor_checkpoint,
)
from models.mantis_raptor_split.fork import main as fork_main
from models.mantis_raptor_split.train import parse_args, run_training
from models.trapdoor24.icot import _depth_kw
from shared.benchmarks import resolve_depth_kwargs
from shared.model_api import evaluation_kwargs
from shared.posttrain.sft import measure_expert_usage_unpadded
from shared.queue.manifest import load_manifest

from .test_model import tiny


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    yield from tiny_recipe(tmp_path, monkeypatch, MantisRaptorSplitTrainConfig, tiny("full"))


def test_fork_donor_cli_and_registry_roundtrip(tmp_path):
    torch.manual_seed(1729)
    donor_cfg = MantisRaptorModelConfig(
        vocab_size=64,
        d_model=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ff_prelude=64,
        d_ff_sync=64,
        d_ff_coda=80,
        n_routed_experts=4,
        d_expert=16,
        mhc_sig_dim=4,
        mhc_delta_dim=8,
        mhc_hidden_dim=8,
        anchor_bottleneck=8,
        compare_rank=8,
        max_seq_len=16,
        sinkhorn_iters=3,
    )
    donor = MantisRaptorTransformer(donor_cfg).eval()
    donor.compare.moe.load_balance_bias.copy_(torch.tensor([0.3, -0.2, 0.1, -0.2]))
    donor_path = tmp_path / "donor_ckpt.pt"
    torch.save(
        {
            "arch": donor.ARCH,
            "model_config": donor_cfg.to_dict(),
            "model_state_dict": donor.state_dict(),
            "step": 15717,
            "tokens_seen": 1_000_013_824,
            "tokenizer_sha256": "abc123",
        },
        donor_path,
    )

    out_path = tmp_path / "split_init.pt"
    audit_path = tmp_path / "donor_audit.json"
    fork_main(
        [
            "--donor",
            str(donor_path),
            "--output",
            str(out_path),
            "--split-form",
            "full",
            "--split-lr-mult",
            "2.0",
            "--audit-json",
            str(audit_path),
        ]
    )
    report = json.loads(audit_path.read_text())
    assert report["arch"] == RAPTOR_SPLIT_ARCH
    assert report["added_params"] == 8 + 8 + 4 + 4 * 4
    assert report["donor_parity"]["fp32_max_abs_diff"] == 0.0
    assert report["donor_parity"]["bf16_max_abs_diff"] == 0.0

    # Refuses overwrite by default.
    with pytest.raises(FileExistsError):
        fork_raptor_checkpoint(donor_path, out_path)

    loaded, state = load_model_from_ckpt(out_path, "cpu")
    assert loaded.ARCH == RAPTOR_SPLIT_ARCH
    assert loaded.cfg.split_form == "full" and loaded.cfg.split_lr_mult == 2.0
    assert state["tokenizer_sha256"] == "abc123"
    assert state["donor_arch"] == "mantis_raptor"
    torch.testing.assert_close(
        loaded.compare.moe.load_balance_bias, donor.compare.moe.load_balance_bias
    )

    x = torch.randint(2, 64, (1, 8))
    with torch.no_grad():
        torch.testing.assert_close(loaded(x, cycles=9)[0], donor(x, cycles=9)[0], rtol=0, atol=0)

    assert evaluation_kwargs(loaded) == {"cycles": 9, "intra_doc_mask": False}
    assert resolve_depth_kwargs(loaded, 12)["cycles"] == 12
    assert _depth_kw(loaded, 6) == {"cycles": 6}
    usage = measure_expert_usage_unpadded(
        loaded, [SimpleNamespace(prompt_ids=[5, 3, 2])], torch.device("cpu"), False
    )
    assert usage["probe_a_load_entropy"] > 0 and usage["probe_b_load_entropy"] > 0


def test_exact_resume_and_split_param_training(recipe):
    run = run_training(recipe)
    ref = torch.load(run / "ckpt_final.pt", weights_only=False)
    assert ref["arch"] == RAPTOR_SPLIT_ARCH
    # Verify Split offsets moved away from zero during training.
    assert ref["model_state_dict"]["compare.split_expert_bias"].abs().sum() > 0
    assert ref["model_state_dict"]["compare.split_write_q"].abs().sum() > 0
    assert ref["model_state_dict"]["compare.split_write_k"].abs().sum() > 0
    assert ref["model_state_dict"]["compare.split_write_bias"].abs().sum() > 0

    for checkpoint in ("ckpt_step_4", "ckpt_stable", "ckpt_step_12"):
        cfg = type(recipe).resume(run / f"{checkpoint}.pt", checkpoint)
        resumed = run_training(cfg)
        actual = torch.load(resumed / "ckpt_final.pt", weights_only=False)
        for key in ("model_state_dict", "optimizer_state_dict", "ema_state"):
            torch.testing.assert_close(ref[key], actual[key], rtol=0, atol=0)

    model, state = load_model_from_ckpt(run / "ckpt_final_ema.pt", "cpu")
    assert model.ARCH == RAPTOR_SPLIT_ARCH and state["is_ema"]


def test_cli_and_queue_manifests():
    cfg = parse_args(
        [
            "--stage",
            "pilot",
            "--run-name",
            "split_trial",
            "--split-form",
            "qk",
            "--split-lr-mult",
            "2.0",
        ]
    )
    assert cfg.model.split_form == "qk" and cfg.model.split_lr_mult == 2.0
    assert cfg.kernels.backend_for("mantis_compare_decode") == "torch"

    root = Path(__file__).parents[3] / "queues"
    preflight = load_manifest(root / "mantis_raptor_split_preflight.yaml")
    assert len(preflight.jobs) == 1 and preflight.jobs[0].group == "gpu"

    compare = load_manifest(root / "mantis_raptor_split_1b_pathA_compare.yaml")
    names = [job.name for job in compare.jobs]
    assert names == [
        "mantis_raptor_split_1b_fork_full_v1",
        "mantis_raptor_1b_stage2_pathA_ctrl_v1",
        "mantis_raptor_split_1b_stage2_pathA_full_v1",
        "mantis_raptor_split_1b_pathA_depth_v1",
        "mantis_raptor_split_1b_pathA_lua_pairs_v1",
        "mantis_raptor_split_1b_pathA_lua_pairs_tie_writes_v1",
        "mantis_raptor_split_1b_pathA_lua_pairs_disable_offsets_v1",
        "mantis_raptor_split_1b_pathA_validation_v1",
        "mantis_raptor_split_1b_pathA_retention_v1",
    ]
    assert compare.jobs[0].group == "cpu"
    assert compare.jobs[2].depends_on == ["mantis_raptor_split_1b_fork_full_v1"]
    assert "--tie-writes" in compare.jobs[5].cmd
    assert "--disable-expert-offsets" in compare.jobs[6].cmd


def test_split_eval_interventions_and_generate_asymmetric(tmp_path):
    from tokenizers import Tokenizer

    from maze_loop_fuel import TOKENIZER
    from models.mantis_raptor_split import MantisRaptorSplitTransformer, SplitRouting
    from models.mantis_turbo.eval import eval_lua_exec, eval_prontoqa_pairs
    from scripts.eval_mantis_depth import build_compare_options as depth_build_opts
    from scripts.eval_mantis_lua_pairs import build_compare_options as lua_build_opts

    torch.manual_seed(1729)
    tok = Tokenizer.from_file(str(TOKENIZER))
    cfg = tiny("full")
    cfg.vocab_size = tok.get_vocab_size()
    cfg.max_seq_len = 128
    model = MantisRaptorSplitTransformer(cfg).eval()
    # Perturb Split parameters away from zero so interventions have measurable causal effect.
    with torch.no_grad():
        model.compare.split_write_q.normal_(0.0, 0.5)
        model.compare.split_write_k.normal_(0.0, 0.5)
        model.compare.split_write_bias.normal_(0.0, 0.5)
        model.compare.split_expert_bias.normal_(0.0, 0.5)

    opts_tie = lua_build_opts(model, tie_writes=True)
    opts_off = depth_build_opts(model, disable_expert_offsets=True)
    assert isinstance(opts_tie, SplitRouting) and opts_tie.tie_writes
    assert isinstance(opts_off, SplitRouting) and opts_off.disable_expert_offsets

    # Non-split models reject Split intervention flags.
    raptor_dummy = SimpleNamespace(ARCH="mantis_raptor")
    with pytest.raises(ValueError, match="mantis_raptor_split"):
        lua_build_opts(raptor_dummy, tie_writes=True)
    with pytest.raises(ValueError, match="mantis_raptor_split"):
        depth_build_opts(raptor_dummy, disable_expert_offsets=True)

    # generate_asymmetric, eval_prontoqa_pairs, and eval_lua_exec forward compare_options cleanly.
    x = torch.randint(2, 50, (1, 6))
    gen_base = model.generate_asymmetric(x, 3, cycles_answer=4, eos_id=-1)
    gen_tie = model.generate_asymmetric(x, 3, cycles_answer=4, eos_id=-1, compare_options=opts_tie)
    assert gen_base.shape == (1, 3) and gen_tie.shape == (1, 3)

    pairs_file = tmp_path / "pairs.jsonl"
    pairs_file.write_text(
        json.dumps(
            {
                "hops": 4,
                "a": {"prompt": "Fact A.\nAnswer:", "answer": "True"},
                "b": {"prompt": "Fact B.\nAnswer:", "answer": "False"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    lua_file = tmp_path / "lua.jsonl"
    lua_file.write_text(
        json.dumps({"family": "arith", "prompt": "print(1 + 1)\nOutput:", "answer": "2"}) + "\n",
        encoding="utf-8",
    )
    pq_res = eval_prontoqa_pairs(
        model, tok, pairs_file, cycles=4, compare_options=opts_tie, max_pairs=1, device=torch.device("cpu")
    )
    lua_res = eval_lua_exec(
        model, tok, lua_file, cycles=4, compare_options=opts_off, max_items=1, device=torch.device("cpu")
    )
    assert pq_res["n_pairs"] == 1 and lua_res["n_items"] == 1
