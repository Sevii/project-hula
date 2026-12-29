"""One pretraining stream for all three Mantis-50M designs. Run as a module for a CPU replay."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar

from models.kestrel25.config import V3_ROOT
from models.kestrel25.data import (
    EASY_DOMAINS,
    budget_plan,
    file_sha,
    training_loader,
    verify_manifest,
)
from models.mantis50.nextgen_data import (
    NEXTGEN_MIX_PERCENT,
    NEXTGEN_RECIPE,
    NEXTGEN_ROOT,
    build_role_weights_for_cfg,
    easy_domains_for_cfg,
    is_nextgen_recipe,
)
from models.mantis_turbo.config import MantisTurboDepthSchedule

VARIANTS = ("prime", "raptor", "hive")
HORIZONS = {"pilot": 100_000_000, "1b": 1_000_000_000, "full": 2_000_000_000}
MANIFEST_SHA256 = "2f623c4b590c17b8656b3f6cccf2d336e96b12e90d7a77c3a6449ac9d0a8832d"

# Percent of scheduled positions during the first 80% and final 20%.
# Keep domain order fixed. Each domain's shuffle seed depends on its index.
MIX_PERCENT = {
    "prose_dclm": (20, 12),
    "prose": (12, 8),
    "finemath": (18, 20),
    "science": (6, 4),
    "code": (14, 9),
    "lua_starcoder": (9, 7.5),
    "lua_oss": (0.5, 0.5),
    "prontoqa": (4.5, 5),
    "synth": (7.5, 7),
    "lua_exec": (3.5, 4.5),
    "lua_exec_pairs": (2.5, 3.5),
    "loop_fuel": (2.5, 12),
    "openfrontier": (0, 7),
}


@dataclass(frozen=True)
class TokenSpec:
    vocab_size: int = 8192
    eos_id: int = 1


@dataclass(frozen=True)
class Mantis50DataConfig:
    """The v3 loader key selects physical pools and sampling rules only.

    The schedule and both sets of weights belong to mantis50_v1. They do
    not come from the historical 1B Kestrel training configuration.
    """

    data_mix: ClassVar[str] = "v3_1b"
    model: ClassVar[TokenSpec] = TokenSpec()
    horizons: ClassVar[dict[str, int]] = HORIZONS
    data_recipe: str = "mantis50_v1"
    stage: str = "pilot"
    data_dir: str = V3_ROOT
    micro_batch_size: int = 4
    seed: int = 1729
    seq_len: int = 2048
    initial_batch_tokens: int = 32_768
    batch_tokens: int = 65_536
    val_every: int | None = None
    val_batches: int = 12
    ckpt_every: int = 2_000
    mask_eos_transitions: bool = True
    mask_all_eos_transitions: bool = False
    depth_schedule_mode: str = "ordered"
    reasoning_w_prompt: float = 0.25
    reasoning_w_answer: float = 6.0
    reasoning_w_eos: float = 1.0
    trace_w_prompt: float = 0.25
    trace_w_answer: float = 1.5
    trace_w_eos: float = 1.0
    domain_weights: dict[str, float] = field(init=False)
    cooldown_domain_weights: dict[str, float] = field(init=False)

    @property
    def recipe(self) -> str:
        return self.data_recipe

    def __post_init__(self):
        if self.data_recipe not in ("mantis50_v1", NEXTGEN_RECIPE):
            raise ValueError(f"Unknown data_recipe {self.data_recipe!r}")
        if self.stage not in self.horizons:
            raise ValueError(f"Unknown stage {self.stage!r}")
        if self.seq_len != 2048 or self.batch_tokens != 2 * self.initial_batch_tokens:
            raise ValueError("Use v3 2048-position rows and a twofold batch ramp")
        if self.micro_batch_size not in (2, 4):
            raise ValueError(
                "Use microbatch 2 or 4 to keep both sides of each pair together"
            )
        mix_table = NEXTGEN_MIX_PERCENT if is_nextgen_recipe(self) else MIX_PERCENT
        for i, key in enumerate(("domain_weights", "cooldown_domain_weights")):
            weights = {d: p[i] / 100 for d, p in mix_table.items()}
            if abs(math.fsum(weights.values()) - 1.0) > 1e-9 or any(w < 0 for w in weights.values()):
                raise ValueError(f"Invalid {key} in {self.recipe}")
            object.__setattr__(self, key, weights)

    @property
    def total_tokens(self):
        return self.horizons[self.stage]

    def domain_weights_at(self, seen):
        if seen < self.stable_end_tokens:
            return self.domain_weights
        return self.cooldown_domain_weights

    @property
    def warmup_tokens(self):
        return self.total_tokens * 3 // 100

    @property
    def easy_split_end_tokens(self):
        return self.total_tokens // 5

    @property
    def batch_ramp_tokens(self):
        # The depth scheduler expands one full block into two half batches.
        # Switching halfway through that block shifts the cooldown by one update.
        return (
            math.ceil(self.total_tokens * 0.30 / self.batch_tokens) * self.batch_tokens
        )

    @property
    def growth_tokens(self):
        return self.total_tokens * 65 // 100

    @property
    def stable_end_tokens(self):
        return self.total_tokens * 4 // 5

    def current_batch_tokens(self, seen):
        return (
            self.initial_batch_tokens
            if seen < self.batch_ramp_tokens
            else self.batch_tokens
        )

    @property
    def pre_growth_tokens(self):
        if self.depth_schedule_mode == "progressive":
            return self.total_tokens * 40 // 100
        return self.growth_tokens

    @property
    def depth_triple(self) -> tuple[int, int, int]:
        return (6, 9, 12)

    def build_depth_schedule(self):
        shallow, mid, deep = self.depth_triple
        return MantisTurboDepthSchedule(
            total_tokens=self.total_tokens,
            growth_tokens=self.growth_tokens,
            stable_end_tokens=self.stable_end_tokens,
            initial_batch_tokens=self.initial_batch_tokens,
            batch_tokens=self.batch_tokens,
            batch_ramp_tokens=self.batch_ramp_tokens,
            mode=self.depth_schedule_mode,  # type: ignore[arg-type]
            seed=self.seed,
            shallow_cycles=shallow,
            mid_cycles=mid,
            deep_cycles=deep,
        )


def check_manifest(cfg) -> str:
    digest = verify_manifest(cfg)
    if is_nextgen_recipe(cfg):
        if not digest:
            raise ValueError("nextgen_1b_v1 requires an audited MANIFEST.json")
        return digest
    if digest != MANIFEST_SHA256:
        raise ValueError("Mantis-50M requires the audited v3 manifest")
    return digest


def open_training_stream(cfg, checkpoint=None):
    """Preflight all physical splits, including those first used after the easy phase."""
    check_manifest(cfg)
    budget_plan(cfg, checkpoint)
    loader = training_loader(cfg, build_role_weights_for_cfg(cfg))
    if checkpoint is not None:
        loader.load_state_dict(checkpoint["loader_state"])
    return loader


def next_batch(cfg, loader, seen, device):
    """Use the pre-update position count at every curriculum boundary, including resume."""
    if seen >= cfg.total_tokens:
        raise StopIteration
    if seen >= cfg.easy_split_end_tokens:
        for domain in easy_domains_for_cfg(cfg):
            if domain in loader.active_splits and loader.active_splits[domain] != "train":
                loader.switch_domain_split(domain, "train")
    rows = cfg.current_batch_tokens(seen) // cfg.seq_len
    if rows != loader.global_batch_seqs:
        loader.set_global_batch_seqs(rows)
    weights = cfg.domain_weights_at(seen)
    if loader.weights != weights:
        loader.set_domain_weights(weights)
    return loader.next_step_batch(device=device)


def audit(cfg):
    from scripts.audit_kestrel_pretrain import replay

    manifest_sha = check_manifest(cfg)
    report = replay(cfg)
    for domain, stats in report["domains"].items():
        if (
            not stats["valid"]
            or abs(stats["slots"] - stats["target_slots"])
            > 2 * cfg.seq_len + cfg.batch_tokens
        ):
            raise ValueError(f"Missing or misallocated domain {domain}")
    for domain, stats in report["validation"].items():
        if (
            stats["distinct_rows"] != 48
            or stats["rows_seen_in_training"]
            or stats["complete_docs_16plus_seen_in_training"]
        ):
            raise ValueError(f"Validation check failed for {domain}")
    report.update(
        recipe=cfg.recipe,
        variants=VARIANTS,
        config=asdict(cfg),
        manifest_sha256=manifest_sha,
        loader_sha256=file_sha(Path("shared/data.py")),
        recipe_sha256=file_sha(Path(__file__)),
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=HORIZONS, required=True)
    parser.add_argument("--data-recipe", choices=("mantis50_v1", NEXTGEN_RECIPE), default="mantis50_v1")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data_dir = args.data_dir or (NEXTGEN_ROOT if args.data_recipe == NEXTGEN_RECIPE else V3_ROOT)
    cfg = Mantis50DataConfig(stage=args.stage, data_recipe=args.data_recipe, data_dir=data_dir)
    result = json.dumps(audit(cfg), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x") as dest:
            print(result, file=dest)
    else:
        print(result)


if __name__ == "__main__":
    main()
