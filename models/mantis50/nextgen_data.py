"""Next-Gen 1B Pretraining Data Specification (`nextgen_1b_v1`) from `plans/nextgen_1b_pretrain_plan.md`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from models.mantis_turbo.train import _build_role_weights as _build_mantis_role_weights
from shared.data import DEFAULT_UNIFORM_WEIGHTS, RoleWeights

NEXTGEN_RECIPE = "nextgen_1b_v1"
NEXTGEN_ROOT = str(Path.home() / "Projects/hula_shards/shards_8k_nextgen_v1")

# Exact 17-domain schedule: (stable 0-80%, cooldown 80-100%).
# Keep domain order fixed: each domain's deterministic shuffle seed depends on its index.
NEXTGEN_MIX_PERCENT: dict[str, tuple[float, float]] = {
    "prose_dclm": (19.0, 11.5),
    "prose": (11.0, 7.5),
    "finemath": (17.5, 19.5),
    "science": (5.5, 3.5),
    "code": (12.5, 8.5),
    "lua_starcoder_clean": (6.5, 5.0),
    "lua_oss": (2.5, 2.5),
    "lua_func_tests": (1.0, 1.5),
    "prontoqa": (5.0, 5.5),
    "lua_exec": (3.5, 4.5),
    "lua_exec_pairs": (3.0, 4.0),
    "reading_twins": (1.5, 2.0),
    "synth": (3.5, 2.5),
    "schema_tables_logs": (1.5, 1.5),
    "state_transitions": (1.5, 1.5),
    "loop_fuel_pretrain": (4.0, 15.5),
    "openfrontier": (1.0, 3.5),
}

NEXTGEN_EASY_DOMAINS: tuple[str, ...] = (
    "prontoqa",
    "lua_exec",
    "lua_exec_pairs",
    "reading_twins",
)
NEXTGEN_PAIRED_DOMAINS: tuple[str, ...] = (
    "prontoqa",
    "lua_exec_pairs",
    "reading_twins",
)
NEXTGEN_NO_VAL_DOMAINS: frozenset[str] = frozenset({"lua_exec_pairs"})

# Four role-weight tiers per `plans/nextgen_1b_pretrain_plan.md` Section 2.2
NEXTGEN_SHORT_REASONING_DOMAINS: frozenset[str] = frozenset(
    {"prontoqa", "lua_exec", "lua_exec_pairs", "reading_twins", "synth", "state_transitions"}
)
NEXTGEN_CODE_SCHEMA_DOMAINS: frozenset[str] = frozenset(
    {"lua_func_tests", "schema_tables_logs"}
)
NEXTGEN_TRACE_DOMAINS: frozenset[str] = frozenset(
    {"loop_fuel_pretrain", "openfrontier"}
)


def is_nextgen_recipe(cfg: Any) -> bool:
    return getattr(cfg, "data_recipe", getattr(cfg, "recipe", "mantis50_v1")) == NEXTGEN_RECIPE


def easy_domains_for_cfg(cfg: Any) -> tuple[str, ...]:
    if is_nextgen_recipe(cfg):
        return NEXTGEN_EASY_DOMAINS
    return ("prontoqa", "lua_exec", "lua_exec_pairs")


def build_role_weights_for_cfg(cfg: Any) -> dict[str, RoleWeights]:
    """Return exact 4-tier role weights for `nextgen_1b_v1`, or legacy Mantis-50M weights for `mantis50_v1`."""
    if not is_nextgen_recipe(cfg):
        return _build_mantis_role_weights(cfg)

    rw_short = RoleWeights(w_prompt=0.25, w_answer=5.0, w_eos=1.0)
    rw_code_schema = RoleWeights(w_prompt=0.35, w_answer=2.0, w_eos=1.0)
    rw_trace = RoleWeights(w_prompt=0.25, w_answer=1.5, w_eos=1.0)

    out: dict[str, RoleWeights] = {}
    for dom in cfg.domain_weights:
        if dom in NEXTGEN_SHORT_REASONING_DOMAINS:
            out[dom] = rw_short
        elif dom in NEXTGEN_CODE_SCHEMA_DOMAINS:
            out[dom] = rw_code_schema
        elif dom in NEXTGEN_TRACE_DOMAINS:
            out[dom] = rw_trace
        else:
            out[dom] = DEFAULT_UNIFORM_WEIGHTS
    return out
