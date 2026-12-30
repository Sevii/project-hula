"""Evaluation and promotion for the Loop30 and Gemma-48M 100M graft screen."""

import math

import numpy as np

from shared.evaluation.manifest import fingerprint
from shared.spectral_graft import prontoqa
from shared.spectral_graft.cohorts import bits_per_byte, build_cohorts
from shared.spectral_graft.pilot import tensor_hash
from shared.spectral_graft.rules import paired_effect

# Ordered spans and hashes from the frozen Kestrel v3 validation roster.
BPB_SHA256 = "08668e8204f0b1f8c2ce809706c4921ced6ee9f55018af86080f80b260ed6e23"
LUA_SHA256 = "591952ded6c7e2ce10b44535a217c12c7d4eacb6773d86e743fe87017190f195"
DOMAINS = {"prose": (13, 33565), "lua_starcoder": (17, 21854), "prontoqa": (105, 19224)}
PRIMARY = ("prose", "lua_starcoder")


def build_validation(cfg, tokenizer):
    """Build the historical BPB view and a separate complete, balanced reasoning view."""
    paired = prontoqa.validation_documents(cfg.data_dir, tokenizer)
    packed, info = build_cohorts(cfg, tokenizer)
    tokens, mask = packed["val"]
    return {"tokens": tokens, "mask": mask, "bytes": info["bytes"]}, paired


def score_bpb(model, frozen, *, forward_kwargs=None, batch_size=2):
    """Score all historical spans in one pass, retaining per-document bits for pairing."""
    sha = fingerprint(
        [tensor_hash(frozen[k]) for k in ("tokens", "mask")] + [frozen["bytes"]]
    )
    if sha != BPB_SHA256:
        raise ValueError("Frozen BPB cohort changed")
    bits = []
    legacy = bits_per_byte(
        model,
        frozen,
        forward_kwargs=forward_kwargs or {},
        batch_size=batch_size,
        document_bits=bits,
    )
    if len(bits) != sum(n for n, _ in DOMAINS.values()):
        raise ValueError("Missing BPB documents")
    docs = {}
    start = 0
    for domain, (n, _) in DOMAINS.items():
        docs[domain] = bits[start : start + n]
        start += n
    scores = {k: sum(docs[k]) / size for k, (_, size) in DOMAINS.items()}
    return {
        "cohort_sha256": sha,
        "prose_code_bpb": sum(sum(docs[d]) for d in PRIMARY)
        / sum(DOMAINS[d][1] for d in PRIMARY),
        "domain_bpb": scores,
        "legacy_overall_bpb": legacy,
        "document_bits": docs,
    }


def validation_losses(losses, weights):
    """Consume evaluate_val_losses and the resolved validation mix, including folded Lua pairs."""
    if "prontoqa" not in weights or any(
        not math.isfinite(w) or w < 0 for w in weights.values()
    ):
        raise ValueError("Invalid validation mix")
    terms = {d: losses["val_loss_" + d] * w for d, w in weights.items() if w}
    other = sum(w for d, w in weights.items() if d != "prontoqa")
    if other <= 0 or not all(math.isfinite(x) and x >= 0 for x in terms.values()):
        raise ValueError("Invalid validation losses")
    full = sum(terms.values()) / sum(weights.values())
    if not math.isclose(full, losses["val_loss"], abs_tol=1e-7):
        raise ValueError("Validation mix does not reproduce the full loss")
    return {
        "weighted_loss": full,
        "weighted_loss_without_prontoqa": sum(
            v for d, v in terms.items() if d != "prontoqa"
        )
        / other,
        "mix_sha256": fingerprint(weights),
    }


def _check_lua(lua):
    if len(lua) != 600 or fingerprint([r["pair_id"] for r in lua]) != LUA_SHA256:
        raise ValueError("Lua roster changed")


def score_final(
    model, frozen, paired_docs, losses, weights, lua, *, forward_kwargs=None
):
    """Combine final raw validation and Lua execution with BPB and paired reasoning."""
    _check_lua(lua)
    if (
        len(paired_docs) != 2 * prontoqa.PAIR_COUNT
        or prontoqa.roster_hash(paired_docs) != prontoqa.ROSTER_SHA256
    ):
        raise ValueError("Expected both sides of all 588 PrOntoQA pairs")
    rows = prontoqa.score_documents(model, paired_docs, forward_kwargs=forward_kwargs)
    return {
        **score_bpb(model, frozen, forward_kwargs=forward_kwargs),
        **validation_losses(losses, weights),
        "prontoqa": prontoqa.summarize(paired_docs, rows),
        "lua": lua,
    }


def paired_gain(reference, trial, seed=1729):
    """The total sampled bytes cancel in each paired ratio of pooled BPBs."""
    rng = np.random.default_rng(seed)
    totals = np.zeros((10000, 2))
    for d in PRIMARY:
        pair = np.column_stack([arm["document_bits"][d] for arm in (reference, trial)])
        if (
            pair.shape != (DOMAINS[d][0], 2)
            or not np.isfinite(pair).all()
            or (pair <= 0).any()
        ):
            raise ValueError(f"Invalid {d} document bits")
        totals += pair[rng.integers(len(pair), size=(len(totals), len(pair)))].sum(
            axis=1
        )
    gains = 100 * (1 - totals[:, 1] / totals[:, 0])
    return {
        "gain_pct": 100 * (1 - trial["prose_code_bpb"] / reference["prose_code_bpb"]),
        "ci95_pct": np.percentile(gains, [2.5, 97.5]).tolist(),
    }


def compare(reference, trial, *, seed=1729):
    """Use for F vs S, then F vs E. Reasoning and legacy aggregates are diagnostics."""
    if (
        reference["cohort_sha256"] != BPB_SHA256
        or trial["cohort_sha256"] != BPB_SHA256
        or reference["mix_sha256"] != trial["mix_sha256"]
    ):
        raise ValueError("Different evaluation cohorts or validation weights")
    for arm in (reference, trial):
        for field in ("prose_code_bpb", "weighted_loss_without_prontoqa"):
            if not math.isfinite(arm[field]) or arm[field] <= 0:
                raise ValueError(f"Invalid {field}")
        _check_lua(arm["lua"])
    bpb = paired_gain(reference, trial, seed)
    lua = paired_effect(trial["lua"], reference["lua"], seed)
    loss_gain = 100 * (
        1
        - trial["weighted_loss_without_prontoqa"]
        / reference["weighted_loss_without_prontoqa"]
    )
    flags = []
    if bpb["gain_pct"] <= 0 or bpb["ci95_pct"][0] <= 0:
        flags.append("prose_code_bpb")
    if loss_gain <= 0:
        flags.append("weighted_loss_without_prontoqa")
    for d in PRIMARY:
        base, new = (r["domain_bpb"][d] for r in (reference, trial))
        if not (math.isfinite(base) and base > 0 and math.isfinite(new) and new > 0):
            raise ValueError(f"Invalid {d} BPB")
        if new > base * 1.01:
            flags.append(d)
    if lua["ci95_pp"][1] < 0:
        flags.append("lua_execution")
    return {
        "advance": not flags,
        "flags": flags,
        "prose_code_bpb": bpb,
        "weighted_loss_without_prontoqa_gain_pct": loss_gain,
        "lua_execution": lua,
        "prontoqa": prontoqa.paired_difference(
            reference["prontoqa"], trial["prontoqa"], seed
        ),
    }
