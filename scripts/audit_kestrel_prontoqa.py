"""Reconcile Kestrel BPB, full validation logs and the paired PrOntoQA rescore."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("outputs/spectral_graft/prontoqa_check")
AUDITS = Path("docs/audits")
P = "prontoqa"
PAIRS = [("Q512", "Q128"), ("GPSs", "GPS")]
PARTS = ("facts", "question_and_answer_prefix", "label")


def read(tag):
    return json.loads((AUDITS / f"kestrel25_{tag}_v1.json").read_text())


def get_archives():
    bc = read("h100_bc")
    init = json.loads((AUDITS / "kestrel25_spectral_v1_init.json").read_text())
    sizes = {k: v["bytes"] for k, v in init["counts"].items()}
    arms = dict(bc["arms"])
    manifest = read("qwen_width")["manifest"]
    if (
        bc["seed"] != 1729
        or bc["cohort_sha256"] != init["cohort_hash"]
        or bc["data_sha256"] != manifest["manifest_sha256"]
    ):
        raise ValueError("Different training recipe or BPB roster")
    for tag in ("qwen_width", "gemma_base_width", "gemma_ffn"):
        data = read(tag)
        meta = data["manifest"]
        if (
            data["bytes"] != sizes
            or meta["seed"] != bc["seed"]
            or meta["cohort_hash"] != bc["cohort_sha256"]
            or meta["cohorts_sha256"] != manifest["cohorts_sha256"]
            or meta["manifest_sha256"] != bc["data_sha256"]
        ):
            raise ValueError(f"Mismatched cohort in {tag}")
        for k, v in data["arms"].items():
            if k in arms and arms[k]["document_bits"] != v["document_bits"]:
                raise ValueError(f"Reference changed for {k}")
            arms[k] = v
    weights = manifest["schedules"]["100"]["config"]["domain_weights"].copy()
    weights["lua_exec"] += weights.pop("lua_exec_pairs")
    return arms, sizes, weights, manifest


def summarize_arm(arm, metrics, sizes, weights):
    scores = metrics["domain_bpb"]
    if "document_bits" in metrics:
        for domain, n in sizes.items():
            if not math.isclose(
                sum(metrics["document_bits"][domain]) / n, scores[domain], abs_tol=1e-10
            ):
                raise ValueError(f"Inconsistent per-document bits for {arm}")
    bits = {k: scores[k] * n for k, n in sizes.items()}
    pooled = (sum(bits.values()) - bits[P]) / (sum(sizes.values()) - sizes[P])
    bpb = sum(bits.values()) / sum(sizes.values())
    if abs(bpb - metrics["raw_bpb"]) > 0.0002:
        raise ValueError(f"Aggregate BPB discrepancy for {arm}")
    log = (ROOT / f"{arm}.jsonl").read_bytes()
    full = [
        e
        for line in log.splitlines()
        if "val_loss_prontoqa" in (e := json.loads(line)) and not e.get("is_ema")
    ]
    last = full[-1]
    loss = sum(w * last["val_loss_" + d] for d, w in weights.items()) / sum(
        weights.values()
    )
    if (
        last["tokens_seen"] != metrics["positions"]
        or not math.isclose(loss, metrics["weighted_loss"], abs_tol=1e-8)
        or last["val_loss_rb12"] != last["val_loss"]
    ):
        raise ValueError(f"Wrong evaluation log for {arm}")
    weight = weights[P] / sum(weights.values())
    return {
        "log_sha256": hashlib.sha256(log).hexdigest(),
        "raw_bpb": metrics["raw_bpb"],
        "reconstructed_bpb": bpb,
        "prose_lua_bpb": pooled,
        "prontoqa_bpb": scores[P],
        "weighted_loss": loss,
        "weighted_loss_without_prontoqa": (loss - weight * last["val_loss_prontoqa"])
        / (1 - weight),
        "prontoqa_loss": last["val_loss_prontoqa"],
        "prontoqa_curve": [[e["tokens_seen"], e["val_loss_prontoqa"]] for e in full],
    }


def sensitivity(a, b, weight):
    delta = a["prose_lua_bpb"] - b["prose_lua_bpb"]
    dp = a["prontoqa_bpb"] - b["prontoqa_bpb"]
    return {
        "prose_lua_contribution": (1 - weight) * delta,
        "prontoqa_contribution": weight * dp,
        "break_even_weight": delta / (delta - dp) if delta * dp < 0 else None,
        "relative_change_pct": {
            key: 100 * (a[key] / b[key] - 1)
            for key in (
                "raw_bpb",
                "prose_lua_bpb",
                "prontoqa_bpb",
                "weighted_loss",
                "weighted_loss_without_prontoqa",
            )
        },
    }


def rescore_info(arm, reference):
    info = json.loads((ROOT / f"{arm}.scores.json").read_text())
    rows = info.pop("rows")
    bits = np.array([r["bits"] for r in rows]).reshape(588, 2, 3)
    sizes = np.array([r["bytes"] for r in rows]).reshape(588, 2, 3)
    correct = np.array([r["correct"] for r in rows]).reshape(588, 2)
    frozen_bpb = bits[:105, 0].sum() / sizes[:105, 0].sum()
    if abs(frozen_bpb - reference["prontoqa_bpb"]) > 0.005:
        raise ValueError(f"CPU BPB does not reproduce the H100 result for {arm}")
    # Each question and its flipped answer share a sampling unit.
    sample = np.random.default_rng(1729).integers(
        0, len(correct), (10000, len(correct)), dtype=np.int32
    )
    clauses = np.array([r["clauses"] for r in rows]).reshape(588, 2)
    if not np.array_equal(clauses[:, 0], clauses[:, 1]):
        raise ValueError("Mismatched clause counts in a pair")
    difficulty = {}
    for count in np.unique(clauses):
        group = correct[clauses[:, 0] == count]
        difficulty[str(count)] = {
            "pairs": len(group),
            "both_correct": int(group.all(axis=1).sum()),
            "both_wrong": int((~group).all(axis=1).sum()),
            "accuracy_pct": 100 * group.mean(),
        }
    info.update(
        {
            "frozen_bpb": frozen_bpb,
            "balanced_bpb": bits.sum() / sizes.sum(),
            "true_bpb": bits[:, 0].sum() / sizes[:, 0].sum(),
            "false_bpb": bits[:, 1].sum() / sizes[:, 1].sum(),
            "balanced_bpb_without_label": bits[:, :, :2].sum() / sizes[:, :, :2].sum(),
            "mean_label_bits": float(bits[:, :, 2].mean()),
            "frozen_correct_true": int(correct[:105, 0].sum()),
            "correct_true": int(correct[:, 0].sum()),
            "correct_false": int(correct[:, 1].sum()),
            "both_correct": int(correct.all(axis=1).sum()),
            "both_wrong": int((~correct).all(axis=1).sum()),
            "accuracy_pct": 100 * correct.mean(),
            "accuracy_ci95_pct": interval(
                100 * correct.mean(axis=1)[sample].mean(axis=1)
            ),
            "by_fact_count": difficulty,
            "balanced_bits_by_part": dict(
                zip(PARTS, bits.sum(axis=(0, 1)).tolist(), strict=True)
            ),
            "pairs_with_same_first_token": sum(
                a["first"] == b["first"]
                for a, b in zip(rows[::2], rows[1::2], strict=True)
            ),
            "first_token_outside_labels": sum(
                r["first"] not in (3517, 440) for r in rows
            ),
        }
    )
    return info, bits, correct, sizes


def interval(samples):
    return np.quantile(samples, [0.025, 0.975]).tolist()


def paired_contrast(a, b, sizes, archived):
    # Every resample keeps both sides of a pair and all arms together.
    _, bits_a, correct_a, _ = a
    _, bits_b, correct_b, _ = b
    delta = bits_a - bits_b
    pair_delta = delta.sum(axis=(1, 2))
    right = correct_a.all(axis=1).astype(int) - correct_b.all(axis=1).astype(int)
    idx = np.random.default_rng(1729).integers(
        0, len(right), (10000, len(right)), dtype=np.int32
    )
    accuracy = correct_a.mean(axis=1) - correct_b.mean(axis=1)

    def shares(d):
        return dict(
            zip(
                PARTS,
                (100 * d.reshape(-1, 3).sum(axis=0) / d.sum()).tolist(),
                strict=True,
            )
        )

    return {
        "frozen_docs_favoring_reference": int((archived > 0).sum()),
        "largest_frozen_doc_fraction": float(archived.max() / archived.sum()),
        "frozen_bpb_gap_shares_pct": shares(delta[:105, 0]),
        "balanced_bpb_gap_shares_pct": shares(delta),
        "balanced_bit_differences": dict(
            zip(PARTS, delta.sum(axis=(0, 1)).tolist(), strict=True)
        ),
        "balanced_bpb_difference": pair_delta.sum() / sizes.sum(),
        "balanced_bpb_difference_ci95": interval(
            pair_delta[idx].sum(axis=1) / sizes.sum(axis=(1, 2))[idx].sum(axis=1)
        ),
        "other_483_pairs_bpb_difference": pair_delta[105:].sum() / sizes[105:].sum(),
        "both_correct_difference_pp": 100 * right.mean(),
        "both_correct_difference_ci95_pp": interval(100 * right[idx].mean(axis=1)),
        "answer_accuracy_difference_pp": 100 * accuracy.mean(),
        "answer_accuracy_difference_ci95_pp": interval(
            100 * accuracy[idx].mean(axis=1)
        ),
    }


def main():
    arms, sizes, weights, meta = get_archives()
    scores = {k: summarize_arm(k, v, sizes, weights) for k, v in arms.items()}
    w = sizes[P] / sum(sizes.values())
    contrasts = PAIRS + [
        ("GPS", "G512"),
        ("GPSs", "G512"),
        ("Spec_100M", "Q128"),
        ("Q_90M", "S_90M"),
        ("G512", "G128"),
    ]
    contrasts += [(arm, "S") for arm in arms if arm != "S"]
    p = np.array([[s["prontoqa_bpb"], s["prontoqa_loss"]] for s in scores.values()])
    local = {k: rescore_info(k, scores[k]) for k in ("Q128", "Q512", "GPS", "GPSs")}
    n = local["Q128"][3]
    if any(not np.array_equal(v[3], n) for v in local.values()):
        raise ValueError("Different validation pairs across models")
    report = {
        "seed": meta["seed"],
        "cohort_sha256": meta["cohort_hash"],
        "bytes": sizes,
        "prontoqa_byte_weight": w,
        "prontoqa_validation_loss_weight": weights[P],
        "arms": scores,
        "prontoqa_bpb_vs_trainer_loss_pearson_r": np.corrcoef(p.T)[0, 1],
        "fraction_of_Q128_gain_recovered_by_Spec": {
            k: (scores["S"][k] - scores["Spec_100M"][k])
            / (scores["S"][k] - scores["Q128"][k])
            for k in ("raw_bpb", "prose_lua_bpb", "weighted_loss_without_prontoqa")
        },
        "differences": "First minus second. Negative loss or BPB differences favor the first arm.",
        "sensitivity": {
            f"{a}_vs_{b}": sensitivity(scores[a], scores[b], w) for a, b in contrasts
        },
        "rescore": {
            "mode": "CPU FP32, raw at 12 cycles, two greedy label tokens",
            "pairs": len(n),
            "frozen_true_only_docs": 105,
            "frozen_bytes_by_part": dict(
                zip(PARTS, n[:105, 0].sum(axis=0).tolist(), strict=True)
            ),
            "balanced_bytes_by_part": dict(
                zip(PARTS, n.sum(axis=(0, 1)).tolist(), strict=True)
            ),
            "arms": {k: v[0] for k, v in local.items()},
            "contrasts": {
                f"{a}_vs_{b}": paired_contrast(
                    local[a],
                    local[b],
                    n,
                    np.array(arms[a]["document_bits"][P]) - arms[b]["document_bits"][P],
                )
                for a, b in PAIRS
            },
        },
    }
    (AUDITS / "kestrel25_prontoqa_v1.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
