"""One paired 300M experiment, run from a checksummed stage on one H100."""

import argparse
import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from models.kestrel25.data import budget_plan
from models.kestrel25.recovery import load_checkpoint
from models.kestrel50.config import (
    KESTREL50_EXACT_PARAMS,
    Kestrel50ModelConfig,
    Kestrel50TrainConfig,
)
from models.kestrel50.model import Kestrel50Transformer
from models.kestrel50.train import kestrel50_custom_kernels
from models.mantis50.data import check_manifest
from models.mantis50.training import run_training
from scripts import kestrel_bc as prior
from scripts.kestrel_bc import read, write
from scripts.kestrel_starter import TOKENIZER, qwen_pair
from scripts.stage_kestrel50_graft import AUDIT, sha
from shared.evaluation.manifest import fingerprint
from shared.spectral_graft.cohorts import DOMAINS, scored_bytes
from shared.spectral_graft.pilot import install, inventory, make_patch
from shared.spectral_graft.rules import paired_effect

SEED = 1730
DATA = Path("/tmp/shards_8k_kestrel_v3")
ARMS = ("S", "Q")
COHORTS = ("all", "reserved")
TARGETS = (30, 90, 150, 200, 240, 270, 300)
END = 300_023_808


@dataclass(frozen=True)
class PairConfig(Kestrel50TrainConfig):
    # Scope the horizon to this experiment. Ordinary pilots and continuations stay unchanged.
    horizons: ClassVar = {**Kestrel50TrainConfig.horizons, "graft300": 300_000_000}
    initial_weights: str = ""
    experiment_sha256: str = ""


def recipe(root, arm, *, initial="", resume=None):
    if arm not in ARMS:
        raise ValueError("Unexpected arm")
    return PairConfig(
        model=Kestrel50ModelConfig(grad_checkpoint_burrow=False),
        kernels=kestrel50_custom_kernels(),
        stage="graft300",
        seed=SEED,
        runs_dir=str(root),
        run_name=arm,
        data_dir=str(DATA),
        initial_weights=initial,
        experiment_sha256=sha("stage.json") if initial else "",
        resume_from=str(resume) if resume else None,
        depth_schedule_mode="progressive",
        load_balance_warmup_eta=0.005,
        zero_center_balance_bias=True,
        horizon_scaled_ema=True,
        ckpt_c12_only=False,
        mask_all_eos_transitions=True,
        ckpt_every=1000,
        retry_nonfinite=True,
    )


def milestones(cfg):
    schedule = cfg.build_depth_schedule()
    seen = 0
    result = {0: 0, 1: cfg.initial_batch_tokens}
    for i in range(1, len(schedule) + 1):
        end = seen + cfg.current_batch_tokens(seen)
        if any(seen < m * 1_000_000 <= end for m in TARGETS):
            result[i] = end
        seen = end
    if len(schedule) != 5952 or seen != END or len(result) != len(TARGETS) + 2:
        raise ValueError("Unexpected training horizon")
    return result


@torch.no_grad()
def patches(cfg, q):
    torch.manual_seed(cfg.seed)
    base = Kestrel50Transformer(cfg.model, cfg.kernels)
    if base.count_parameters() != KESTREL50_EXACT_PARAMS:
        raise ValueError("Wrong model size")
    graft = copy.deepcopy(base)
    ids = q["ids"]
    if q["qwen"].shape != (6850, 128) or q["fit"] != 5480:
        raise ValueError("Wrong Qwen projection")
    rows, _ = qwen_pair(base.tok_emb.weight, ids, q["qwen"], q["perm"], q["fit"])
    graft.tok_emb.weight[ids, :128] = rows[ids]
    changed = (
        (base.tok_emb.weight != graft.tok_emb.weight).any(dim=1).nonzero().flatten()
    )
    if not torch.equal(changed, ids.sort().values):
        raise ValueError("Unexpected changed token rows")
    return {
        "S": make_patch(base, base, "S", 128),
        "Q": make_patch(graft, base, "Q", 128),
    }


def layout(sets, roster, name, tokenizer):
    """Recover whole document boundaries in exactly the packed validation order."""
    c = sets[name]
    docs = []
    for i, row in enumerate(c["tokens"]):
        start = 0
        for end in (row == 1).nonzero().flatten().tolist():
            ids = row[start:end].tolist()
            if len(ids) < 2 or not c["mask"][i, start + 1 : end].all():
                raise ValueError("Unexpected scored span")
            if name == "all":
                (domain,) = (d for d in DOMAINS if sets[d]["mask"][i, start + 1])
            else:
                domain, *_, checksum = roster[len(docs)]
                if checksum != fingerprint(ids):
                    raise ValueError("Reserved document order changed")
            docs.append(
                {
                    "id": fingerprint(ids),
                    "domain": domain,
                    "bytes": scored_bytes(tokenizer, ids),
                    "count": len(ids) - 1,
                }
            )
            start = end + 1
    if (
        not docs
        or any(d["bytes"] <= 0 for d in docs)
        or sum(d["count"] for d in docs) != int(c["mask"].sum())
        or sum(d["bytes"] for d in docs) != c["bytes"]
    ):
        raise ValueError("Invalid document accounting")
    return docs


def prepare(root):
    cfg = recipe(root, "S")
    pins = read(Path(AUDIT))
    stage = read(Path("stage.json"))
    for name, expected in stage["files"].items():
        if sha(name) != expected:
            raise ValueError(f"Source or input changed: {name}")
    if check_manifest(cfg) != pins["manifest_sha256"]:
        raise ValueError("Wrong dataset")
    tok = Tokenizer.from_file(str(TOKENIZER))
    sets, roster = prior.cohorts(prior.recipe(DATA, 100, SEED), tok, pins)
    if fingerprint(roster) != pins["reserved_sha256"] or sets["all"]["bytes"] != 74643:
        raise ValueError("Changed validation roster")
    docs = {k: layout(sets, roster, k, tok) for k in COHORTS}
    if {d["id"] for d in docs["all"]} & {d["id"] for d in docs["reserved"]}:
        raise ValueError("Overlapping evaluation sets")
    pair = patches(cfg, torch.load("qwen.pt", weights_only=True, map_location="cpu"))
    inputs = root / "inputs.pt"
    torch.save({"patches": pair, "sets": sets, "docs": docs}, inputs)
    meta = {
        "stage": stage,
        "data_sha256": pins["manifest_sha256"],
        "seed": SEED,
        "torch": str(torch.__version__),
        "inputs_sha256": sha(inputs),
        "initial": {a: p["result_hash"] for a, p in pair.items()},
        "milestones": milestones(cfg),
        "pools": budget_plan(cfg),
        "validation": {
            k: {
                "documents": len(docs[k]),
                "bytes": sets[k]["bytes"],
                "hash": fingerprint(docs[k]),
            }
            for k in COHORTS
        },
    }
    write(root / "manifest.json", meta)
    print("Prepared", meta["validation"], meta["initial"], flush=True)


def inputs(root):
    meta = read(root / "manifest.json")
    path = root / "inputs.pt"
    if sha(path) != meta["inputs_sha256"] or read(Path("stage.json")) != meta["stage"]:
        raise ValueError("Prepared inputs changed")
    return torch.load(path, weights_only=True, map_location="cpu")


@torch.no_grad()
def score(model, cohort, docs):
    """Evaluate masked next-token likelihoods in bits, preserving each document."""
    was_training = model.training
    model.eval()
    dev = model.tok_emb.weight.device
    chunks = []
    try:
        for x, m in zip(
            cohort["tokens"].split(2), cohort["mask"].split(2), strict=True
        ):
            ids = x.to(dev)
            valid = m[:, 1:].to(dev)
            with torch.autocast(
                dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
            ):
                logits = model(
                    ids[:, :-1], cycles=12, intra_doc_mask=True, use_flex_mask=False
                )[0]
            chunks.append(
                F.cross_entropy(
                    logits[valid].float(), ids[:, 1:][valid], reduction="none"
                )
                .double()
                .cpu()
            )
    finally:
        model.train(was_training)
    bits = torch.cat(chunks) / math.log(2)
    if not bits.isfinite().all():
        raise ValueError("Nonfinite BPB")
    totals = [float(t.sum()) for t in bits.split([d["count"] for d in docs])]
    return {"bpb": sum(totals) / cohort["bytes"], "bits": totals}


class Experiment:
    def __init__(self, root, cfg, bundle):
        self.cfg = cfg
        self.patch = bundle["patches"][cfg.run_name]
        self.cohort = bundle["sets"]["all"]
        self.docs = bundle["docs"]["all"]
        self.path = root / cfg.run_name / "curve.json"
        self.curve = read(self.path) if cfg.resume_from else {}
        self.reference = read(root / "S/curve.json") if cfg.run_name == "Q" else None
        self.steps = milestones(cfg)
        self.resuming = bool(cfg.resume_from)

    def initialize(self, model):
        install(model, self.patch)

    def measure(self, model, loader, schedule, step, seen):
        if step not in self.steps and not self.resuming:
            return
        if self.steps.get(step, seen) != seen or schedule.cursor != step:
            raise ValueError("Unexpected schedule state")
        key = str(step)
        trace = fingerprint(
            [loader.state_dict(), schedule.state_dict(), loader.rows_used]
        )
        if self.reference is not None and self.reference[key]["trace"] != trace:
            raise ValueError(f"Unpaired training stream at {step}")
        if self.resuming:
            self.resuming = False
            self.curve = {k: v for k, v in self.curve.items() if int(k) <= step}
            if key in self.curve and trace != self.curve[key]["trace"]:
                raise ValueError("Resume changed the training stream")
            if (
                step == 1
                and fingerprint(inventory(model)) != self.curve[key]["weights"]
            ):
                raise ValueError("Checkpoint did not restore step-one weights")
            print(f"Verified resume {self.cfg.run_name} step {step}", flush=True)
            return
        item = {"trace": trace, "positions": seen}
        if step == 1:
            item["weights"] = fingerprint(inventory(model))
        else:
            item["bpb"] = score(model, self.cohort, self.docs)["bpb"]
        self.curve[key] = item
        write(self.path, self.curve)
        print(
            f"Paired {self.cfg.run_name} step {step} positions {seen} {item}",
            flush=True,
        )


def train(root, arm, first):
    bundle = inputs(root)
    checkpoint = None if first else root / arm / "ckpt_step_1.pt"
    cfg = recipe(
        root, arm, initial=bundle["patches"][arm]["result_hash"], resume=checkpoint
    )
    run_training(
        cfg,
        Kestrel50Transformer,
        experiment=Experiment(root, cfg, bundle),
        pause_after=1 if first else None,
    )


class LuaAdapter:
    """Use the existing fixed Lua prompts and scorer with the 50M depth keyword."""

    def __init__(self, model):
        self.model = model
        self.tok_emb = model.tok_emb

    def generate_asymmetric(self, x, n, *, r_burrow_answer, eos_id):
        return self.model.generate_asymmetric(
            x, n, cycles_answer=r_burrow_answer, eos_id=eos_id
        )


def evaluate(root, arm):
    bundle = inputs(root)
    cfg = recipe(root, arm, initial=bundle["patches"][arm]["result_hash"])
    folder = root / arm
    summary = read(folder / "summary.json")
    curve = read(folder / "curve.json")
    state = load_checkpoint(folder / "ckpt_final.pt", arch=cfg.model.arch)
    if (
        state["step"] != 5952
        or state["tokens_seen"] != END
        or summary["tokens_seen"] != END
        or state["train_config"]["initial_weights"] != cfg.initial_weights
        or set(curve) != set(map(str, milestones(cfg)))
    ):
        raise ValueError("Incomplete arm")
    model = Kestrel50Transformer(cfg.model, cfg.kernels)
    model.load_state_dict(state["model_state_dict"], strict=True)
    del state
    model.cuda().eval()
    scores = {k: score(model, bundle["sets"][k], bundle["docs"][k]) for k in COHORTS}
    if abs(scores["all"]["bpb"] - curve["5952"]["bpb"]) > 0.0002:
        raise ValueError("Raw checkpoint BPB mismatch")
    lua = prior.score_lua(LuaAdapter(model), Tokenizer.from_file(str(TOKENIZER)))
    write(folder / "lua.json", lua)
    domains = {}
    for d in DOMAINS:
        parts = [
            (doc["bytes"], bits)
            for doc, bits in zip(
                bundle["docs"]["all"], scores["all"]["bits"], strict=True
            )
            if doc["domain"] == d
        ]
        domains[d] = sum(b for _, b in parts) / sum(n for n, _ in parts)
    result = {
        "scores": scores,
        "weighted_loss": summary["final_val"]["val_loss_c12"],
        "domain_bpb": domains,
        "lua": sum(x["both"] for x in lua),
        "positions": summary["tokens_seen"],
        "elapsed_s": summary["elapsed_s"],
    }
    write(folder / "metrics.json", result)
    print("Scored", arm, domains, result["lua"], flush=True)


def interval(docs, scratch, graft):
    """Paired whole-document resampling, stratified by domain. Byte totals cancel."""
    rng = np.random.default_rng(SEED)
    totals = np.zeros((10000, 2))
    pairs = np.column_stack((scratch["bits"], graft["bits"]))
    if len(pairs) != len(docs) or not np.isfinite(pairs).all():
        raise ValueError("Unpaired losses")
    for d in DOMAINS:
        group = pairs[[i for i, doc in enumerate(docs) if doc["domain"] == d]]
        if not len(group):
            raise ValueError("Missing validation domain")
        for offset in range(0, len(totals), 500):
            idx = rng.integers(len(group), size=(500, len(group)))
            totals[offset : offset + 500] += group[idx].sum(axis=1)
    dist = 100 * (1 - totals[:, 1] / totals[:, 0])
    return {
        "scratch": scratch["bpb"],
        "qwen": graft["bpb"],
        "gain_pct": 100 * (1 - graft["bpb"] / scratch["bpb"]),
        "ci95_pct": np.percentile(dist, [2.5, 97.5]).tolist(),
    }


def verdict(gains, s, q, lua):
    flags = []
    if q["weighted_loss"] > 1.005 * s["weighted_loss"]:
        flags.append("weighted_loss")
    for d in DOMAINS:
        if q["domain_bpb"][d] > 1.01 * s["domain_bpb"][d]:
            flags.append(d)
    if lua["ci95_pp"][1] < 0:
        flags.append("lua")
    if flags or all(gains[k]["ci95_pct"][1] < 0 for k in COHORTS):
        return "set aside", flags
    if all(gains[k]["ci95_pct"][0] > 0 for k in COHORTS):
        return "promising", flags
    return "inconclusive", flags


def compare(root):
    bundle = inputs(root)
    s, q = [read(root / a / "metrics.json") for a in ARMS]
    curves = {a: read(root / a / "curve.json") for a in ARMS}
    if any(
        row["trace"] != curves["Q"][key]["trace"] for key, row in curves["S"].items()
    ):
        raise ValueError("Unmatched data traces")
    gains = {
        k: interval(bundle["docs"][k], s["scores"][k], q["scores"][k]) for k in COHORTS
    }
    lua = paired_effect(read(root / "Q/lua.json"), read(root / "S/lua.json"), SEED)
    decision, flags = verdict(gains, s, q, lua)
    result = {
        "decision": decision,
        "flags": flags,
        "gains": gains,
        "lua_effect": lua,
        "curves": curves,
        "arms": {"S": s, "Q": q},
        "docs": bundle["docs"],
        "manifest": read(root / "manifest.json"),
    }
    write(root / "comparison.json", result)
    print(decision, flags, gains, lua, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["prepare", "first", "finish", "evaluate", "compare"]
    )
    p.add_argument("root", type=Path)
    p.add_argument("--arm", choices=ARMS)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "compare":
        compare(args.root)
    else:
        if (
            not args.arm
            or torch.cuda.device_count() != 1
            or "H100" not in torch.cuda.get_device_name()
        ):
            raise RuntimeError("Expected an arm and one H100")
        if args.action == "evaluate":
            evaluate(args.root, args.arm)
        else:
            train(args.root, args.arm, args.action == "first")


if __name__ == "__main__":
    main()
