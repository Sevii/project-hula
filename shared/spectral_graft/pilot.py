"""Opt-in, hash-pinned Kestrel pilot inputs. A resume always restores training state."""

import hashlib
import time
from pathlib import Path

import torch

from shared.evaluation.manifest import digest, fingerprint
from shared.spectral_graft.cohorts import bits_per_byte

EMB = "base.tok_emb.weight"
ROWS = tuple(
    f"base.{block}.{name}.weight"
    for block in ("prelude", "sync_core")
    for name in ("wo", "w_down")
)
ARMS = {"A": (), "B": (EMB,), "C": (EMB, *ROWS), "D": (EMB, *ROWS)}
# Keep the original four-arm runner's iteration and artifact format unchanged.
STARTER_FORMAT = "kestrel-spectral-starter-v1"
STARTER_RANKS = {"S": 64, "Q": 128, "Qs": 128, "RE": 64, "RF": 64, "ME": 64}
BC_FORMAT = "kestrel-spectral-bc-v1"
WIDTH_FORMAT = "kestrel-spectral-width-v1"
WIDTH_RANKS = {"S": 64, "Q64": 64, "Q": 128, "Q256": 256, "Q512": 512}
GEMMA_FORMAT = "kestrel-spectral-gemma-base-v1"
GEMMA_RANKS = {"S": 64, "G128": 128, "G512": 512}
FFN_FORMAT = "kestrel-spectral-gemma-ffn-v1"
FFN_ARMS = ("GP", "GPS", "GPSs")
FFN_RANKS = {"S": 64, "G512": 512, **dict.fromkeys(FFN_ARMS, 512)}
FFN_WEIGHTS = tuple(
    f"base.{block}.w_{name}.weight"
    for block in ("prelude", "sync_core")
    for name in ("gate", "up", "down")
)
BC_RANKS = {
    "S": 64,
    "Q": 128,
    "Qs": 128,
    "RMS": 128,
    "Spec": 128,
    "Q64": 64,
    "Qs64": 64,
}
LAYOUTS = {
    **ARMS,
    "S": (),
    "Q": (EMB,),
    "Qs": (EMB,),
    "RE": (EMB,),
    "RF": (EMB, *ROWS),
    "ME": (EMB,),
    **{arm: (EMB,) for arm in BC_RANKS if arm not in STARTER_RANKS},
    **{arm: (EMB,) for arm in WIDTH_RANKS if arm not in BC_RANKS},
    **{arm: (EMB,) for arm in GEMMA_RANKS if arm != "S"},
    "GP": (EMB, *FFN_WEIGHTS[:3]),
    "GPS": (EMB, *FFN_WEIGHTS),
    "GPSs": (EMB, *FFN_WEIGHTS),
}


def tensor_hash(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def inventory(model):
    return {k: tensor_hash(v) for k, v in model.state_dict().items()}


def selected(model, arm, rank):
    params = dict(model.named_parameters())
    if arm in FFN_ARMS:
        if rank != 512 or model.cfg.d_model != rank:
            raise ValueError("Gemma FFNs require full-width embeddings")
        return {k: params[k] for k in LAYOUTS[arm]}
    return {
        k: (params[k][:, :rank] if k == EMB else params[k][:rank]) for k in LAYOUTS[arm]
    }


@torch.no_grad()
def make_patch(model, baseline, arm, rank):
    """Validate every tensor, including the complement of each modified matrix."""
    slices = selected(model, arm, rank)
    initial = baseline.state_dict()
    delta = {}
    for k, v in model.state_dict().items():
        if k not in slices:
            if not torch.equal(initial[k], v):
                raise ValueError(f"Unexpected change to {k}")
            continue

        def complement(t, k=k):
            return t[:, rank:] if k == EMB else t[rank:]

        if slices[k].shape != v.shape and not torch.equal(
            complement(initial[k]), complement(v)
        ):
            raise ValueError(f"Unexpected change outside {k} slice")
        delta[k] = slices[k].detach().cpu().clone()
    return {
        "arm": arm,
        "rank": rank,
        "patch": delta,
        "base_hash": fingerprint(inventory(baseline)),
        "result_hash": fingerprint(inventory(model)),
    }


@torch.no_grad()
def install(model, artifact):
    rank, arm = artifact["rank"], artifact["arm"]
    if (
        arm not in LAYOUTS
        or not 0 < rank <= model.cfg.d_model
        or (
            rank == model.cfg.d_model and LAYOUTS[arm] != (EMB,) and arm not in FFN_ARMS
        )
        or set(artifact["patch"]) != set(LAYOUTS[arm])
    ):
        raise ValueError("Unexpected graft layout")
    if fingerprint(inventory(model)) != artifact["base_hash"]:
        raise ValueError("Seeded model differs from graft base")
    targets = selected(model, arm, rank)
    for k, target in targets.items():
        x = artifact["patch"][k]
        if x.shape != target.shape or x.dtype != target.dtype or not x.isfinite().all():
            raise ValueError(f"Invalid graft tensor {k}")
    for k, target in targets.items():
        target.copy_(artifact["patch"][k])
    if fingerprint(inventory(model)) != artifact["result_hash"]:
        raise ValueError("Graft result hash mismatch")


class Pilot:
    def __init__(self, cfg, model, manifest_sha):
        path = Path(cfg.spectral_init)
        current = digest(path)
        if cfg.spectral_sha256 and cfg.spectral_sha256 != current:
            raise ValueError("Pilot artifact changed")
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        arm = artifact["arm"]
        ranks = {
            STARTER_FORMAT: STARTER_RANKS,
            BC_FORMAT: BC_RANKS,
            WIDTH_FORMAT: WIDTH_RANKS,
            GEMMA_FORMAT: GEMMA_RANKS,
            FFN_FORMAT: FFN_RANKS,
        }.get(artifact["format"])
        if (
            (
                ranks is not None
                and (ranks.get(arm) != artifact["rank"] or cfg.run_name != arm)
            )
            or (
                ranks is None
                and (artifact["format"] != "kestrel-spectral-v1" or arm not in ARMS)
            )
            or artifact["seed"] != cfg.seed
            or not manifest_sha
            or artifact["manifest_sha256"] != manifest_sha
        ):
            raise ValueError("Pilot seed or data mismatch")
        cfg.spectral_sha256 = current
        if not cfg.resume_from:
            install(model, artifact)
        self.arm = artifact["arm"]
        self.measurement_budget = (
            cfg.total_tokens if artifact["format"] == BC_FORMAT else 100_000_000
        )
        self.training_s = 0.0
        self.cohort = artifact["cohort"]
        self.cohort_hash = artifact["cohort_hash"]
        if (
            fingerprint(
                [tensor_hash(self.cohort[k]) for k in ("tokens", "mask")]
                + [self.cohort["bytes"]]
            )
            != self.cohort_hash
        ):
            raise ValueError("BPB cohort mismatch")

    def measure(self, model, logger, loader, schedule, step, seen, start, *, ema=False):
        t = time.perf_counter()
        bpb = bits_per_byte(model, self.cohort)
        logger.log_eval(
            {
                "step": step,
                "tokens_seen": seen,
                "validation": "spectral_bpb",
                "arm": self.arm,
                "is_ema": ema,
                "bits_per_byte": bpb,
                "cohort_hash": self.cohort_hash,
                "elapsed_s": t - start,
                "training_steps_s": self.training_s,
                "last_depth": schedule.depths[step - 1] if step else None,
                "bpb_seconds": time.perf_counter() - t,
                "cursor_hash": fingerprint(
                    [loader.state_dict(), schedule.state_dict()]
                ),
            }
        )
        print(
            f"[spectral] arm={self.arm} step={step} positions={seen} ema={ema} BPB={bpb:.6f}",
            flush=True,
        )
