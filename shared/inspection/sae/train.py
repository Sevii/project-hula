"""Train a TopK SAELens dictionary on a private capture of native Hula activations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from shared.inspection.research.artifacts import (
    digest,
    matrix,
    publish,
    save_json,
    signature,
)


def batches(data, batch_size, seed, offset=0):
    # Recreate any batch from its absolute position, including across epoch boundaries.
    while True:
        epoch, start = divmod(offset, len(data))
        order = np.random.default_rng([seed, epoch]).permutation(len(data))
        while start < len(data):
            end = min(start + batch_size, len(data))
            if end - start == batch_size:
                yield torch.from_numpy(data[order[start:end]])
            else:
                extra = next(
                    batches(
                        data, batch_size - (end - start), seed, offset + end - start
                    )
                )
                yield torch.cat((torch.from_numpy(data[order[start:end]]), extra))
            start += batch_size
            offset += batch_size


def train(args):
    from sae_lens import SAE, TopKTrainingSAEConfig
    from sae_lens.config import SAETrainerConfig
    from sae_lens.saes.sae import TrainingSAE
    from sae_lens.training.sae_trainer import SAETrainer

    meta = json.loads((args.capture / "manifest.json").read_text())
    if meta["split"] != "train":
        raise ValueError("Training requires a private train split")
    x = matrix(args.capture, meta, args.site)
    if not (0 < args.batch <= len(x) and 0 < args.k <= args.width and args.steps > 0):
        raise ValueError("Invalid training budget, batch or k")
    config = {
        "source": meta["id"],
        "signature": signature(meta, args.site),
        "width": args.width,
        "k": args.k,
        "seed": args.seed,
        "batch": args.batch,
        "steps": args.steps,
        "lr": args.lr,
        "device": args.device,
    }
    torch.manual_seed(args.seed)
    cfg = TopKTrainingSAEConfig(
        d_in=x.shape[1],
        d_sae=args.width,
        k=args.k,
        device=args.device,
        normalize_activations="none",
    )
    out = args.output
    if (out / "model").exists():
        raise FileExistsError("Provide a new output directory")
    if args.resume:
        if json.loads((args.resume / "run.json").read_text()) != config:
            raise ValueError("Resume settings disagree with checkpoint")
        sae = TrainingSAE.load_from_disk(args.resume, device=args.device)
    else:
        sae = TrainingSAE.from_dict(cfg.to_dict())
    trainer = SAETrainer(
        cfg=SAETrainerConfig(
            total_training_samples=args.batch * args.steps,
            train_batch_size_samples=args.batch,
            lr=args.lr,
            lr_end=args.lr,
            device=args.device,
        ),
        sae=sae,
        data_provider=batches(x, args.batch, args.seed),
    )
    if args.resume:
        trainer.load_trainer_state(args.resume)
        state = torch.load(
            args.resume / "rng.pt", map_location="cpu", weights_only=True
        )
        torch.set_rng_state(state["cpu"])
        if "cuda" in state:
            torch.cuda.set_rng_state_all(state["cuda"])
    source = batches(x, args.batch, args.seed, trainer.n_training_samples)
    while trainer.n_training_steps < args.steps:
        trainer.maybe_reset_sparsity()
        result = trainer.step(next(source))
        trainer.n_training_steps += 1
        step = trainer.n_training_steps
        if not torch.isfinite(result.loss):
            raise ValueError(f"Nonfinite loss at step {step}")
        if step % 50 == 0 or step == 1 or step == args.steps:
            print(f"step {step}/{args.steps} loss {result.loss.item():.5g}", flush=True)
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            with publish(out / f"step-{step}") as tmp:
                sae.save_model(tmp)
                trainer.save_trainer_state(tmp)
                state = {"cpu": torch.get_rng_state()}
                if args.device.startswith("cuda"):
                    state["cuda"] = torch.cuda.get_rng_state_all()
                torch.save(state, tmp / "rng.pt")
                save_json(tmp / "run.json", config)
    trainer.set_final_sae_metadata()
    with publish(out / "model") as tmp, torch.inference_mode():
        weights, config_file = sae.save_inference_model(tmp)
        # SAELens can emit configuration keys in a different order in each process.
        config_file.write_text(
            json.dumps(json.loads(config_file.read_text()), sort_keys=True)
        )
        check = SAE.load_from_disk(tmp)
        sample = torch.tensor(x[:32])
        torch.testing.assert_close(
            check.encode(sample),
            sae.encode(sample.to(args.device)).cpu(),
            atol=1e-5,
            rtol=1e-4,
        )
        np.save(tmp / "mean.npy", x.mean(0, dtype=np.float64).astype("float32"))
        save_json(
            tmp / "provenance.json",
            config | {"weights": digest(weights), "config": digest(tmp / "cfg.json")},
        )
    print(out / "model")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--site", default="coda.resid_post")
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--width", type=int, default=4096)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--device", default="cpu")
    p.add_argument("--save-every", type=int, default=256)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(4)
    train(args)


if __name__ == "__main__":
    main()
