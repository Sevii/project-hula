"""Validate pretrained dictionaries and publish sparse, capture-aligned features."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from shared.inspection.research.artifacts import (
    checked,
    digest,
    fingerprint,
    matrix,
    publish,
    save_json,
    signature,
)


def validate(info, meta, site):
    expected = signature(meta, site)
    mismatches = [
        key
        for key, value in expected.items()
        if info.get("signature", {}).get(key) != value
    ]
    if mismatches:
        raise ValueError("Missing or incompatible provenance: " + ", ".join(mismatches))


def fetch(args):
    from sae_lens import SAE

    sae = SAE.from_pretrained(release=args.release, sae_id=args.sae_id)
    with publish(args.output) as tmp:
        weights, cfg = sae.save_model(tmp)
        cfg.write_text(json.dumps(json.loads(cfg.read_text()), sort_keys=True))
        metadata = json.loads(cfg.read_text()).get("metadata", {})
        signature_data = (
            json.loads(args.signature.read_text()) if args.signature else {}
        )
        if signature_data and metadata.get("model_name") not in (
            None,
            signature_data.get("arch"),
        ):
            raise ValueError(
                "Pretrained source model disagrees with supplied provenance"
            )
        if signature_data and metadata.get("hook_name") not in (
            None,
            signature_data.get("site"),
        ):
            raise ValueError("Pretrained hook disagrees with supplied provenance")
        record = {
            "release": args.release,
            "sae_id": args.sae_id,
            "weights": digest(weights),
            "config": digest(cfg),
            "signature": signature_data,
            "model": metadata.get("model_name"),
            "hook": metadata.get("hook_name"),
        }
        save_json(tmp / "provenance.json", record)
        reloaded = SAE.load_from_disk(tmp, dtype="float32").eval()
        sample = torch.zeros(2, sae.cfg.d_in)
        with torch.inference_mode():
            torch.testing.assert_close(sae.encode(sample), reloaded.encode(sample))
        print(record)


def load(directory, meta, site):
    from sae_lens import SAE

    info = json.loads((directory / "provenance.json").read_text())
    validate(info, meta, site)
    if (
        digest(directory / "sae_weights.safetensors") != info["weights"]
        or digest(directory / "cfg.json") != info["config"]
    ):
        raise ValueError("SAE weights or config checksum mismatch")
    sae = SAE.load_from_disk(directory, dtype="float32").eval()
    if sae.cfg.d_in != meta["sites"][site] or sae.cfg.normalize_activations != "none":
        raise ValueError(
            "Expected matching width and raw inputs (fold normalization first)"
        )
    return sae, info


def read_capture(root, site):
    meta = json.loads((root / "manifest.json").read_text())
    if meta["split"] == "train":
        raise ValueError("Cannot publish training data")
    tokens = pq.read_table(checked(root, meta, "tokens.parquet")).to_pydict()
    return meta, tokens, torch.tensor(matrix(root, meta, site))


def explain(z, tokens):
    """Fit one-token hypotheses using discovery examples only."""
    ids = np.asarray(tokens["token"])
    freq = np.bincount(ids)
    result = {}
    for unit in range(z.shape[1]):
        rows = np.flatnonzero(z[:, unit] > 0)
        if len(rows) < 3:
            continue
        hits = np.bincount(ids[rows], minlength=len(freq))
        score = np.where(hits >= 3, 2 * hits / (freq + len(rows)), 0)
        best = int(score.argmax())
        if score[best]:
            evidence = rows[ids[rows] == best]
            piece = tokens["piece"][evidence[0]]
            result[str(unit)] = {
                "token": best,
                "label": f"Token {piece!r} ({best})",
                "support": len(evidence),
                "evidence": evidence[:5].tolist(),
                "threshold": 0,
                "status": "unverified",
            }
    return result


def score_rules(rules, z, tokens):
    for name, rule in rules.items():
        predicted = np.asarray(tokens["token"]) == rule["token"]
        actual = z[:, int(name)] > rule["threshold"]
        tp = int((actual & predicted).sum())
        rule["test"] = {
            "precision": tp / int(predicted.sum()) if predicted.any() else None,
            "recall": tp / int(actual.sum()) if actual.any() else None,
            "baseline": float(actual.mean()),
            "predicted": int(predicted.sum()),
            "actual": int(actual.sum()),
        }
        if predicted.sum() >= 5 and actual.sum() >= 5:
            rule["status"] = "tested"


def lm_losses(model, tokens, original, recon, mean):
    # All supported residual sites feed directly into the final RMSNorm and tied head.
    norm = getattr(model, "base", model).final_norm
    indices = torch.where(torch.tensor(tokens["pos"])[1:] > 0)[0]
    if not len(indices):
        raise ValueError("No next-token targets")
    targets = torch.tensor(tokens["token"])[indices + 1]
    losses = {}
    for key, x in (
        ("original", original),
        ("reconstructed", recon),
        ("mean", mean.expand_as(original)),
    ):
        loss = 0.0
        for a, b in zip(x[indices].split(128), targets.split(128), strict=True):
            logits = F.linear(norm(a, backend="torch"), model.tok_emb.weight)
            loss += F.cross_entropy(logits, b, reduction="sum").item()
        losses[key] = loss / len(indices)
    return losses | {"targets": len(indices)}


@torch.inference_mode()
def index(args):
    meta, tokens, x = read_capture(args.capture, args.site)
    sae, info = load(args.model, meta, args.site)
    identity = fingerprint([info["weights"], info["config"]])[:24]
    if args.evaluate:
        if meta["split"] not in ("val", "test") or args.site not in (
            "coda.resid_post",
            "final.resid_pre_norm",
        ):
            raise ValueError("Evaluation needs held-out final pre-norm residuals")
        from models import load_model_from_ckpt

        if digest(args.evaluate) != meta["checkpoint"]:
            raise ValueError("Wrong checkpoint for evaluation")
        model, _ = load_model_from_ckpt(args.evaluate, "cpu")
        mean = torch.tensor(np.load(args.model / "mean.npy", allow_pickle=False))
        y = torch.cat([sae.decode(sae.encode(batch)) for batch in x.split(256)])
        mse = (y - x).square().mean().item()
        baseline = (x - mean).square().mean().item()
        losses = lm_losses(model, tokens, x, y, mean)
        counts = torch.stack([(sae.encode(b) != 0).sum(0) for b in x.split(256)]).sum(0)
        report = {
            "capture": meta["id"],
            "dictionary": identity,
            "mse": mse,
            "mean_mse": baseline,
            "explained": 1 - mse / baseline if baseline else None,
            "l0": counts.sum().item() / len(x),
            "inactive": int((counts == 0).sum()),
            "loss": losses,
            "pass": mse < baseline and losses["reconstructed"] < losses["mean"],
        }
        save_json(args.model / (meta["split"] + ".json"), report)
        print(report)
        return
    val = args.model / "val.json"
    metrics = json.loads(val.read_text()) if val.exists() else {}
    if "source" in info and (
        not metrics.get("pass") or metrics["dictionary"] != identity
    ):
        raise ValueError(
            "Run a passing validation before indexing this trained dictionary"
        )
    rules = {}
    if args.discovery:
        disc, dt, dx = read_capture(args.discovery, args.site)
        validate(info, disc, args.site)
        if disc["split"] != "discovery":
            raise ValueError("Fit hypotheses on discovery only")
        rules = explain(torch.cat([sae.encode(b) for b in dx.split(256)]).numpy(), dt)
        if args.test:
            test, tt, tx = read_capture(args.test, args.site)
            validate(info, test, args.site)
            if test["split"] != "test" or set(dt["source"]) & set(tt["source"]):
                raise ValueError("Expected independent test documents")
            test_z = torch.cat([sae.encode(b) for b in tx.split(256)]).numpy()
            score_rules(rules, test_z, tt)
    if args.annotations:
        for annotation in json.loads(args.annotations.read_text()):
            unit = int(annotation["unit"])
            if not 0 <= unit < sae.cfg.d_sae or not all(
                annotation.get(k) for k in ("author", "version", "label", "evidence")
            ):
                raise ValueError(
                    "Include valid feature, author, version, label and evidence"
                )
            rules[str(unit)] = annotation | {"status": "unverified"}
    target = args.capture.parents[2] / "features" / meta["id"] / identity
    with publish(target) as tmp:
        parts = []
        for start in range(0, len(x), 256):
            z = sae.encode(x[start : start + 256])
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite features")
            rows, cols = torch.where(z != 0)
            parts.append(
                pa.table(
                    {
                        "row": rows.numpy() + start,
                        "unit": cols.numpy(),
                        "value": z[rows, cols].numpy(),
                    }
                )
            )
        pq.write_table(pa.concat_tables(parts), tmp / "features.parquet")
        np.save(tmp / "decoder.npy", sae.W_dec.numpy())
        save_json(tmp / "labels.json", rules)
        save_json(
            tmp / "manifest.json",
            {
                "id": identity,
                "capture": meta["id"],
                "width": sae.cfg.d_sae,
                "site": args.site,
                "provenance": info,
                "metrics": metrics,
                "discovery": disc["id"] if args.discovery else None,
                "test": test["id"] if args.discovery and args.test else None,
                "files": {p.name: digest(p) for p in tmp.iterdir()},
            },
        )
    print(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--release", required=True)
    f.add_argument("--sae-id", required=True)
    f.add_argument("--output", type=Path, required=True)
    f.add_argument("--signature", type=Path)
    i = sub.add_parser("index")
    i.add_argument("capture", type=Path)
    i.add_argument("--model", type=Path, required=True)
    i.add_argument("--site", default="coda.resid_post")
    i.add_argument("--evaluate", type=Path, metavar="CHECKPOINT")
    i.add_argument("--discovery", type=Path)
    i.add_argument("--test", type=Path)
    i.add_argument("--annotations", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    (fetch if args.action == "fetch" else index)(args)


if __name__ == "__main__":
    main()
