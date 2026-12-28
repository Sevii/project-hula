"""Build a verified refitted 8K/12K Mantis BPE tokenizer and score bits-per-UTF-8-byte."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from torch.nn import functional as F

from scripts.train_tokenizer import SPECIAL_TOKENS


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_tokenizer_contract(
    tok: Tokenizer,
    *,
    expected_vocab_size: int = 8192,
    probe_texts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify special IDs (0..7), single-digit splitting, and lossless round-trip."""
    vocab_size = tok.get_vocab_size(with_added_tokens=True)
    if vocab_size != expected_vocab_size:
        raise ValueError(f"Expected vocab_size={expected_vocab_size}, got {vocab_size}")
    for expected_id, special in enumerate(SPECIAL_TOKENS):
        actual_id = tok.token_to_id(special)
        if actual_id != expected_id:
            raise ValueError(
                f"Special token {special!r} has ID {actual_id}, expected {expected_id}"
            )
    digits = "0123456789"
    enc_digits = tok.encode(digits, add_special_tokens=False)
    if len(enc_digits.ids) != 10:
        raise ValueError(f"Digits must split individually, got {enc_digits.tokens}")

    # Verify bare maze directions are single tokens and clean round-trips.
    for direction in ("N", "E", "S", "W"):
        d_ids = tok.encode(direction, add_special_tokens=False).ids
        if len(d_ids) != 1 or tok.decode(d_ids) != direction:
            raise ValueError(f"Direction {direction!r} must be a single token, got {d_ids}")

    default_probes = (
        "Every zumpus is a tumpus. Answer: True\n",
        "local a = {n = 2}\nlocal b = a\na.n = a.n + 3\nreturn b.n\n",
        "(0,0) 0 1 3 0 E\n(1,0) 0 0 1 1 S\n",
        "SELECT SUM(qty) FROM stock WHERE warehouse=7 AND color='blue'\n",
        "CALC: 98765432 + 12345678 = 111111110",
    )
    probes = default_probes if probe_texts is None else tuple(probe_texts)
    total_bytes = 0
    total_tokens = 0
    for text in probes:
        ids = tok.encode(text, add_special_tokens=False).ids
        decoded = tok.decode(ids, skip_special_tokens=False)
        if decoded != text:
            raise ValueError(f"Round-trip mismatch:\n  in : {text!r}\n  out: {decoded!r}")
        total_bytes += len(text.encode("utf-8"))
        total_tokens += len(ids)

    return {
        "vocab_size": vocab_size,
        "special_tokens_verified": True,
        "individual_digits_verified": True,
        "directions_single_token": True,
        "probe_utf8_bytes": total_bytes,
        "probe_tokens": total_tokens,
        "probe_bytes_per_token": total_bytes / max(1, total_tokens),
    }


def fit_mantis_bpe(
    texts: Iterable[str],
    *,
    vocab_size: int = 8192,
    base_tokenizer: Tokenizer | None = None,
    min_frequency: int = 2,
) -> Tokenizer:
    """Fit a byte-fallback BPE matching Hula's pre-tokenizer, single-digit rule, and special IDs."""
    tok = Tokenizer(models.BPE(byte_fallback=True))
    if base_tokenizer is not None:
        tok.pre_tokenizer = base_tokenizer.pre_tokenizer
        tok.decoder = base_tokenizer.decoder
        tok.post_processor = base_tokenizer.post_processor
    else:
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Digits(individual_digits=True),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
            ]
        )
        tok.decoder = decoders.ByteLevel()
        tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


@torch.no_grad()
def evaluate_bits_per_utf8_byte(
    model: torch.nn.Module,
    texts: Sequence[str],
    tokenizer: Tokenizer,
    *,
    device: torch.device | str = "cpu",
    cycles: int = 9,
    max_seq_len: int | None = None,
) -> dict[str, float]:
    """Compare models across distinct tokenizers via unweighted bits per UTF-8 byte on identical text."""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None
    limit = int(max_seq_len or getattr(model.cfg, "max_seq_len", 2048))

    total_nll_nats = 0.0
    total_utf8_bytes = 0
    total_scored_tokens = 0
    docs_scored = 0

    try:
        for text in texts:
            if not text:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if not ids:
                continue
            seq = [eos_id, *ids[: limit - 1]]
            if len(seq) < 2:
                continue
            x = torch.tensor([seq[:-1]], dtype=torch.long, device=dev)
            y = torch.tensor([seq[1:]], dtype=torch.long, device=dev)
            with torch.amp.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
            ):
                logits, _, _ = model(x, cycles=cycles, intra_doc_mask=False)
            assert logits is not None
            nll = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="sum",
            ).item()
            scored_text = tokenizer.decode(seq[1:], skip_special_tokens=False)
            n_bytes = len(scored_text.encode("utf-8"))
            if n_bytes == 0:
                continue
            total_nll_nats += nll
            total_utf8_bytes += n_bytes
            total_scored_tokens += len(seq) - 1
            docs_scored += 1
    finally:
        model.train(was_training)

    bits = total_nll_nats / math.log(2.0)
    bpb = bits / max(1, total_utf8_bytes)
    nll_per_tok = total_nll_nats / max(1, total_scored_tokens)
    return {
        "docs_scored": float(docs_scored),
        "total_utf8_bytes": float(total_utf8_bytes),
        "total_scored_tokens": float(total_scored_tokens),
        "bytes_per_token": total_utf8_bytes / max(1, total_scored_tokens),
        "nll_per_token_nats": nll_per_tok,
        "bits_per_utf8_byte": bpb,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-root", type=Path, required=True, help="v3 shards directory with MANIFEST.json")
    parser.add_argument("--base-tokenizer", type=Path, default=Path("data/lua_sft/tokenizer.json"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=8192, choices=(8192, 12288, 16384))
    args = parser.parse_args(argv)

    from scripts.audit_mantis_tokenizer import fit as audit_fit

    manifest = json.loads((args.shards_root / "MANIFEST.json").read_text(encoding="utf-8"))
    base = Tokenizer.from_file(str(args.base_tokenizer))
    fitted, sample_hashes = audit_fit(args.shards_root, manifest, base)
    key = f"v3_{args.vocab_size}"
    tok = fitted[key]
    contract = verify_tokenizer_contract(tok, expected_vocab_size=args.vocab_size)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = args.out_dir / "tokenizer.json"
    tok.save(str(tok_path))
    report = {
        "tokenizer_path": str(tok_path),
        "tokenizer_sha256": file_sha256(tok_path),
        "base_tokenizer_sha256": file_sha256(args.base_tokenizer),
        "vocab_size": args.vocab_size,
        "sample_hashes": sample_hashes,
        "contract": contract,
    }
    manifest_path = args.out_dir / "tokenizer_manifest.json"
    manifest_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
