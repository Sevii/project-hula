"""Train and verify Loop30's exact 8,192-vocab byte-fallback BPE tokenizer with single-digit splitting."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import zstandard as zstd
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

SPECIAL_TOKENS = [
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|rsv0|>",
    "<|rsv1|>",
    "<|rsv2|>",
    "<|rsv3|>",
    "<|rsv4|>",
]


def iter_jsonl_texts(path: Path, max_bytes: int):
    seen = 0
    if path.name.endswith(".zst"):
        with path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                for line in text_stream:
                    if not line.strip():
                        continue
                    try:
                        txt = json.loads(line).get("text", "")
                    except Exception:
                        continue
                    if txt:
                        yield txt
                        seen += len(txt)
                        if seen >= max_bytes:
                            return
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    txt = json.loads(line).get("text", "")
                except Exception:
                    continue
                if txt:
                    yield txt
                    seen += len(txt)
                    if seen >= max_bytes:
                        return


def iter_balanced_corpus(prose_files: list[Path], code_files: list[Path], synth_files: list[Path], total_mb: float):
    budgets = [
        (prose_files, int(total_mb * 1e6 * 0.60)),
        (code_files, int(total_mb * 1e6 * 0.30)),
        (synth_files, int(total_mb * 1e6 * 0.10)),
    ]
    for files, budget in budgets:
        if not files:
            continue
        per_file = max(1, budget // len(files))
        for f in files:
            yield from iter_jsonl_texts(f, per_file)


def find_files(paths: list[str], limit: int = 8) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(p.rglob("*.jsonl.zst")))
            out.extend(sorted(p.rglob("*.jsonl")))
    return out[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Loop30 8,192-vocab byte-fallback BPE tokenizer")
    parser.add_argument("--prose", nargs="+", required=True)
    parser.add_argument("--code", nargs="+", required=True)
    parser.add_argument("--synth", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sample-mb", type=float, default=150.0)
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prose_files = find_files(args.prose, limit=6)
    code_files = find_files(args.code, limit=12)
    synth_files = find_files(args.synth, limit=4)
    print(f"Sampling {args.sample_mb:.0f} MB across prose={len(prose_files)}, code={len(code_files)}, synth={len(synth_files)} files")

    tokenizer = Tokenizer(models.BPE(byte_fallback=True))
    # Split single digits individually (Llama-3 style) + ByteLevel so multi-digit math stays clean
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train_from_iterator(
        iter_balanced_corpus(prose_files, code_files, synth_files, args.sample_mb),
        trainer=trainer,
    )

    actual_vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    assert actual_vocab == args.vocab_size, f"Expected vocab {args.vocab_size}, got {actual_vocab}"

    out_path = out_dir / "tokenizer.json"
    tokenizer.save(str(out_path))

    # Sanity checks: round-trip + single-digit splitting
    samples = [
        "The quick brown fox jumps over 1234567890 lazy dogs.\n",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        "CALC: 98765432 + 12345678 = 111111110",
        "PTR: n012>n045; n045>n901; | START=n012 HOPS=2 = n901",
    ]
    for s in samples:
        enc = tokenizer.encode(s)
        dec = tokenizer.decode(enc.ids, skip_special_tokens=False)
        assert dec == s, f"Round-trip mismatch:\n  in : {s!r}\n  out: {dec!r}"
        print(f"  [{len(s)}B -> {len(enc.ids)} tok ({len(s)/len(enc.ids):.2f} B/tok)] {s[:50]!r}")

    digit_enc = tokenizer.encode("1234567890")
    assert len(digit_enc.ids) == 10, f"Digits did not split individually: {digit_enc.tokens}"
    print(f"Saved verified {actual_vocab}-vocab byte-fallback BPE tokenizer to {out_path}")


if __name__ == "__main__":
    main()
